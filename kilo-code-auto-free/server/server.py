"""
Autonomous RC Car Server
-----------------------
- Receives MJPEG stream from ESP32-CAM (HTTP POST multipart/x-mixed-replace)
- MoCo-Care Vision Method: color-based lane detection (yellow + white road detection)
- MiDaS depth estimation for obstacle avoidance
- PID steering controller
- Obstacle avoidance state machine (TRACKING -> AVOIDING -> TURNING -> RECOVERING)
- Sends motor control commands back to ESP32-CAM via HTTP GET
- Web dashboard on port 5000 with MJPEG viewer and debug overlay
"""

import os
import time
import threading
import yaml
import logging
from flask import Flask, Response, jsonify, request, render_template_string
import requests

import numpy as np
import cv2

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("rc-car")

# ===== CONFIG =====
CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.yaml")

def load_config():
    with open(CONFIG_PATH, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg

CFG = load_config()

ESP32_IP    = CFG["esp32"]["ip"]
ESP32_BASE  = f"http://{ESP32_IP}"
CTRL_TIMEOUT = CFG["esp32"]["control_timeout"]

CAM_W = CFG["camera"]["width"]
CAM_H = CFG["camera"]["height"]

V_CFG = CFG["vision"]
ROI_TOP    = V_CFG["roi_top"]
ROI_BOTTOM = V_CFG["roi_bottom"]
Y_LO  = np.array(V_CFG["yellow_lower"], dtype=np.uint8)
Y_HI  = np.array(V_CFG["yellow_upper"],   dtype=np.uint8)
W_LO  = np.array(V_CFG["white_lower"],    dtype=np.uint8)
W_HI  = np.array(V_CFG["white_upper"],    dtype=np.uint8)
MIN_PX = V_CFG["min_pixels"]
MAX_PX = V_CFG["max_pixels"]

PID_CFG = CFG["pid"]

D_CFG = CFG.get("depth", {})
USE_DEPTH = D_CFG.get("enabled", True)
_last_fps = [0.0]

# ===== GLOBAL STATE =====
latest_frame = None
latest_frame_lock = threading.Lock()

debug_overlay_frame = None
debug_overlay_lock = threading.Lock()

latest_depth_map = None
depth_lock = threading.Lock()

stats = {
    "fps": 0.0,
    "lane_error": 0.0,
    "steering": 0,
    "speed": 0,
    "mode": "idle",
    "mask_pixels": 0,
    "center_x": 0,
    "frame_center_x": CAM_W // 2,
    "obstacle_state": "none",
    "min_depth": 0.0,
    "mean_depth": 0.0,
    "depth_enabled": USE_DEPTH,
}
stats_lock = threading.Lock()

frame_count = 0
fps_time = time.time()

# ===== PID CONTROLLER =====
class PIDController:
    def __init__(self, kp, ki, kd, max_integral, out_min, out_max):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.max_integral = max_integral
        self.out_min = out_min
        self.out_max = out_max
        self.prev_error = 0.0
        self.integral = 0.0
        self.last_time = time.time()

    def compute(self, error):
        now = time.time()
        dt = max(now - self.last_time, 1e-3)
        self.last_time = now
        de = error - self.prev_error
        self.integral += error * dt
        self.integral = max(min(self.integral, self.max_integral), -self.max_integral)
        out = (self.kp * error) + (self.ki * self.integral) + (self.kd * (de / dt))
        out = max(min(out, self.out_max), self.out_min)
        self.prev_error = error
        return out

    def reset(self):
        self.prev_error = 0.0
        self.integral = 0.0
        self.last_time = time.time()

pid = PIDController(
    kp=PID_CFG["kp"], ki=PID_CFG["ki"], kd=PID_CFG["kd"],
    max_integral=PID_CFG["max_integral"],
    out_min=PID_CFG["min_steer"], out_max=PID_CFG["max_steer"],
)

# ===== MiDaS DEPTH ESTIMATOR =====
try:
    import torch
    from torchvision.transforms import Compose, Resize, ToTensor, Normalize
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logger.warning("PyTorch not available; depth estimation disabled")

class DepthEstimator:
    def __init__(self, model_type="MiDaS_small"):
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch required for depth estimation")
        self.device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        logger.info(f"Loading MiDaS model ({model_type}) on {self.device}...")
        self.model = torch.hub.load("intel-isl/MiDaS", model_type)
        self.model.to(self.device)
        self.model.eval()

        midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
        if model_type == "MiDaS_small":
            self.transform = midas_transforms.small_transform
        else:
            self.transform = midas_transforms.dpt_transform

        self._running = True
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()
        logger.info("MiDaS depth estimator initialized")

    def _worker(self):
        while self._running:
            frame = None
            with latest_frame_lock:
                frame = latest_frame
            if frame is None:
                time.sleep(0.05)
                continue
            try:
                img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                input_batch = self.transform(img)
                if input_batch.ndim == 3:
                    input_batch = input_batch.unsqueeze(0)
                input_batch = input_batch.to(self.device)

                with torch.no_grad():
                    prediction = self.model(input_batch)
                    prediction = torch.nn.functional.interpolate(
                        prediction.unsqueeze(1),
                        size=(CAM_H, CAM_W),
                        mode="bicubic",
                        align_corners=False,
                    ).squeeze()

                depth = prediction.cpu().numpy()
                with depth_lock:
                    latest_depth_map = depth
            except Exception as e:
                logger.debug(f"Depth inference error: {e}")
            time.sleep(D_CFG.get("infer_interval", 0.15))

    def stop(self):
        self._running = False

depth_estimator = None
if USE_DEPTH and TORCH_AVAILABLE:
    try:
        depth_estimator = DepthEstimator(model_type=D_CFG.get("model_type", "MiDaS_small"))
    except Exception as e:
        logger.error(f"Failed to initialize depth estimator: {e}")
        USE_DEPTH = False

# ===== OBSTACLE AVOIDANCE STATE MACHINE =====
class ObstacleAvoider:
    """
    States:
      tracking  -> normal lane following
      avoiding  -> reverse obstacle detected
      turning   -> rotate away from obstacle
      recovering-> move forward to clear obstacle
    """
    def __init__(self):
        self.state = "tracking"
        self.state_timer = 0.0
        self.avoid_direction = "L"
        self._lock = threading.Lock()

    def update(self, depth_map, frame_w, frame_h):
        if depth_map is None:
            return None

        depth_map = np.clip(depth_map, 0, None)
        min_depth = float(np.min(depth_map))
        mean_depth = float(np.mean(depth_map))

        h, w = depth_map.shape
        front_roi = int(h * 0.5)
        front_depth = depth_map[:front_roi, :]
        min_front = float(np.min(front_depth))
        mean_front = float(np.mean(front_depth))

        left_roi = depth_map[:front_roi, : w // 2]
        right_roi = depth_map[:front_roi, w // 2 :]
        left_mean = float(np.mean(left_roi))
        right_mean = float(np.mean(right_roi))

        now = time.time()
        cmd = None

        with self._lock:
            if self.state == "tracking":
                if (mean_front < D_CFG.get("obstacle_mean_threshold", 2.0) and
                    min_front < D_CFG.get("obstacle_min_threshold", 0.8)):
                    self.state = "avoiding"
                    self.state_timer = now
                    self.avoid_direction = "R" if left_mean > right_mean else "L"
                    cmd = "S"
                    logger.info(f"Obstacle detected! {min_front:.2f}m mean {mean_front:.2f}m -> avoiding {self.avoid_direction}")

            elif self.state == "avoiding":
                if now - self.state_timer < D_CFG.get("reverse_time", 0.6):
                    cmd = "B"
                else:
                    self.state = "turning"
                    self.state_timer = now
                    cmd = self.avoid_direction

            elif self.state == "turning":
                if now - self.state_timer < D_CFG.get("turn_time", 0.8):
                    cmd = self.avoid_direction
                else:
                    self.state = "recovering"
                    self.state_timer = now
                    cmd = "F"

            elif self.state == "recovering":
                if now - self.state_timer < D_CFG.get("recover_time", 0.6):
                    cmd = "F"
                else:
                    self.state = "tracking"
                    logger.info("Recovery complete, back to tracking")
                    cmd = "F"

            return cmd

    def reset(self):
        with self._lock:
            self.state = "tracking"

    def get_state(self):
        with self._lock:
            return self.state

avoider = ObstacleAvoider()

# ===== MOTOR CONTROL =====
def send_motor_command(direction):
    """Send command to ESP32-CAM. direction: F/B/L/R/S"""
    try:
        url = f"{ESP32_BASE}/control"
        resp = requests.get(url, params={"cmd": direction}, timeout=CTRL_TIMEOUT)
        return resp.status_code == 200
    except Exception as e:
        logger.warning(f"Motor command failed: {e}")
        return False

def apply_steering(steering, base_speed, override_cmd=None):
    speed = int(max(min(base_speed + abs(steering) * 0.3, PID_CFG["max_speed"]), PID_CFG["min_speed"]))
    if override_cmd is not None:
        cmd = override_cmd
    elif steering < -10:
        cmd = "L" if steering < -50 else "F"
    elif steering > 10:
        cmd = "R" if steering > 50 else "F"
    else:
        cmd = "F"
    with stats_lock:
        stats["steering"] = int(steering)
        stats["speed"] = speed
    send_motor_command(cmd)

# ===== VISION PIPELINE (MoCo-Care Method) =====
def extract_roi(frame, top_frac=0.4, bottom_frac=1.0):
    h = frame.shape[0]
    top = int(h * top_frac)
    bottom = int(h * bottom_frac)
    return frame[top:bottom, :], top

def detect_lane_center(frame):
    h, w = frame.shape[:2]
    roi, y_offset = extract_roi(frame, ROI_TOP, ROI_BOTTOM)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    yellow_mask = cv2.inRange(hsv, Y_LO, Y_HI)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    yellow_mask = cv2.morphologyEx(yellow_mask, cv2.MORPH_OPEN, kernel)
    yellow_mask = cv2.morphologyEx(yellow_mask, cv2.MORPH_CLOSE, kernel)
    pixel_count = cv2.countNonZero(yellow_mask)

    if pixel_count < MIN_PX or pixel_count > MAX_PX:
        white_mask = cv2.inRange(hsv, W_LO, W_HI)
        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, kernel)
        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kernel)
        mask = white_mask
        used_color = "white"
    else:
        mask = yellow_mask
        used_color = "yellow"

    pixel_count = cv2.countNonZero(mask)
    cx = w // 2
    error = 0.0
    if pixel_count > MIN_PX:
        M = cv2.moments(mask)
        if M["m00"] > 0:
            cx = int(M["m10"] / M["m00"])
            frame_center = w // 2
            error = (cx - frame_center) / (w / 2.0)
            error = max(min(error, 1.0), -1.0)

    debug = frame.copy()
    cv2.rectangle(debug, (0, y_offset), (w - 1, h - 1), (0, 255, 255), 2)

    color_overlay = np.zeros_like(debug)
    if used_color == "yellow":
        color_overlay[:, :] = [0, 200, 255]
    else:
        color_overlay[:, :] = [200, 200, 200]
    debug = cv2.addWeighted(debug, 0.7, color_overlay, 0.15, 0)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        big = max(contours, key=cv2.contourArea)
        shifted = big.copy()
        shifted[:, :, 1] += y_offset
        cv2.drawContours(debug, [shifted], -1, (0, 255, 0), 2)
        bx, by, bw, bh = cv2.boundingRect(big)
        cv2.rectangle(debug, (bx, by + y_offset), (bx + bw, by + y_offset + bh), (0, 0, 255), 2)
        M = cv2.moments(big)
        if M["m00"] > 0:
            lcx = int(M["m10"] / M["m00"])
            lcy = int(M["m01"] / M["m00"]) + y_offset
            cv2.circle(debug, (lcx, lcy), 6, (255, 0, 0), -1)

    cv2.line(debug, (w // 2, 0), (w // 2, h), (255, 0, 255), 1)
    arrow_x = w // 2 + int(error * w * 0.4)
    arrow_y = h // 2
    cv2.arrowedLine(debug, (w // 2, arrow_y), (arrow_x, arrow_y), (0, 0, 255), 3)
    cv2.putText(debug, f"color:{used_color} px:{pixel_count} err:{error:.2f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return error, cx, pixel_count, debug, mask

# ===== FRAME RECEIVER THREAD =====
def frame_receiver():
    global latest_frame, debug_overlay_frame, frame_count, fps_time

    logger.info(f"Starting frame receiver -> {ESP32_BASE}/stream")
    reconnect_delay = 2.0
    depth_skip = 0

    while True:
        try:
            stream_url = f"{ESP32_BASE}/stream"
            logger.info(f"Connecting to {stream_url}")
            resp = requests.get(stream_url, stream=True, timeout=(5, 10))
            resp.raise_for_status()

            content_type = resp.headers.get("Content-Type", "")
            if "multipart" not in content_type:
                logger.error(f"Unexpected content-type: {content_type}")
                time.sleep(reconnect_delay)
                continue

            boundary = content_type.split("boundary=")[-1].strip()
            sep_bytes = f"--{boundary}".encode()
            buffer = b""
            reconnect_delay = 2.0
            logger.info("Stream connected, receiving frames...")

            for chunk in resp.iter_content(chunk_size=4096):
                if not chunk:
                    break
                buffer += chunk

                while sep_bytes in buffer:
                    parts = buffer.split(sep_bytes, 1)
                    header_and_body = parts[0]
                    buffer = parts[1] if len(parts) > 1 else b""

                    jpeg_start = header_and_body.find(b"\r\n\r\n")
                    if jpeg_start == -1:
                        break
                    jpeg_data = header_and_body[jpeg_start + 4:]
                    if len(jpeg_data) < 100:
                        continue

                    try:
                        arr = np.frombuffer(jpeg_data, dtype=np.uint8)
                        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                        if frame is None:
                            continue
                        frame = cv2.resize(frame, (CAM_W, CAM_H))

                        with latest_frame_lock:
                            latest_frame = frame

                        error, cx, mask_px, debug_frame, mask = detect_lane_center(frame)

                        depth_map = None
                        if USE_DEPTH:
                            depth_skip += 1
                            if depth_skip >= D_CFG.get("depth_skip", 3):
                                depth_skip = 0
                                with depth_lock:
                                    depth_map = latest_depth_map
                                if depth_map is not None:
                                    min_d = float(np.min(depth_map))
                                    mean_d = float(np.mean(depth_map))
                                    with stats_lock:
                                        stats["min_depth"] = round(min_d, 2)
                                        stats["mean_depth"] = round(mean_d, 2)

                        override_cmd = None
                        if stats["mode"] == "auto" and USE_DEPTH and depth_map is not None:
                            override_cmd = avoider.update(depth_map, CAM_W, CAM_H)
                            with stats_lock:
                                stats["obstacle_state"] = avoider.get_state()

                        if override_cmd is not None:
                            send_motor_command(override_cmd)

                        if depth_map is not None:
                            d_norm = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX)
                            d_norm = np.uint8(d_norm)
                            d_color = cv2.applyColorMap(d_norm, cv2.COLORMAP_JET)
                            h, w = debug_frame.shape[:2]
                            blend = cv2.addWeighted(debug_frame, 0.8, d_color, 0.2, 0)

                            zone_w = int(w * 0.6)
                            zone_x1 = (w - zone_w) // 2
                            zone_x2 = zone_x1 + zone_w
                            zone_y1 = int(h * 0.55)
                            zone_y2 = int(h * 0.95)
                            cv2.rectangle(blend, (zone_x1, zone_y1), (zone_x2, zone_y2), (255, 255, 0), 2)

                            if depth_map is not None:
                                min_idx = np.unravel_index(np.argmin(depth_map), depth_map.shape)
                                min_y, min_x = min_idx
                                cv2.circle(blend, (min_x, min_y), 8, (0, 0, 255), -1)
                                cv2.putText(blend, f"min:{min_d:.2f}m", (min_x + 10, min_y),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)

                            state_text = f"DEPTH {avoider.get_state().upper()}"
                            cv2.putText(blend, state_text, (10, h - 20),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                            with debug_overlay_lock:
                                debug_overlay_frame = blend
                        else:
                            with debug_overlay_lock:
                                debug_overlay_frame = debug_frame

                        frame_count += 1
                        now = time.time()
                        if now - fps_time >= 1.0:
                            fps = frame_count / (now - fps_time)
                            frame_count = 0
                            fps_time = now
                        else:
                            fps = None

                        if stats["mode"] == "auto" and override_cmd is None:
                            steer = pid.compute(-error)
                            apply_steering(steer, PID_CFG["base_speed"])
                            with stats_lock:
                                stats["fps"] = round(fps, 1) if fps else stats["fps"]
                                stats["lane_error"] = round(error, 4)
                                stats["mask_pixels"] = mask_px
                                stats["center_x"] = cx
                        elif stats["mode"] == "auto" and fps is not None:
                            with stats_lock:
                                stats["fps"] = round(fps, 1)

                    except Exception as e:
                        logger.debug(f"Frame decode error: {e}")

        except Exception as e:
            logger.warning(f"Stream error: {e}")
            time.sleep(reconnect_delay)
            reconnect_delay = min(reconnect_delay * 1.5, 10.0)
            with stats_lock:
                stats["mode"] = "reconnecting"

# ===== FLASK APP =====
app = Flask(__name__)
STREAM_ACCEPT_PATH = "/stream/upload"

HTML_DASHBOARD = """\
<!DOCTYPE html>
<html>
<head>
    <title>RC Car Dashboard</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { background: #111; color: #eee; font-family: monospace; }
        .container { max-width: 900px; margin: 0 auto; padding: 10px; }
        h1 { font-size: 1.1rem; margin-bottom: 10px; }
        .video-wrap { position: relative; border: 2px solid #333; margin-bottom: 10px; }
        video, canvas { width: 100%; display: block; }
        canvas { position: absolute; top: 0; left: 0; }
        .controls { display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 10px; }
        button { background: #333; color: #fff; border: 1px solid #555; padding: 8px 14px; cursor: pointer; font-family: monospace; }
        button:hover { background: #444; }
        .stats { background: #1a1a1a; padding: 8px; border: 1px solid #333; font-size: 0.85rem; line-height: 1.6; }
        .stat-row { display: flex; justify-content: space-between; }
        .stat-label { color: #aaa; }
        .stat-value { color: #0f0; }
        .mode-indicator { padding: 4px 8px; border-radius: 3px; font-weight: bold; }
        .mode-idle { background: #555; }
        .mode-manual { background: #2196F3; }
        .mode-auto { background: #4CAF50; }
        .mode-avoid { background: #f44336; }
        .status-bar { display: flex; gap: 15px; margin-bottom: 10px; font-size: 0.8rem; }
    </style>
</head>
<body>
<div class="container">
    <h1>RC Car Control Dashboard</h1>
    <div class="status-bar">
        <span>Mode: <span id="mode" class="mode-indicator mode-idle">idle</span></span>
        <span>FPS: <span id="fps" class="stat-value">0</span></span>
        <span>ESP32: <span id="esp32-status" style="color: yellow">connecting...</span></span>
        <span>Depth: <span id="depth-status" class="stat-value" style="color: cyan">off</span></span>
    </div>
    <div class="video-wrap">
        <canvas id="debugCanvas"></canvas>
        <video id="video" autoplay playsinline muted></video>
    </div>
    <div class="controls">
        <button onclick="sendCmd('F')">Forward</button>
        <button onclick="sendCmd('B')">Backward</button>
        <button onclick="sendCmd('L')">Left</button>
        <button onclick="sendCmd('R')">Right</button>
        <button onclick="sendCmd('S')">Stop</button>
        <button onclick="setMode('manual')" style="background:#1565C0">Manual</button>
        <button onclick="setMode('auto')"   style="background:#2E7D32">Auto</button>
        <button onclick="setMode('idle')"   style="background:#555">Stop/Idle</button>
    </div>
    <div class="stats">
        <div class="stat-row"><span class="stat-label">Lane Error:</span>   <span class="stat-value" id="st-err">0.00</span></div>
        <div class="stat-row"><span class="stat-label">Steering:</span>      <span class="stat-value" id="st-steer">0</span></div>
        <div class="stat-row"><span class="stat-label">Speed:</span>         <span class="stat-value" id="st-speed">0</span></div>
        <div class="stat-row"><span class="stat-label">Mask Pixels:</span>   <span class="stat-value" id="st-px">0</span></div>
        <div class="stat-row"><span class="stat-label">Center X:</span>      <span class="stat-value" id="st-cx">0</span></div>
        <div class="stat-row"><span class="stat-label">Frame Size:</span>    <span class="stat-value" id="st-size">-</span></div>
        <div class="stat-row"><span class="stat-label">Min Depth:</span>      <span class="stat-value" id="st-mind">0.00</span></div>
        <div class="stat-row"><span class="stat-label">Mean Depth:</span>     <span class="stat-value" id="st-meand">0.00</span></div>
        <div class="stat-row"><span class="stat-label">Obstacle State:</span> <span class="stat-value" id="st-avoid">none</span></div>
    </div>
</div>
<script>
let currentMode = 'idle';
const video = document.getElementById('video');
const canvas = document.getElementById('debugCanvas');
const ctx = canvas.getContext('2d');

function setMode(mode) {
    currentMode = mode;
    fetch(`/mode?m=${mode}`);
    updateModeUI();
}

function updateModeUI() {
    const el = document.getElementById('mode');
    el.textContent = currentMode;
    el.className = 'mode-indicator';
    if (currentMode === 'auto') el.classList.add('mode-auto');
    else if (currentMode === 'manual') el.classList.add('mode-manual');
    else if (currentMode === 'avoiding') el.classList.add('mode-avoid');
    else el.classList.add('mode-idle');
}

function sendCmd(cmd) {
    fetch(`/control?cmd=${cmd}`);
}

video.addEventListener('loadeddata', () => {
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    document.getElementById('st-size').textContent = `${video.videoWidth}x${video.videoHeight}`;
});

setInterval(() => {
    fetch('/stats')
        .then(r => r.json())
        .then(d => {
            document.getElementById('fps').textContent = d.fps;
            document.getElementById('st-err').textContent  = d.lane_error.toFixed(3);
            document.getElementById('st-steer').textContent = d.steering;
            document.getElementById('st-speed').textContent = d.speed;
            document.getElementById('st-px').textContent    = d.mask_pixels;
            document.getElementById('st-cx').textContent    = d.center_x;
            document.getElementById('st-mind').textContent  = d.min_depth;
            document.getElementById('st-meand').textContent = d.mean_depth;
            document.getElementById('st-avoid').textContent = d.obstacle_state;
            document.getElementById('depth-status').textContent = d.depth_enabled ? 'on' : 'off';
            document.getElementById('depth-status').style.color = d.depth_enabled ? '#0f0' : '#f44';
            currentMode = d.mode || d.obstacle_state || currentMode;
            updateModeUI();
        });
}, 200);

function pollDebug() {
    const img = new Image();
    img.onload = () => {
        canvas.width = img.width;
        canvas.height = img.height;
        ctx.drawImage(img, 0, 0);
    };
    img.src = '/debug.jpg?' + Date.now();
}
setInterval(pollDebug, 150);
</script>
</body>
</html>
"""

@app.route("/")
def index():
    return render_template_string(HTML_DASHBOARD)

@app.route(STREAM_ACCEPT_PATH, methods=["POST"])
def accept_stream():
    """ESP32-CAM sends MJPEG via multipart here."""
    global latest_frame, debug_overlay_frame, _last_fps, frame_count, fps_time

    try:
        content_type = request.content_type or ""
        if "multipart" not in content_type:
            return jsonify({"error": "Expected multipart stream"}), 400

        data = request.get_data()
        boundary = content_type.split("boundary=")[-1].strip()
        sep = f"--{boundary}".encode()

        parts = data.split(sep)
        for part in parts:
            if b"\r\n\r\n" not in part:
                continue
            header_end = part.index(b"\r\n\r\n") + 4
            jpeg = part[header_end:]
            if len(jpeg) < 100:
                continue
            arr = np.frombuffer(jpeg, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                continue
            frame = cv2.resize(frame, (CAM_W, CAM_H))

            with latest_frame_lock:
                latest_frame = frame

            error, cx, mask_px, dbg, mask = detect_lane_center(frame)

            depth_map = None
            if USE_DEPTH:
                with depth_lock:
                    depth_map = latest_depth_map
                if depth_map is not None:
                    min_d = float(np.min(depth_map))
                    mean_d = float(np.mean(depth_map))
                    with stats_lock:
                        stats["min_depth"] = round(min_d, 2)
                        stats["mean_depth"] = round(mean_d, 2)

            override_cmd = None
            if stats["mode"] == "auto" and USE_DEPTH and depth_map is not None:
                override_cmd = avoider.update(depth_map, CAM_W, CAM_H)
                with stats_lock:
                    stats["obstacle_state"] = avoider.get_state()

            if override_cmd is not None:
                send_motor_command(override_cmd)

            if depth_map is not None:
                d_norm = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX)
                d_norm = np.uint8(d_norm)
                d_color = cv2.applyColorMap(d_norm, cv2.COLORMAP_JET)
                h, w = dbg.shape[:2]
                blend = cv2.addWeighted(dbg, 0.8, d_color, 0.2, 0)

                zone_w = int(w * 0.6)
                zone_x1 = (w - zone_w) // 2
                zone_x2 = zone_x1 + zone_w
                zone_y1 = int(h * 0.55)
                zone_y2 = int(h * 0.95)
                cv2.rectangle(blend, (zone_x1, zone_y1), (zone_x2, zone_y2), (255, 255, 0), 2)

                if depth_map is not None:
                    min_idx = np.unravel_index(np.argmin(depth_map), depth_map.shape)
                    min_y, min_x = min_idx
                    cv2.circle(blend, (min_x, min_y), 8, (0, 0, 255), -1)
                    cv2.putText(blend, f"min:{min_d:.2f}m", (min_x + 10, min_y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)

                state_text = f"DEPTH {avoider.get_state().upper()}"
                cv2.putText(blend, state_text, (10, h - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                debug_overlay_frame = blend
            else:
                debug_overlay_frame = dbg

            frame_count += 1
            now = time.time()
            if now - fps_time >= 1.0:
                fps = frame_count / (now - fps_time)
                frame_count = 0
                fps_time = now
            else:
                fps = None

            if stats["mode"] == "auto" and override_cmd is None:
                steer = pid.compute(-error)
                apply_steering(steer, PID_CFG["base_speed"])
            if fps is not None:
                _last_fps[0] = round(fps, 1)
            with stats_lock:
                stats["fps"]        = _last_fps[0]
                stats["lane_error"] = round(error, 4)
                stats["mask_pixels"] = mask_px
                stats["center_x"]   = cx
    except Exception as e:
        logger.error(f"Stream processing error: {e}")
        return jsonify({"error": str(e)}), 500

    return jsonify({"status": "ok"})

@app.route("/mode")
def set_mode():
    m = request.args.get("m", "idle").lower()
    if m not in ("auto", "manual", "idle"):
        m = "idle"
    with stats_lock:
        stats["mode"] = m
    if m == "idle":
        pid.reset()
        avoider.reset()
        send_motor_command("S")
    elif m == "auto":
        pid.reset()
        avoider.reset()
        send_motor_command("F")
    elif m == "manual":
        pid.reset()
        avoider.reset()
        send_motor_command("S")
    return "ok"

@app.route("/control")
def control():
    cmd = request.args.get("cmd", "S").upper()
    if len(cmd) == 1 and cmd in ("F", "B", "L", "R", "S"):
        ok = send_motor_command(cmd)
        return jsonify({"ok": ok})
    return jsonify({"error": "Invalid cmd"}), 400

@app.route("/stats")
def get_stats():
    with stats_lock:
        return jsonify(dict(stats))

@app.route("/debug.jpg")
def debug_jpg():
    with debug_overlay_lock:
        frame = debug_overlay_frame
    if frame is None:
        return Response(status=204)
    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
    return Response(buf.tobytes(), mimetype="image/jpeg")

@app.route("/raw.jpg")
def raw_jpg():
    with latest_frame_lock:
        frame = latest_frame
    if frame is None:
        return Response(status=204)
    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return Response(buf.tobytes(), mimetype="image/jpeg")

@app.route("/health")
def health():
    return jsonify({"status": "ok"})

# ===== MAIN =====
def main():
    receiver_thread = threading.Thread(target=frame_receiver, daemon=True)
    receiver_thread.start()

    logger.info(f"Starting Flask server on {CFG['server']['host']}:{CFG['server']['port']}")
    app.run(
        host=CFG["server"]["host"],
        port=CFG["server"]["port"],
        debug=False,
        use_reloader=False,
        threaded=True,
    )

if __name__ == "__main__":
    main()
