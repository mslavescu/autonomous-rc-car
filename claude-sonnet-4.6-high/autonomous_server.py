#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════╗
║       ESP32-CAM Autonomous RC Car Server                     ║
║       Mono-Camera Lane Detection  +  PID Steering            ║
╠══════════════════════════════════════════════════════════════╣
║  Vision pipeline:                                            ║
║    Frame → Grayscale → Gaussian blur → Canny edges           ║
║    → ROI trapezoid mask → Hough lines → classify L/R         ║
║    → weighted average → lane-center error → PID              ║
║    → differential drive → ESP32-CAM /control endpoint        ║
╚══════════════════════════════════════════════════════════════╝

Usage:
    pip install -r requirements.txt
    python autonomous_server.py

    Then open  http://localhost:5000  in a browser.
"""

import cv2
import numpy as np
import requests
import time
import threading
import math
import json
import logging
import os
from collections import deque
from dataclasses import dataclass, asdict, field
from flask import Flask, Response, jsonify, request, send_from_directory
from typing import Optional, Tuple

from depth_estimator import DepthWorker, ObstacleState, DCFG

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("rc_car")


# ══════════════════════════════════════════════════════════════
#  CONFIGURATION
# ══════════════════════════════════════════════════════════════

@dataclass
class Config:
    # ── ESP32-CAM Network ──────────────────────────────────────
    ESP32_IP:        str   = "192.168.1.100"    # ← UPDATE this
    STREAM_PORT:     int   = 81
    CONTROL_PORT:    int   = 80

    # ── Dashboard ─────────────────────────────────────────────
    DASHBOARD_PORT:  int   = 5000
    DASHBOARD_HOST:  str   = "0.0.0.0"

    # ── Vision ────────────────────────────────────────────────
    FRAME_W:         int   = 320
    FRAME_H:         int   = 240
    CANNY_LO:        int   = 50
    CANNY_HI:        int   = 150
    HOUGH_THRESH:    int   = 50
    MIN_LINE_LEN:    int   = 40
    MAX_LINE_GAP:    int   = 150
    ROI_TOP:         float = 0.55   # ROI top edge as fraction of frame height
    MIN_SLOPE:       float = 0.25   # ignore nearly-horizontal lines
    SMOOTH_HISTORY:  int   = 5      # frames to average lane lines over

    # ── PID ───────────────────────────────────────────────────
    KP:              float = 0.45
    KI:              float = 0.005
    KD:              float = 0.15
    INTEGRAL_CLAMP:  float = 100.0

    # ── Driving ───────────────────────────────────────────────
    BASE_SPEED:      int   = 160
    MAX_SPEED:       int   = 220
    TURN_SCALE:      float = 0.8    # steering sensitivity (0–1)
    LOST_STOP_FRAMES:int   = 20     # stop after N consecutive no-lane frames

    # ── Obstacle avoidance ────────────────────────────────────
    OBSTACLE_ENABLED: bool = True   # set False to skip depth estimation

    # ── Safety ────────────────────────────────────────────────
    WATCHDOG_TIMEOUT:float = 2.0
    MAX_CMD_RATE:    float = 15.0   # commands/second to ESP32

    @property
    def stream_url(self) -> str:
        return f"http://{self.ESP32_IP}:{self.STREAM_PORT}/stream"

    @property
    def control_url(self) -> str:
        return f"http://{self.ESP32_IP}:{self.CONTROL_PORT}/control"

    @property
    def status_url(self) -> str:
        return f"http://{self.ESP32_IP}:{self.CONTROL_PORT}/status"


cfg = Config()


# ══════════════════════════════════════════════════════════════
#  PID CONTROLLER
# ══════════════════════════════════════════════════════════════

class PIDController:
    """Discrete PID with anti-windup clamping."""

    def __init__(self, kp: float, ki: float, kd: float):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self._integral  = 0.0
        self._prev_err  = 0.0
        self._prev_time = time.perf_counter()

    def reset(self):
        self._integral  = 0.0
        self._prev_err  = 0.0
        self._prev_time = time.perf_counter()

    def compute(self, error: float) -> float:
        now = time.perf_counter()
        dt  = max(now - self._prev_time, 0.001)

        # Integrator with anti-windup clamp
        self._integral += error * dt
        self._integral  = np.clip(
            self._integral, -cfg.INTEGRAL_CLAMP, cfg.INTEGRAL_CLAMP
        )

        derivative = (error - self._prev_err) / dt
        output     = self.kp * error + self.ki * self._integral + self.kd * derivative
        output     = float(np.clip(output, -255, 255))

        self._prev_err  = error
        self._prev_time = now
        return output

    def params(self) -> dict:
        return {"kp": self.kp, "ki": self.ki, "kd": self.kd}


# ══════════════════════════════════════════════════════════════
#  LANE DETECTOR  (mono camera vision)
# ══════════════════════════════════════════════════════════════

class LaneDetector:
    """
    Mono-camera lane detection using:
      1. Grayscale + Gaussian blur + Canny edge detection
      2. Trapezoidal ROI mask (road region)
      3. Probabilistic Hough line transform
      4. Classify lines as left / right by slope sign
      5. Length-weighted average per side
      6. Temporal smoothing over last N frames
      7. Lane-center error calculation
    """

    def __init__(self):
        self.w  = cfg.FRAME_W
        self.h  = cfg.FRAME_H
        self.cx = cfg.FRAME_W // 2
        self._left_hist  = deque(maxlen=cfg.SMOOTH_HISTORY)
        self._right_hist = deque(maxlen=cfg.SMOOTH_HISTORY)
        self.lost_count  = 0

    # ── Pre-processing ──────────────────────────────────────

    def _preprocess(self, frame: np.ndarray) -> np.ndarray:
        gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges   = cv2.Canny(blurred, cfg.CANNY_LO, cfg.CANNY_HI)
        return edges

    # ── Region of Interest ──────────────────────────────────

    def _roi(self, edges: np.ndarray) -> np.ndarray:
        h, w  = edges.shape
        top   = int(h * cfg.ROI_TOP)
        mask  = np.zeros_like(edges)
        poly  = np.array([[
            (0,              h),
            (int(w * 0.40),  top),
            (int(w * 0.60),  top),
            (w,              h),
        ]], dtype=np.int32)
        cv2.fillPoly(mask, poly, 255)
        return cv2.bitwise_and(edges, mask)

    # ── Hough detection ─────────────────────────────────────

    def _hough(self, masked: np.ndarray):
        return cv2.HoughLinesP(
            masked,
            rho=1,
            theta=np.pi / 180,
            threshold=cfg.HOUGH_THRESH,
            minLineLength=cfg.MIN_LINE_LEN,
            maxLineGap=cfg.MAX_LINE_GAP,
        )

    # ── Classify lines as left / right ──────────────────────

    def _classify(self, lines) -> Tuple[list, list]:
        left_fits, right_fits = [], []
        if lines is None:
            return left_fits, right_fits

        for line in lines:
            x1, y1, x2, y2 = line[0]
            dx = x2 - x1
            if dx == 0:
                continue
            slope     = (y2 - y1) / dx
            intercept = y1 - slope * x1
            length    = math.hypot(dx, y2 - y1)

            if abs(slope) < cfg.MIN_SLOPE:
                continue  # filter out nearly-horizontal noise

            if slope < 0:
                left_fits.append((slope, intercept, length))
            else:
                right_fits.append((slope, intercept, length))

        return left_fits, right_fits

    # ── Length-weighted average ──────────────────────────────

    @staticmethod
    def _weighted_avg(fits: list) -> Optional[Tuple[float, float]]:
        if not fits:
            return None
        total_w   = sum(f[2] for f in fits)
        avg_slope = sum(f[0] * f[2] for f in fits) / total_w
        avg_inter = sum(f[1] * f[2] for f in fits) / total_w
        return (avg_slope, avg_inter)

    # ── Temporal smoothing ──────────────────────────────────

    def _smooth(self, history: deque, new_line) -> Optional[Tuple[float, float]]:
        if new_line is not None:
            history.append(new_line)
        if not history:
            return None
        avg_slope = float(np.mean([l[0] for l in history]))
        avg_inter = float(np.mean([l[1] for l in history]))
        return (avg_slope, avg_inter)

    # ── Convert line params to pixel coords ─────────────────

    def _to_coords(self, params: Optional[Tuple[float, float]]) -> Optional[Tuple]:
        if params is None:
            return None
        slope, intercept = params
        if abs(slope) < 1e-6:
            return None
        try:
            y1 = self.h
            y2 = int(self.h * cfg.ROI_TOP)
            x1 = int((y1 - intercept) / slope)
            x2 = int((y2 - intercept) / slope)
        except (ZeroDivisionError, OverflowError):
            return None
        return x1, y1, x2, y2

    # ── Error calculation ────────────────────────────────────

    def _calc_error(self, lp, rp) -> Optional[float]:
        """
        Pixel offset of lane center vs. frame center.
        Positive = car is to the LEFT of center  → steer right.
        Negative = car is to the RIGHT of center → steer left.
        """
        lc = self._to_coords(lp)
        rc = self._to_coords(rp)

        if lc and rc:
            lane_cx = (lc[0] + rc[0]) // 2
            self.lost_count = 0
        elif lc:
            # Only left lane visible → we're near the left edge
            lane_cx = lc[0] + int(self.w * 0.30)
            self.lost_count = 0
        elif rc:
            # Only right lane visible → we're near the right edge
            lane_cx = rc[0] - int(self.w * 0.30)
            self.lost_count = 0
        else:
            self.lost_count += 1
            return None

        return float(lane_cx - self.cx)

    # ── Main detect method ───────────────────────────────────

    def detect(self, frame: np.ndarray) -> Tuple[Optional[float], np.ndarray, dict]:
        """
        Run full pipeline on one frame.

        Returns
        -------
        error        : pixel deviation from center (+ = steer right)
        vis_frame    : annotated frame for display
        debug        : dict with detection metadata
        """
        edges  = self._preprocess(frame)
        roi    = self._roi(edges)
        lines  = self._hough(roi)

        left_fits, right_fits = self._classify(lines)

        raw_left  = self._weighted_avg(left_fits)
        raw_right = self._weighted_avg(right_fits)

        left_line  = self._smooth(self._left_hist,  raw_left)
        right_line = self._smooth(self._right_hist, raw_right)

        error = self._calc_error(left_line, right_line)

        # ── Visualization ──────────────────────────────────
        vis = frame.copy()
        h, w = vis.shape[:2]

        lc = self._to_coords(left_line)
        rc = self._to_coords(right_line)

        if lc:
            cv2.line(vis, lc[:2], lc[2:], (0, 230, 60), 3)
        if rc:
            cv2.line(vis, rc[:2], rc[2:], (0, 230, 60), 3)

        # Draw lane fill polygon if both detected
        if lc and rc:
            pts = np.array([
                [lc[0], lc[1]], [lc[2], lc[3]],
                [rc[2], rc[3]], [rc[0], rc[1]]
            ], dtype=np.int32)
            overlay = vis.copy()
            cv2.fillPoly(overlay, [pts], (0, 100, 30))
            vis = cv2.addWeighted(overlay, 0.25, vis, 0.75, 0)

        # Frame center line
        cv2.line(vis, (self.cx, 0), (self.cx, h), (255, 220, 0), 1)

        # Lane center indicator + error arrow
        if error is not None:
            lane_cx = self.cx + int(error)
            color   = (0, 60, 255) if abs(error) > 20 else (0, 200, 255)
            cv2.line(vis, (lane_cx, int(h * 0.45)), (lane_cx, h), color, 2)
            cv2.arrowedLine(
                vis, (self.cx, int(h * 0.78)),
                (lane_cx, int(h * 0.78)), (200, 0, 255), 2, tipLength=0.3
            )

        # ROI boundary
        top = int(h * cfg.ROI_TOP)
        roi_pts = np.array([[
            (0, h), (int(w * 0.40), top), (int(w * 0.60), top), (w, h)
        ]], dtype=np.int32)
        cv2.polylines(vis, roi_pts, True, (180, 120, 0), 1)

        debug = {
            "left":  lc is not None,
            "right": rc is not None,
            "lines": len(lines) if lines is not None else 0,
            "lost":  self.lost_count,
        }
        return error, vis, debug


# ══════════════════════════════════════════════════════════════
#  MOTOR CONTROLLER
# ══════════════════════════════════════════════════════════════

class MotorController:
    """Sends speed commands to the ESP32-CAM with rate limiting."""

    def __init__(self):
        self._session      = requests.Session()
        self._session.timeout = 0.4
        self._last_time    = 0.0
        self._min_interval = 1.0 / cfg.MAX_CMD_RATE

    @staticmethod
    def steering_to_motors(steering: float, base: int) -> Tuple[int, int]:
        """
        Differential drive calculation.
          steering < 0 → turn left  (reduce left wheel speed)
          steering > 0 → turn right (reduce right wheel speed)
        """
        s     = steering * cfg.TURN_SCALE
        left  = base - s
        right = base + s

        # Normalize to keep within [−MAX, +MAX]
        scale = cfg.MAX_SPEED / max(abs(left), abs(right), cfg.MAX_SPEED)
        left  = int(np.clip(left  * scale, -cfg.MAX_SPEED, cfg.MAX_SPEED))
        right = int(np.clip(right * scale, -cfg.MAX_SPEED, cfg.MAX_SPEED))
        return left, right

    def send(self, left: int, right: int) -> bool:
        now = time.monotonic()
        if now - self._last_time < self._min_interval:
            return True  # silently rate-limited
        try:
            url = f"{cfg.control_url}?left={left}&right={right}"
            resp = self._session.get(url)
            self._last_time = now
            return resp.status_code == 200
        except requests.RequestException as exc:
            log.warning("Motor cmd failed: %s", exc)
            return False

    def stop(self):
        self.send(0, 0)


# ══════════════════════════════════════════════════════════════
#  MJPEG STREAM READER  (requests-based, avoids cv2 MJPEG bugs)
# ══════════════════════════════════════════════════════════════

class MJPEGReader(threading.Thread):
    """
    Reads an MJPEG stream by scanning for JPEG SOI (FF D8) / EOI (FF D9)
    markers in the raw byte stream.  Much more reliable than cv2.VideoCapture
    for embedded camera sources.
    """

    SOI = b"\xff\xd8"
    EOI = b"\xff\xd9"

    def __init__(self, url: str):
        super().__init__(daemon=True, name="MJPEGReader")
        self.url     = url
        self._frame  = None
        self._lock   = threading.Lock()
        self._running = True

    def run(self):
        while self._running:
            try:
                log.info("Connecting to stream: %s", self.url)
                with requests.get(self.url, stream=True, timeout=10) as resp:
                    buf = b""
                    log.info("Stream connected (HTTP %d)", resp.status_code)
                    for chunk in resp.iter_content(chunk_size=4096):
                        if not self._running:
                            return
                        buf += chunk
                        a = buf.find(self.SOI)
                        b = buf.find(self.EOI)
                        if a != -1 and b > a:
                            jpg  = buf[a: b + 2]
                            buf  = buf[b + 2:]
                            arr  = np.frombuffer(jpg, dtype=np.uint8)
                            img  = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                            if img is not None:
                                with self._lock:
                                    self._frame = img
            except Exception as exc:
                log.error("Stream error: %s — retrying in 2 s", exc)
            time.sleep(2)

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        with self._lock:
            if self._frame is None:
                return False, None
            return True, self._frame.copy()

    def stop(self):
        self._running = False


# ══════════════════════════════════════════════════════════════
#  AUTONOMOUS DRIVER  (orchestrates everything)
# ══════════════════════════════════════════════════════════════

class AutonomousDriver:
    def __init__(self):
        self.pid     = PIDController(cfg.KP, cfg.KI, cfg.KD)
        self.motors  = MotorController()
        self.lane    = LaneDetector()

        # ── Obstacle avoidance (async depth worker) ──────────
        self.depth_worker = DepthWorker(cfg.FRAME_W, cfg.FRAME_H) if cfg.OBSTACLE_ENABLED else None
        if self.depth_worker:
            self.depth_worker.start()
        self.obstacle_state = ObstacleState()

        # State
        self.mode        = "manual"  # "manual" | "auto"
        self.base_speed  = cfg.BASE_SPEED
        self.running     = True

        # Telemetry (updated every frame)
        self.fps         = 0.0
        self.error       = 0.0
        self.steering    = 0.0
        self.left_spd    = 0
        self.right_spd   = 0
        self.debug       = {}

        # Frame buffers (raw + annotated + depth view)
        self._raw_frame  = None
        self._vis_frame  = None
        self._dep_frame  = None      # depth visualization
        self._raw_lock   = threading.Lock()
        self._vis_lock   = threading.Lock()
        self._dep_lock   = threading.Lock()

        # FPS counter
        self._frame_count = 0
        self._fps_timer   = time.monotonic()
        self._last_frame  = time.monotonic()  # watchdog

    # ── Mode & parameter control ────────────────────────────

    def set_mode(self, mode: str):
        self.mode = mode
        if mode == "manual":
            self.pid.reset()
            self.motors.stop()
        log.info("Mode → %s", mode)

    def set_pid(self, kp=None, ki=None, kd=None):
        if kp is not None: self.pid.kp = float(kp)
        if ki is not None: self.pid.ki = float(ki)
        if kd is not None: self.pid.kd = float(kd)
        log.info("PID updated: %s", self.pid.params())

    def manual_drive(self, left: int, right: int):
        if self.mode == "manual":
            self.left_spd  = left
            self.right_spd = right
            self.motors.send(left, right)

    # ── Frame processing ────────────────────────────────────

    def process(self, frame: np.ndarray):
        now = time.monotonic()
        self._last_frame = now
        self._frame_count += 1

        # Resize to configured resolution
        if frame.shape[1] != cfg.FRAME_W or frame.shape[0] != cfg.FRAME_H:
            frame = cv2.resize(frame, (cfg.FRAME_W, cfg.FRAME_H))

        with self._raw_lock:
            self._raw_frame = frame.copy()

        # FPS
        elapsed = now - self._fps_timer
        if elapsed >= 1.0:
            self.fps          = self._frame_count / elapsed
            self._frame_count = 0
            self._fps_timer   = now

        # ── Autonomous mode ────────────────────────────────
        if self.mode == "auto":
            # 1. Submit frame to depth worker (non-blocking, async)
            if self.depth_worker:
                self.depth_worker.submit(frame)
                obs, dep_vis = self.depth_worker.get()
                self.obstacle_state = obs
                if dep_vis is not None:
                    with self._dep_lock:
                        self._dep_frame = dep_vis

            # 2. Lane detection (always runs, fast)
            err, vis, dbg = self.lane.detect(frame)
            self.debug = dbg

            # 3. Obstacle-aware drive decision
            obs = self.obstacle_state
            self._decide_drive(err, obs, dbg)

            # 4. Overlay obstacle HUD on lane-detection frame
            if self.depth_worker and obs.depth_ready:
                self.depth_worker.avoider.draw_obstacle_hud(vis, obs)

            self._add_hud(vis)
            with self._vis_lock:
                self._vis_frame = vis

        # ── Manual mode ────────────────────────────────────
        else:
            if self.depth_worker:
                self.depth_worker.submit(frame)   # keep depth running in manual too
                obs, dep_vis = self.depth_worker.get()
                self.obstacle_state = obs
                if dep_vis is not None:
                    with self._dep_lock:
                        self._dep_frame = dep_vis

            vis = frame.copy()
            cv2.rectangle(vis, (0, 0), (cfg.FRAME_W, 26), (0, 0, 0), -1)
            cv2.putText(vis, f"MANUAL  FPS:{self.fps:.1f}",
                        (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.50,
                        (0, 165, 255), 1)
            cv2.putText(vis, f"L:{self.left_spd:+4d}  R:{self.right_spd:+4d}",
                        (6, cfg.FRAME_H - 8), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (200, 200, 255), 1)
            with self._vis_lock:
                self._vis_frame = vis

    def _decide_drive(self, lane_error: Optional[float],
                      obs: ObstacleState, dbg: dict):
        """
        Merges lane-following PID output with obstacle avoidance commands.

        Priority:
          STOPPING → stop motors
          DANGER   → hard avoidance turn (overrides lane following)
          CAUTION  → lane following at reduced speed + steering bias
          CLEAR    → normal lane following
        """
        state = obs.state

        # ── STOPPING: complete motor stop ─────────────────
        if state == "stopping":
            self.motors.stop()
            self.left_spd = self.right_spd = 0
            self.steering = 0.0
            return

        # ── DANGER: hard turn toward clear side ───────────
        if state == "danger":
            l, r = self.depth_worker.avoider.avoidance_motors(obs)
            self.motors.send(l, r)
            self.left_spd, self.right_spd = l, r
            # Mirror steering for HUD (negative = left, positive = right)
            self.steering = -200.0 if obs.avoid_dir == "left" else 200.0
            return

        # ── CAUTION: blended driving ───────────────────────
        if state == "caution":
            speed = int(self.base_speed * DCFG.CAUTION_SPD_SCALE)
            bias  = self.depth_worker.avoider.caution_bias(obs) if self.depth_worker else 0.0
            if lane_error is not None:
                self.error    = lane_error
                raw_steer     = self.pid.compute(lane_error)
                self.steering = raw_steer + bias
            else:
                self.steering = bias * 1.5
            self.left_spd, self.right_spd = self.motors.steering_to_motors(
                self.steering, speed
            )
            self.motors.send(self.left_spd, self.right_spd)
            return

        # ── CLEAR: normal lane following ───────────────────
        if lane_error is not None:
            self.error    = lane_error
            self.steering = self.pid.compute(lane_error)
            self.left_spd, self.right_spd = self.motors.steering_to_motors(
                self.steering, self.base_speed
            )
            self.motors.send(self.left_spd, self.right_spd)
        else:
            if dbg.get("lost", 0) > cfg.LOST_STOP_FRAMES:
                self.motors.stop()
                self.left_spd = self.right_spd = 0

    def _add_hud(self, vis: np.ndarray):
        h, w = vis.shape[:2]
        cv2.rectangle(vis, (0, 0), (w, 26), (0, 0, 0), -1)

        # Mode + FPS
        cv2.putText(vis, f"AUTO  FPS:{self.fps:.1f}",
                    (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 230, 60), 1)

        # Lane status badge
        left_ok  = self.debug.get("left",  False)
        right_ok = self.debug.get("right", False)
        badge = "L+R" if (left_ok and right_ok) else ("L" if left_ok else ("R" if right_ok else "---"))
        badge_col = (0, 230, 60) if (left_ok or right_ok) else (0, 0, 220)
        cv2.putText(vis, f"Lane:{badge}", (w - 90, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, badge_col, 1)

        # Error + steering
        cv2.putText(vis,
                    f"err:{self.error:+.0f}px  steer:{self.steering:+.0f}",
                    (6, h - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)

        # Motor speeds + obstacle state
        obs_text = self.obstacle_state.state.upper() if self.obstacle_state.depth_ready else "DEPTH:LOADING"
        OBS_COLORS = {
            "CLEAR":    (0, 180, 60),
            "CAUTION":  (0, 165, 255),
            "DANGER":   (30, 30, 255),
            "STOPPING": (0, 0, 200),
            "DEPTH:LOADING": (80, 80, 80),
        }
        obs_col = OBS_COLORS.get(obs_text, (180, 180, 180))
        cv2.putText(vis,
                    f"L:{self.left_spd:+4d}  R:{self.right_spd:+4d}  [{obs_text}]",
                    (6, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.40, obs_col, 1)

    # ── MJPEG output generators ──────────────────────────────

    def generate_stream(self):
        """Main annotated stream (lane overlay + obstacle HUD)."""
        placeholder = np.zeros((cfg.FRAME_H, cfg.FRAME_W, 3), dtype=np.uint8)
        cv2.putText(placeholder, "Waiting for ESP32-CAM...",
                    (10, cfg.FRAME_H // 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (60, 60, 60), 1)

        while True:
            with self._vis_lock:
                frame = self._vis_frame if self._vis_frame is not None else placeholder

            ok, buf = cv2.imencode(".jpg", frame,
                                   [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" +
                       buf.tobytes() + b"\r\n")
            time.sleep(0.033)

    def generate_depth_stream(self):
        """Depth visualization stream (colorized depth + zone overlays)."""
        placeholder = np.zeros((cfg.FRAME_H, cfg.FRAME_W, 3), dtype=np.uint8)
        if cfg.OBSTACLE_ENABLED:
            cv2.putText(placeholder, "Loading MiDaS depth model...",
                        (8, cfg.FRAME_H // 2), cv2.FONT_HERSHEY_SIMPLEX,
                        0.42, (60, 60, 60), 1)
        else:
            cv2.putText(placeholder, "Depth estimation disabled",
                        (8, cfg.FRAME_H // 2), cv2.FONT_HERSHEY_SIMPLEX,
                        0.42, (80, 40, 40), 1)

        while True:
            with self._dep_lock:
                frame = self._dep_frame if self._dep_frame is not None else placeholder

            ok, buf = cv2.imencode(".jpg", frame,
                                   [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" +
                       buf.tobytes() + b"\r\n")
            time.sleep(0.05)  # depth updates slower than camera FPS

    # ── Watchdog ────────────────────────────────────────────

    def watchdog_loop(self):
        while self.running:
            if (time.monotonic() - self._last_frame > cfg.WATCHDOG_TIMEOUT
                    and self.mode == "auto"):
                log.warning("Watchdog: no frame → stopping")
                self.motors.stop()
            time.sleep(0.5)

    # ── Status dict ─────────────────────────────────────────

    def status(self) -> dict:
        return {
            "mode":         self.mode,
            "fps":          round(self.fps, 1),
            "error_px":     round(self.error, 1),
            "steering":     round(self.steering, 1),
            "left_speed":   self.left_spd,
            "right_speed":  self.right_spd,
            "base_speed":   self.base_speed,
            "pid":          self.pid.params(),
            "lane":         self.debug,
            "obstacle":     self.obstacle_state.as_dict(),
            "connected":    (time.monotonic() - self._last_frame) < 3.0,
        }


# ══════════════════════════════════════════════════════════════
#  FLASK API + DASHBOARD SERVER
# ══════════════════════════════════════════════════════════════

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
app        = Flask(__name__, static_folder=SCRIPT_DIR)
driver     = AutonomousDriver()


@app.route("/")
def index():
    return send_from_directory(SCRIPT_DIR, "dashboard.html")


@app.route("/video_feed")
def video_feed():
    return Response(
        driver.generate_stream(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/depth_feed")
def depth_feed():
    """Colorized MiDaS depth map with obstacle zone overlays."""
    return Response(
        driver.generate_depth_stream(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/api/status")
def api_status():
    return jsonify(driver.status())


@app.route("/api/mode", methods=["POST"])
def api_mode():
    data = request.get_json(force=True)
    mode = data.get("mode", "manual")
    if mode not in ("manual", "auto"):
        return jsonify({"error": "mode must be manual or auto"}), 400
    driver.set_mode(mode)
    return jsonify({"ok": True, "mode": mode})


@app.route("/api/control", methods=["POST"])
def api_control():
    data  = request.get_json(force=True)
    left  = int(np.clip(data.get("left",  0), -255, 255))
    right = int(np.clip(data.get("right", 0), -255, 255))
    driver.manual_drive(left, right)
    return jsonify({"ok": True})


@app.route("/api/pid", methods=["POST"])
def api_pid():
    data = request.get_json(force=True)
    driver.set_pid(
        kp=data.get("kp"),
        ki=data.get("ki"),
        kd=data.get("kd"),
    )
    if "base_speed" in data:
        driver.base_speed = int(np.clip(data["base_speed"], 0, 255))
    return jsonify({"ok": True, **driver.pid.params(),
                    "base_speed": driver.base_speed})


@app.route("/api/stop", methods=["POST"])
def api_stop():
    driver.motors.stop()
    driver.left_spd = driver.right_spd = 0
    return jsonify({"ok": True})


@app.route("/api/config", methods=["GET"])
def api_config():
    return jsonify({
        "esp32_ip":        cfg.ESP32_IP,
        "stream_url":      cfg.stream_url,
        "frame_size":      f"{cfg.FRAME_W}×{cfg.FRAME_H}",
        "obstacle_enabled": cfg.OBSTACLE_ENABLED,
        "depth_model":     "MiDaS_small",
    })


@app.route("/api/obstacle_config", methods=["POST"])
def api_obstacle_config():
    """Live-tune obstacle detection thresholds."""
    data = request.get_json(force=True)
    if "near_danger_t" in data:
        DCFG.NEAR_DANGER_T    = float(np.clip(data["near_danger_t"],   0.05, 0.95))
    if "center_caution_t" in data:
        DCFG.CENTER_CAUTION_T = float(np.clip(data["center_caution_t"], 0.05, 0.95))
    if "obstacle_sigma" in data:
        DCFG.OBSTACLE_SIGMA   = float(np.clip(data["obstacle_sigma"],   0.3,  3.0))
    if "caution_speed_scale" in data:
        DCFG.CAUTION_SPD_SCALE = float(np.clip(data["caution_speed_scale"], 0.3, 1.0))
    return jsonify({
        "ok":               True,
        "near_danger_t":    DCFG.NEAR_DANGER_T,
        "center_caution_t": DCFG.CENTER_CAUTION_T,
        "obstacle_sigma":   DCFG.OBSTACLE_SIGMA,
        "caution_spd_scale":DCFG.CAUTION_SPD_SCALE,
    })


# ══════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════

def main():
    print("""
╔══════════════════════════════════════════════════════╗
║     ESP32-CAM Autonomous RC Car Server               ║
╠══════════════════════════════════════════════════════╣""")
    print(f"║  ESP32-CAM stream : {cfg.stream_url:<32}║")
    print(f"║  Dashboard        : http://localhost:{cfg.DASHBOARD_PORT:<16}║")
    print("""╚══════════════════════════════════════════════════════╝
    """)

    # Stream reader thread
    reader = MJPEGReader(cfg.stream_url)
    reader.start()

    # Frame processor loop
    def read_loop():
        while driver.running:
            ok, frame = reader.read()
            if ok and frame is not None:
                driver.process(frame)
            else:
                time.sleep(0.01)

    processor = threading.Thread(target=read_loop, daemon=True, name="Processor")
    processor.start()

    # Safety watchdog
    watchdog = threading.Thread(target=driver.watchdog_loop, daemon=True,
                                name="Watchdog")
    watchdog.start()

    # Flask dashboard server
    try:
        app.run(
            host=cfg.DASHBOARD_HOST,
            port=cfg.DASHBOARD_PORT,
            debug=False,
            threaded=True,
            use_reloader=False,
        )
    except KeyboardInterrupt:
        log.info("Shutting down...")
        driver.running = False
        driver.motors.stop()
        if driver.depth_worker:
            driver.depth_worker.stop()
        reader.stop()


if __name__ == "__main__":
    main()
