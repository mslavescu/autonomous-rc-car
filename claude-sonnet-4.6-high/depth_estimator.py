#!/usr/bin/env python3
"""
depth_estimator.py — Monocular Depth Estimation + Obstacle Avoidance
════════════════════════════════════════════════════════════════════

Uses MiDaS_small (Intel ISL) for efficient single-camera depth estimation.
MiDaS outputs relative inverse depth: HIGHER values = CLOSER to camera.

First run downloads the model weights (~30 MB) from torch hub.

Depth → Obstacle pipeline
──────────────────────────
  depth map  →  adaptive threshold  →  obstacle mask
                                              │
           ┌──────────────────────────────────┤
           │                                  │
        Near zone          Left / Center / Right zones
      (center-bottom)          (lower 50% of frame)
           │                                  │
    near_score > T?               zone scores
           │                                  │
           └──────────────┬───────────────────┘
                          ▼
                   State machine
                    ┌─────────┐
                    │  CLEAR  │ ← all zones below threshold
                    └────┬────┘
                         │ center_score rises
                    ┌────▼────┐
                    │ CAUTION │ ← reduce speed, gentle avoidance bias
                    └────┬────┘
                         │ near_score rises (confirmed over N frames)
                    ┌────▼────┐
                    │ DANGER  │ ← hard turn toward clearer side
                    └────┬────┘
                         │ all sides blocked
                    ┌────▼──────┐
                    │ STOPPING  │ ← stop motors
                    └───────────┘

Hysteresis: entering a worse state requires DANGER_CONFIRM frames.
            returning to CLEAR requires CLEAR_CONFIRM frames.
"""

import cv2
import numpy as np
import threading
import queue
import time
import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Tuple

log = logging.getLogger("depth")

# ── Optional PyTorch import ───────────────────────────────────────
try:
    import torch
    import torch.nn.functional as F
    _TORCH_OK = True
except ImportError:
    _TORCH_OK = False
    log.warning(
        "PyTorch not found — depth/obstacle module disabled. "
        "Install: pip install torch torchvision"
    )


# ══════════════════════════════════════════════════════════════════
#  TUNABLE THRESHOLDS
# ══════════════════════════════════════════════════════════════════

@dataclass
class DepthConfig:
    # ── Model ─────────────────────────────────────────────────
    MODEL_TYPE:        str   = "MiDaS_small"

    # ── Adaptive threshold: pixels at background + k*std are obstacles
    OBSTACLE_SIGMA:    float = 1.2   # multiplier on std for obstacle detection

    # ── Zone fraction thresholds (0–1: what fraction of a zone must be
    #    obstructed before we escalate state)
    NEAR_DANGER_T:     float = 0.35  # near zone → DANGER
    CENTER_CAUTION_T:  float = 0.25  # center zone → CAUTION
    SIDE_BLOCKED_T:    float = 0.45  # both sides must be THIS blocked to STOP

    # ── Hysteresis frames
    DANGER_CONFIRM:    int   = 3     # consecutive frames to enter DANGER
    CAUTION_CONFIRM:   int   = 2
    CLEAR_CONFIRM:     int   = 5     # consecutive frames to return to CLEAR

    # ── Avoidance drive commands (differential motor values)
    AVOID_INNER_SPD:   int   = -60   # inner wheel during avoidance turn
    AVOID_OUTER_SPD:   int   = 170   # outer wheel during avoidance turn
    BACKUP_SPD:        int   = -120  # reverse when truly stuck

    # ── Caution blend
    CAUTION_SPD_SCALE: float = 0.60  # speed multiplier in caution state
    CAUTION_BIAS:      float = 70.0  # extra steering pixels toward clear side

    # ── Visualization
    DEPTH_ALPHA:       float = 0.55  # depth overlay transparency

DCFG = DepthConfig()


# ══════════════════════════════════════════════════════════════════
#  DEPTH ESTIMATOR  (wraps MiDaS)
# ══════════════════════════════════════════════════════════════════

class DepthEstimator:
    """
    Loads MiDaS_small asynchronously.  Call estimate() only after .ready == True.
    Output is float32 depth map, same H×W as input frame.
    Higher values = closer to camera (relative inverse depth).
    """

    def __init__(self):
        self.ready  = False
        self.error  = None
        self.device = None
        self._model = None
        self._tfm   = None
        self._lock  = threading.Lock()

        if _TORCH_OK:
            threading.Thread(target=self._load, daemon=True,
                             name="MiDaS_Loader").start()
        else:
            self.error = "PyTorch not installed"

    def _load(self):
        try:
            log.info("Loading %s (first run downloads ~30 MB)…", DCFG.MODEL_TYPE)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

            model = torch.hub.load(
                "intel-isl/MiDaS", DCFG.MODEL_TYPE,
                trust_repo=True, verbose=False,
            )
            model.to(device).eval()

            transforms = torch.hub.load(
                "intel-isl/MiDaS", "transforms",
                trust_repo=True, verbose=False,
            )
            tfm = transforms.small_transform

            with self._lock:
                self._model  = model
                self._tfm    = tfm
                self.device  = device
                self.ready   = True

            log.info("MiDaS ready on %s", device)

        except Exception as exc:
            self.error = str(exc)
            log.error("MiDaS load failed: %s", exc)

    def estimate(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """
        Returns float32 H×W depth map or None if not ready / error.
        Thread-safe.
        """
        with self._lock:
            if not self.ready:
                return None
            model, tfm, device = self._model, self._tfm, self.device

        try:
            img    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            batch  = tfm(img).to(device)

            with torch.no_grad():
                pred = model(batch)
                pred = F.interpolate(
                    pred.unsqueeze(1),
                    size=frame.shape[:2],
                    mode="bicubic",
                    align_corners=False,
                ).squeeze()

            return pred.cpu().numpy().astype(np.float32)

        except Exception as exc:
            log.warning("Depth inference error: %s", exc)
            return None


# ══════════════════════════════════════════════════════════════════
#  OBSTACLE STATE
# ══════════════════════════════════════════════════════════════════

@dataclass
class ObstacleState:
    state:         str   = "clear"   # clear | caution | danger | stopping
    near_score:    float = 0.0       # fraction of near zone obstructed
    left_score:    float = 0.0
    center_score:  float = 0.0
    right_score:   float = 0.0
    avoid_dir:     str   = ""        # "left" | "right" | "back" | ""
    depth_ready:   bool  = False
    depth_fps:     float = 0.0

    def as_dict(self) -> dict:
        return {
            "state":        self.state,
            "near":         round(self.near_score,   2),
            "left":         round(self.left_score,   2),
            "center":       round(self.center_score, 2),
            "right":        round(self.right_score,  2),
            "avoid_dir":    self.avoid_dir,
            "depth_ready":  self.depth_ready,
            "depth_fps":    round(self.depth_fps, 1),
        }


# ══════════════════════════════════════════════════════════════════
#  OBSTACLE AVOIDER  (zone analysis + state machine)
# ══════════════════════════════════════════════════════════════════

class ObstacleAvoider:
    """
    Analyzes a depth map and applies a hysteretic state machine to decide
    whether to keep driving, slow down, turn, or stop.
    """

    # Zone geometry as fractions of frame dimensions
    # ┌─────────────────────────────┐  ← 0
    # │          (ignored)          │
    # ├──────┬──────────┬──────┤  ← ROI_TOP (40% from top)
    # │ LEFT │  CENTER  │ RIGHT│
    # │      │          │      │
    # │      ├──────────┤      │  ← NEAR_TOP (70% from top)
    # │      │   NEAR   │      │
    # └──────┴──────────┴──────┘  ← 100%

    ROI_TOP  = 0.40
    NEAR_TOP = 0.68
    SIDE_W   = 0.28   # each side zone width fraction

    def __init__(self, frame_w: int, frame_h: int):
        self.w = frame_w
        self.h = frame_h

        # State machine
        self._state         = "clear"
        self._consec_worse  = 0   # consecutive frames getting worse
        self._consec_better = 0   # consecutive frames getting better

        # Temporal smoothing
        self._score_hist = deque(maxlen=4)

    def _zone_score(self, depth_roi: np.ndarray, mask: np.ndarray) -> float:
        """Fraction of masked zone pixels classified as obstacles."""
        region = depth_roi[mask]
        if region.size == 0:
            return 0.0

        # Adaptive threshold: background percentile + k * std
        background = float(np.percentile(region, 40))
        std        = float(np.std(region))
        threshold  = background + DCFG.OBSTACLE_SIGMA * std

        return float(np.mean(region > threshold))

    def _zone_masks(self, h: int, w: int) -> dict:
        """Build boolean masks for each analysis zone."""
        roi_y  = int(h * self.ROI_TOP)
        near_y = int(h * self.NEAR_TOP)
        side_w = int(w * self.SIDE_W)
        cx1    = side_w
        cx2    = w - side_w

        roi_h = h - roi_y

        left   = np.zeros((roi_h, w), dtype=bool)
        center = np.zeros((roi_h, w), dtype=bool)
        right  = np.zeros((roi_h, w), dtype=bool)
        near   = np.zeros((roi_h, w), dtype=bool)

        left[:,   :cx1]   = True
        center[:, cx1:cx2] = True
        right[:,  cx2:]   = True

        near_row = near_y - roi_y
        near[near_row:, cx1:cx2] = True

        return {
            "roi_y":  roi_y,
            "left":   left,
            "center": center,
            "right":  right,
            "near":   near,
        }

    def analyze(self, depth_map: np.ndarray) -> "ObstacleState":
        """
        Analyse depth map and update state machine.
        Returns an ObstacleState describing the current situation.
        """
        h, w  = depth_map.shape
        zones = self._zone_masks(h, w)
        roi_y = zones["roi_y"]
        roi   = depth_map[roi_y:, :]

        near_s   = self._zone_score(roi, zones["near"])
        left_s   = self._zone_score(roi, zones["left"])
        center_s = self._zone_score(roi, zones["center"])
        right_s  = self._zone_score(roi, zones["right"])

        # Temporally smooth scores
        self._score_hist.append((near_s, left_s, center_s, right_s))
        near_s, left_s, center_s, right_s = np.mean(self._score_hist, axis=0)

        # ── Avoidance direction ─────────────────────────────
        if left_s < right_s and left_s < DCFG.SIDE_BLOCKED_T:
            avoid_dir = "left"
        elif right_s < left_s and right_s < DCFG.SIDE_BLOCKED_T:
            avoid_dir = "right"
        elif left_s < right_s:
            avoid_dir = "left"   # both blocked, pick less-blocked side
        else:
            avoid_dir = "right"

        # Both sides severely blocked → reverse
        if left_s > DCFG.SIDE_BLOCKED_T and right_s > DCFG.SIDE_BLOCKED_T:
            avoid_dir = "back"

        # ── Desired state ───────────────────────────────────
        if near_s > DCFG.NEAR_DANGER_T:
            desired = "danger" if avoid_dir != "back" else "stopping"
        elif center_s > DCFG.CENTER_CAUTION_T:
            desired = "caution"
        else:
            desired = "clear"

        # ── Hysteresis ──────────────────────────────────────
        state_rank = {"clear": 0, "caution": 1, "danger": 2, "stopping": 3}
        current_r = state_rank.get(self._state, 0)
        desired_r = state_rank.get(desired, 0)

        if desired_r > current_r:
            self._consec_worse  += 1
            self._consec_better  = 0
            confirm = DCFG.DANGER_CONFIRM if desired_r >= 2 else DCFG.CAUTION_CONFIRM
            if self._consec_worse >= confirm:
                self._state = desired
        elif desired_r < current_r:
            self._consec_better += 1
            self._consec_worse   = 0
            if self._consec_better >= DCFG.CLEAR_CONFIRM:
                self._state = desired
        else:
            self._consec_worse  = 0
            self._consec_better = 0

        return ObstacleState(
            state        = self._state,
            near_score   = float(near_s),
            left_score   = float(left_s),
            center_score = float(center_s),
            right_score  = float(right_s),
            avoid_dir    = avoid_dir,
            depth_ready  = True,
        )

    # ── Motor override commands ──────────────────────────────

    @staticmethod
    def avoidance_motors(obs: "ObstacleState") -> Tuple[int, int]:
        """
        Return (left, right) motor speeds for the given obstacle state.
        Called only when lane-following is overridden.
        """
        if obs.state == "stopping":
            return 0, 0

        if obs.state == "danger":
            if obs.avoid_dir == "left":
                return DCFG.AVOID_INNER_SPD, DCFG.AVOID_OUTER_SPD
            elif obs.avoid_dir == "right":
                return DCFG.AVOID_OUTER_SPD, DCFG.AVOID_INNER_SPD
            else:  # back
                return DCFG.BACKUP_SPD, DCFG.BACKUP_SPD

        return 0, 0  # shouldn't reach here

    @staticmethod
    def caution_bias(obs: "ObstacleState") -> float:
        """
        Steering pixel bias to add on top of PID during caution.
        Negative = steer left, Positive = steer right.
        """
        strength = obs.center_score / max(DCFG.CENTER_CAUTION_T, 0.01)
        strength = min(strength, 2.0)
        if obs.avoid_dir == "left":
            return -DCFG.CAUTION_BIAS * strength
        elif obs.avoid_dir == "right":
            return  DCFG.CAUTION_BIAS * strength
        return 0.0

    # ── Visualization ────────────────────────────────────────

    def render_depth_view(
        self,
        frame: np.ndarray,
        depth_map: np.ndarray,
        obs: "ObstacleState",
    ) -> np.ndarray:
        """
        Returns a BGR image showing the colorized depth map with zone
        overlays and obstacle annotations.  Same size as input frame.
        """
        h, w = frame.shape[:2]

        # ── Colorize depth (INFERNO: dark=far, bright/warm=near) ──
        depth_u8 = cv2.normalize(
            depth_map, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U
        )
        depth_color = cv2.applyColorMap(depth_u8, cv2.COLORMAP_INFERNO)

        # ── Blend with original frame ──────────────────────────────
        vis = cv2.addWeighted(frame, 1 - DCFG.DEPTH_ALPHA,
                              depth_color, DCFG.DEPTH_ALPHA, 0)

        # ── Draw analysis zones ────────────────────────────────────
        roi_y  = int(h * self.ROI_TOP)
        near_y = int(h * self.NEAR_TOP)
        side_w = int(w * self.SIDE_W)
        cx1    = side_w
        cx2    = w - side_w

        STATE_COLORS = {
            "clear":    (0, 230, 60),
            "caution":  (0, 165, 255),
            "danger":   (0, 50,  255),
            "stopping": (0, 0,   220),
        }
        SCORE_COLORS = {
            "ok":   (0, 200, 60),
            "warn": (0, 165, 255),
            "bad":  (0, 50,  255),
        }

        def score_color(s: float) -> tuple:
            if s > DCFG.NEAR_DANGER_T:
                return SCORE_COLORS["bad"]
            if s > DCFG.CENTER_CAUTION_T:
                return SCORE_COLORS["warn"]
            return SCORE_COLORS["ok"]

        # LEFT zone outline
        cv2.rectangle(vis, (0, roi_y), (cx1, h),
                      score_color(obs.left_score), 2)
        # RIGHT zone outline
        cv2.rectangle(vis, (cx2, roi_y), (w - 1, h),
                      score_color(obs.right_score), 2)
        # CENTER zone outline
        cv2.rectangle(vis, (cx1, roi_y), (cx2, h),
                      score_color(obs.center_score), 2)
        # NEAR zone (solid fill overlay when dangerous)
        if obs.near_score > DCFG.NEAR_DANGER_T:
            overlay = vis.copy()
            cv2.rectangle(overlay, (cx1, near_y), (cx2, h), (0, 0, 200), -1)
            vis = cv2.addWeighted(overlay, 0.30, vis, 0.70, 0)

        # ── Zone score labels ──────────────────────────────────────
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(vis, f"L {obs.left_score:.2f}",
                    (4, h - 8), font, 0.38, score_color(obs.left_score), 1)
        cv2.putText(vis, f"C {obs.center_score:.2f}",
                    (cx1 + 4, h - 8), font, 0.38, score_color(obs.center_score), 1)
        cv2.putText(vis, f"R {obs.right_score:.2f}",
                    (cx2 + 4, h - 8), font, 0.38, score_color(obs.right_score), 1)
        cv2.putText(vis, f"N {obs.near_score:.2f}",
                    (cx1 + 4, h - 20), font, 0.38, score_color(obs.near_score), 1)

        # ── State banner ──────────────────────────────────────────
        state_col = STATE_COLORS.get(obs.state, (200, 200, 200))
        cv2.rectangle(vis, (0, 0), (w, 24), (0, 0, 0), -1)
        cv2.putText(vis, f"DEPTH  [{obs.state.upper()}]",
                    (6, 17), font, 0.52, state_col, 1)
        cv2.putText(vis, f"FPS:{obs.depth_fps:.1f}",
                    (w - 62, 17), font, 0.42, (80, 80, 80), 1)

        # ── Avoidance arrow ───────────────────────────────────────
        if obs.state in ("danger", "caution") and obs.avoid_dir:
            arrow_y = 50
            if obs.avoid_dir == "left":
                cv2.arrowedLine(vis, (w//2 + 30, arrow_y), (w//2 - 30, arrow_y),
                                state_col, 3, tipLength=0.4)
            elif obs.avoid_dir == "right":
                cv2.arrowedLine(vis, (w//2 - 30, arrow_y), (w//2 + 30, arrow_y),
                                state_col, 3, tipLength=0.4)
            elif obs.avoid_dir == "back":
                cv2.arrowedLine(vis, (w//2, arrow_y - 20), (w//2, arrow_y + 20),
                                state_col, 3, tipLength=0.4)

        return vis

    def draw_obstacle_hud(self, vis: np.ndarray, obs: "ObstacleState"):
        """
        Draws a compact obstacle overlay on the MAIN video frame.
        Call after lane detection is drawn.
        """
        if obs.state == "clear":
            return

        h, w = vis.shape[:2]
        STATE_COLORS = {
            "caution":  (0, 165, 255),
            "danger":   (30, 30,  255),
            "stopping": (0, 0,    220),
        }
        col = STATE_COLORS.get(obs.state, (200, 200, 200))

        # Flashing border in danger state
        if obs.state in ("danger", "stopping"):
            if int(time.time() * 4) % 2 == 0:
                cv2.rectangle(vis, (0, 0), (w - 1, h - 1), col, 3)

        # Top-right badge
        badge_text = obs.state.upper()
        (tw, th), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        bx = w - tw - 10
        by = 28
        cv2.rectangle(vis, (bx - 4, by - th - 2), (bx + tw + 4, by + 4), col, -1)
        cv2.putText(vis, badge_text, (bx, by),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        # Avoid direction arrow (bottom center)
        arrow_cx = w // 2
        arrow_y  = h - 45
        if obs.avoid_dir == "left":
            cv2.arrowedLine(vis, (arrow_cx + 25, arrow_y),
                            (arrow_cx - 25, arrow_y), col, 2, tipLength=0.4)
        elif obs.avoid_dir == "right":
            cv2.arrowedLine(vis, (arrow_cx - 25, arrow_y),
                            (arrow_cx + 25, arrow_y), col, 2, tipLength=0.4)
        elif obs.avoid_dir == "back":
            cv2.arrowedLine(vis, (arrow_cx, arrow_y - 15),
                            (arrow_cx, arrow_y + 15), col, 2, tipLength=0.4)


# ══════════════════════════════════════════════════════════════════
#  DEPTH WORKER  (background async thread)
# ══════════════════════════════════════════════════════════════════

class DepthWorker(threading.Thread):
    """
    Runs MiDaS depth estimation in a background thread.
    Non-blocking design: submit frames via submit(), read results via get().
    Processes frames as fast as possible; skips frames when busy.
    """

    def __init__(self, frame_w: int, frame_h: int):
        super().__init__(daemon=True, name="DepthWorker")
        self._in_q    = queue.Queue(maxsize=2)
        self._lock    = threading.Lock()
        self._running = True

        self.estimator = DepthEstimator()
        self.avoider   = ObstacleAvoider(frame_w, frame_h)

        # Latest results
        self._obs      = ObstacleState()
        self._depth_vis: Optional[np.ndarray] = None

        # FPS tracking
        self._fps_count = 0
        self._fps_timer = time.monotonic()
        self._depth_fps = 0.0

    @property
    def model_ready(self) -> bool:
        return self.estimator.ready

    @property
    def model_error(self) -> Optional[str]:
        return self.estimator.error

    def submit(self, frame: np.ndarray):
        """Submit a frame for depth processing. Non-blocking — drops if busy."""
        try:
            self._in_q.put_nowait(frame.copy())
        except queue.Full:
            pass

    def get(self) -> Tuple["ObstacleState", Optional[np.ndarray]]:
        """Return (latest ObstacleState, depth visualization frame). Thread-safe."""
        with self._lock:
            return self._obs, self._depth_vis

    def run(self):
        log.info("DepthWorker thread started")
        while self._running:
            try:
                frame = self._in_q.get(timeout=1.0)
            except queue.Empty:
                continue

            if not self.estimator.ready:
                # Model still loading — return placeholder state
                with self._lock:
                    self._obs = ObstacleState(depth_ready=False)
                continue

            depth_map = self.estimator.estimate(frame)
            if depth_map is None:
                continue

            obs = self.avoider.analyze(depth_map)

            # FPS tracking
            self._fps_count += 1
            elapsed = time.monotonic() - self._fps_timer
            if elapsed >= 1.0:
                self._depth_fps = self._fps_count / elapsed
                self._fps_count = 0
                self._fps_timer = time.monotonic()

            obs.depth_fps   = self._depth_fps
            obs.depth_ready = True

            depth_vis = self.avoider.render_depth_view(frame, depth_map, obs)

            with self._lock:
                self._obs       = obs
                self._depth_vis = depth_vis

    def stop(self):
        self._running = False
