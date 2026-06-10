import cv2
import numpy as np
from .lane_detector import LaneDetector
from .obstacle_detector import ObstacleDetector


class VisionPipeline:
    """
    Combines lane detection and obstacle detection into a unified
    autonomous driving perception pipeline.
    """

    def __init__(self, debug=False):
        self.lane_detector = LaneDetector(debug=debug)
        self.obstacle_detector = ObstacleDetector(debug=debug)
        self.debug = debug

        # State
        self.frame_count = 0
        self.last_lane_result = None
        self.last_obstacle_result = None

    def process(self, frame):
        """
        Process a single frame and return driving decisions.

        Returns:
            dict with:
                - action: 'forward' | 'backward' | 'left' | 'right' | 'stop'
                - speed: int (0-255)
                - steering: float (-1.0 to 1.0)
                - lane_confidence: float
                - obstacle_detected: bool
                - obstacle_direction: str
                - debug_image: numpy array
        """
        if frame is None:
            return self._emergency_stop()

        self.frame_count += 1

        # Run lane detection
        lane_result = self.lane_detector.detect(frame)
        self.last_lane_result = lane_result

        # Run obstacle detection
        obstacle_result = self.obstacle_detector.detect(frame)
        self.last_obstacle_result = obstacle_result

        # Make driving decision
        decision = self._make_decision(lane_result, obstacle_result)

        # Build debug image
        debug_image = None
        if self.debug:
            debug_image = frame.copy()
            h, w = frame.shape[:2]

            # Overlay lane info
            if lane_result.get("debug_image") is not None:
                debug_image = lane_result["debug_image"]

            # Overlay obstacle info
            if obstacle_result.get("debug_image") is not None:
                # Blend obstacle overlay
                for obs in obstacle_result.get("obstacles", []):
                    x, y = obs["x"], obs["y"]
                    ow, oh = obs["width"], obs["height"]
                    color = (0, 0, 255) if obs["depth_estimate"] < 0.3 else (255, 255, 0)
                    cv2.rectangle(
                        debug_image,
                        (x - ow // 2, y - oh // 2),
                        (x + ow // 2, y + oh // 2),
                        color, 2
                    )

            # Draw decision text
            cv2.putText(
                debug_image,
                f"Action: {decision['action']} Speed: {decision['speed']}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
            )
            cv2.putText(
                debug_image,
                f"Steering: {decision['steering']:.2f} Lane: {lane_result['confidence']:.2f}",
                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1
            )
            if obstacle_result["has_obstacle"]:
                cv2.putText(
                    debug_image,
                    f"OBSTACLE: {obstacle_result['obstacle_direction']}",
                    (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2
                )

        decision["debug_image"] = debug_image
        return decision

    def _make_decision(self, lane_result, obstacle_result):
        """
        Combine lane and obstacle information into a driving decision.

        Priority: obstacle avoidance > lane following > default forward
        """
        # Priority 1: Obstacle avoidance
        if obstacle_result["has_obstacle"]:
            return self._avoid_obstacle(obstacle_result)

        # Priority 2: Lane following
        steering = lane_result["steering"]
        confidence = lane_result["confidence"]

        if confidence < 0.3:
            # Low confidence - drive straight slowly
            return {
                "action": "forward",
                "speed": 100,
                "steering": 0.0,
                "lane_confidence": confidence,
                "obstacle_detected": False,
                "obstacle_direction": None,
            }

        # Apply steering
        if abs(steering) < 0.1:
            return {
                "action": "forward",
                "speed": 200,
                "steering": steering,
                "lane_confidence": confidence,
                "obstacle_detected": False,
                "obstacle_direction": None,
            }
        elif steering < -0.15:
            return {
                "action": "left",
                "speed": 180,
                "steering": steering,
                "lane_confidence": confidence,
                "obstacle_detected": False,
                "obstacle_direction": None,
            }
        elif steering > 0.15:
            return {
                "action": "right",
                "speed": 180,
                "steering": steering,
                "lane_confidence": confidence,
                "obstacle_detected": False,
                "obstacle_direction": None,
            }
        else:
            return {
                "action": "forward",
                "speed": 200,
                "steering": steering,
                "lane_confidence": confidence,
                "obstacle_detected": False,
                "obstacle_direction": None,
            }

    def _avoid_obstacle(self, obstacle_result):
        """Generate avoidance maneuver based on obstacle position."""
        direction = obstacle_result["obstacle_direction"]

        if direction == "center":
            # Obstacle directly ahead - stop or go around
            closest = obstacle_result["obstacles"][0] if obstacle_result["obstacles"] else None
            if closest and closest["depth_estimate"] < 0.2:
                # Very close - stop
                return {
                    "action": "stop",
                    "speed": 0,
                    "steering": 0.0,
                    "lane_confidence": 0.0,
                    "obstacle_detected": True,
                    "obstacle_direction": "center",
                }
            else:
                # Try to go around - check which side is clearer
                return {
                    "action": "left",  # Default: go left
                    "speed": 150,
                    "steering": -0.5,
                    "lane_confidence": 0.0,
                    "obstacle_detected": True,
                    "obstacle_direction": "center",
                }
        elif direction == "left":
            return {
                "action": "right",
                "speed": 180,
                "steering": 0.5,
                "lane_confidence": 0.0,
                "obstacle_detected": True,
                "obstacle_direction": "left",
            }
        elif direction == "right":
            return {
                "action": "left",
                "speed": 180,
                "steering": -0.5,
                "lane_confidence": 0.0,
                "obstacle_detected": True,
                "obstacle_direction": "right",
            }
        else:
            return {
                "action": "stop",
                "speed": 0,
                "steering": 0.0,
                "lane_confidence": 0.0,
                "obstacle_detected": True,
                "obstacle_direction": direction,
            }

    def _emergency_stop(self):
        """Emergency stop decision."""
        return {
            "action": "stop",
            "speed": 0,
            "steering": 0.0,
            "lane_confidence": 0.0,
            "obstacle_detected": False,
            "obstacle_direction": None,
            "debug_image": None,
        }
