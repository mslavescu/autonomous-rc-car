import cv2
import numpy as np


class LaneDetector:
    """
    Monocular lane detection using OpenCV.

    Uses a combination of:
    - Edge detection (Canny)
    - Hough Line Transform for lane line detection
    - Region of interest masking
    - Color-based road detection (optional)
    """

    def __init__(self, debug=False):
        self.debug = debug
        # ROI polygon parameters (fraction of image)
        self.roi_top = 0.5       # Top of ROI as fraction of image height
        self.roi_bottom = 1.0    # Bottom of ROI
        self.roi_left = 0.0      # Left spread
        self.roi_right = 1.0     # Right spread

        # Hough line parameters
        self.hough_threshold = 30
        self.min_line_length = 20
        self.max_line_gap = 20

        # Lane line tracking (exponential moving average)
        self.left_slope = None
        self.right_slope = None
        self.left_intercept = None
        self.right_intercept = None
        self.alpha = 0.7  # EMA smoothing factor

    def detect(self, frame):
        """
        Detect lane lines and return steering guidance.

        Returns:
            dict with:
                - steering: float (-1.0 to 1.0, negative=left, positive=right)
                - confidence: float (0.0 to 1.0)
                - debug_image: numpy array (if debug=True)
                - left_line: (slope, intercept) or None
                - right_line: (slope, intercept) or None
        """
        height, width = frame.shape[:2]

        # Convert to HSV for color-based road detection
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Define range of road colors (gray/black asphalt)
        lower_road = np.array([0, 0, 30])
        upper_road = np.array([30, 50, 200])
        road_mask = cv2.inRange(hsv, lower_road, upper_road)

        # Edge detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)

        # Combine edge detection with road mask
        combined = cv2.bitwise_and(edges, road_mask)

        # Apply ROI mask (trapezoid focusing on road ahead)
        roi_mask = np.zeros_like(combined)
        roi_points = np.array([
            [int(width * 0.25), int(height * self.roi_top)],
            [int(width * 0.75), int(height * self.roi_top)],
            [width, height],
            [0, height],
        ], np.int32)
        cv2.fillPoly(roi_mask, [roi_points], 255)
        roi_edges = cv2.bitwise_and(combined, roi_mask)

        # Hough Line Transform
        lines = cv2.HoughLinesP(
            roi_edges,
            1, np.pi / 180,
            threshold=self.hough_threshold,
            minLineLength=self.min_line_length,
            maxLineGap=self.max_line_gap
        )

        # Classify lines as left or right lane
        left_lines = []
        right_lines = []

        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                if y2 == y1:
                    continue
                slope = (y2 - y1) / (x2 - x1 + 1e-6)
                intercept = y1 - slope * x1

                # Filter by slope (lane lines should have reasonable slopes)
                if abs(slope) < 0.1:
                    continue

                midpoint = (x1 + x2) / 2
                if midpoint < width / 2:
                    left_lines.append((slope, intercept))
                else:
                    right_lines.append((slope, intercept))

        # Average lines using EMA
        left_line = self._average_lines(left_lines, width, height)
        right_line = self._average_lines(right_lines, width, height)

        # Calculate steering angle
        steering, confidence = self._calculate_steering(
            left_line, right_line, width, height
        )

        # Build debug image
        debug_image = frame.copy()
        if self.debug:
            self._draw_debug(debug_image, left_line, right_line, roi_edges)

        return {
            "steering": steering,
            "confidence": confidence,
            "debug_image": debug_image if self.debug else None,
            "left_line": left_line,
            "right_line": right_line,
            "edges": roi_edges if self.debug else None,
        }

    def _average_lines(self, lines, width, height):
        """Average a set of lines and apply EMA smoothing."""
        if not lines:
            return None

        # Filter outliers
        slopes = [l[0] for l in lines]
        median_slope = np.median(slopes)
        filtered = [l for l in lines if abs(l[0] - median_slope) < 0.5]

        if not filtered:
            return None

        avg_slope = np.mean([l[0] for l in filtered])
        avg_intercept = np.mean([l[1] for l in filtered])

        # Validate line stays within image bounds
        y_bottom = height
        x_at_bottom = (y_bottom - avg_intercept) / (avg_slope + 1e-6)
        if x_at_bottom < -width or x_at_bottom > 2 * width:
            return None

        # Apply EMA smoothing
        if self.left_slope is not None and lines == self._last_left:
            pass  # Use existing smoothed values
        else:
            # Update smoothed values
            if self.left_slope is None:
                self.left_slope = avg_slope
                self.left_intercept = avg_intercept
            else:
                self.left_slope = self.alpha * avg_slope + (1 - self.alpha) * self.left_slope
                self.left_intercept = self.alpha * avg_intercept + (1 - self.alpha) * self.left_intercept

        return (self.left_slope, self.left_intercept)

    def _calculate_steering(self, left_line, right_line, width, height):
        """Calculate steering angle from lane lines."""
        if left_line is None and right_line is None:
            return 0.0, 0.0

        # Calculate where lane lines intersect the bottom of the image
        car_x = width / 2  # Assume camera is centered

        lane_center_x = width / 2  # Default: center
        confidence = 0.3

        if left_line and right_line:
            left_x = (height - left_line[1]) / (left_line[0] + 1e-6)
            right_x = (height - right_line[1]) / (right_line[0] + 1e-6)
            lane_center_x = (left_x + right_x) / 2
            lane_width = abs(right_x - left_x)
            confidence = 0.8 if lane_width > width * 0.1 else 0.5
        elif left_line:
            left_x = (height - left_line[1]) / (left_line[0] + 1e-6)
            lane_center_x = left_x + width * 0.15
            confidence = 0.5
        elif right_line:
            right_x = (height - right_line[1]) / (right_line[0] + 1e-6)
            lane_center_x = right_x - width * 0.15
            confidence = 0.5

        # Steering is proportional to offset from center
        offset = (lane_center_x - car_x) / (width / 2)
        steering = -np.clip(offset, -1.0, 1.0)  # Negative = turn left

        return float(steering), float(confidence)

    def _draw_debug(self, img, left_line, right_line, edges):
        """Draw debug visualization."""
        height, width = img.shape[:2]

        # Draw detected lines
        color_left = (0, 255, 0)
        color_right = (255, 0, 0)

        for line, color in [(left_line, color_left), (right_line, color_right)]:
            if line is None:
                continue
            slope, intercept = line
            y1 = int(height * self.roi_top)
            y2 = height
            x1 = int((y1 - intercept) / (slope + 1e-6))
            x2 = int((y2 - intercept) / (slope + 1e-6))
            cv2.line(img, (x1, y1), (x2, y2), color, 3)

        # Draw ROI
        roi_points = np.array([
            [int(width * 0.25), int(height * self.roi_top)],
            [int(width * 0.75), int(height * self.roi_top)],
            [width, height],
            [0, height],
        ], np.int32)
        cv2.polylines(img, [roi_points], True, (0, 0, 255), 2)
