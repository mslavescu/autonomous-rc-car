import cv2
import numpy as np


class ObstacleDetector:
    """
    Monocular obstacle detection using depth estimation heuristics.

    Uses:
    - Optical flow for motion detection
    - Disparity estimation from image features
    - Size-based depth estimation (objects that grow quickly are close)
    - Ground plane assumption for road obstacles
    """

    def __init__(self, debug=False):
        self.debug = debug
        self.prev_frame = None
        self.prev_gray = None

        # Obstacle tracking
        self.obstacle_history = []
        self.max_history = 5

        # Parameters
        self.flow_threshold = 15
        self.min_obstacle_area = 500
        self.ground_plane_y = 0.5  # Fraction of image where ground plane starts

    def detect(self, frame):
        """
        Detect obstacles in the frame.

        Returns:
            dict with:
                - obstacles: list of dicts with x, y, width, height, depth_estimate
                - has_obstacle: bool
                - obstacle_direction: 'left' | 'center' | 'right' | None
                - debug_image: numpy array (if debug=True)
        """
        height, width = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        obstacles = []

        # Method 1: Optical flow based motion detection
        flow_obstacles = self._detect_motion_obstacles(gray, height, width)
        obstacles.extend(flow_obstacles)

        # Method 2: Ground plane analysis
        ground_obstacles = self._detect_ground_obstacles(frame, gray, height, width)
        obstacles.extend(ground_obstacles)

        # Method 3: Feature-based depth estimation
        depth_obstacles = self._detect_depth_obstacles(gray, height, width)
        obstacles.extend(depth_obstacles)

        # Filter and merge obstacles
        obstacles = self._merge_obstacles(obstacles, width, height)

        # Determine if we need to avoid
        has_obstacle = len(obstacles) > 0
        obstacle_direction = self._get_obstacle_direction(obstacles, width)

        # Build debug image
        debug_image = frame.copy()
        if self.debug:
            self._draw_debug(debug_image, obstacles, height, width)

        # Store for next frame
        self.prev_frame = frame.copy()
        self.prev_gray = gray.copy()

        return {
            "obstacles": obstacles,
            "has_obstacle": has_obstacle,
            "obstacle_direction": obstacle_direction,
            "debug_image": debug_image if self.debug else None,
        }

    def _detect_motion_obstacles(self, gray, height, width):
        """Detect obstacles using optical flow (moving objects)."""
        obstacles = []

        if self.prev_gray is None:
            return obstacles

        # Calculate optical flow using Farneback method
        flow = cv2.calcOpticalFlowFarneback(
            self.prev_gray, gray,
            None, 0.5, 3, 15, 3, 5, 1.2, 0
        )

        # Calculate flow magnitude
        magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])

        # Threshold to find regions with significant motion
        mask = cv2.inRange(magnitude, self.flow_threshold, 100)

        # Find contours of moving regions
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.min_obstacle_area:
                continue

            x, y, w, h = cv2.boundingRect(contour)

            # Estimate depth based on size (larger = closer)
            depth_estimate = self._estimate_depth(y, h, height)

            obstacles.append({
                "x": x + w // 2,
                "y": y + h // 2,
                "width": w,
                "height": h,
                "depth_estimate": depth_estimate,
                "type": "motion",
            })

        return obstacles

    def _detect_ground_obstacles(self, frame, gray, height, width):
        """Detect obstacles on the ground plane using color/texture analysis."""
        obstacles = []

        # Focus on the lower half of the image (ground plane)
        ground_y = int(height * self.ground_plane_y)
        ground_region = gray[ground_y:, :]

        # Adaptive threshold to find dark objects on road
        thresh = cv2.adaptiveThreshold(
            ground_region, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 11, 2
        )

        # Morphological operations to clean up noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.min_obstacle_area:
                continue

            x, y, w, h = cv2.boundingRect(contour)
            y += ground_y  # Adjust y coordinate

            # Skip if too close to edges (likely not on road)
            if x < width * 0.1 or x > width * 0.9:
                continue

            depth_estimate = self._estimate_depth(y, h, height)

            obstacles.append({
                "x": x + w // 2,
                "y": y + h // 2,
                "width": w,
                "height": h,
                "depth_estimate": depth_estimate,
                "type": "ground",
            })

        return obstacles

    def _detect_depth_obstacles(self, gray, height, width):
        """Detect obstacles using feature-based depth estimation."""
        obstacles = []

        if self.prev_gray is None:
            return obstacles

        # Detect features
        orb = cv2.ORB_create(nfeatures=100)
        keypoints1, descriptors1 = orb.detect(self.prev_gray, None)
        keypoints2, descriptors2 = orb.detect(gray, None)

        if descriptors1 is None or descriptors2 is None:
            return obstacles

        # Match features
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = bf.match(descriptors1, descriptors2)

        # Calculate displacement for each match
        close_points = []
        for match in matches:
            pt1 = keypoints1[match.queryIdx].pt
            pt2 = keypoints2[match.trainIdx].pt

            # Points that appear to be getting closer (growing)
            dx = abs(pt2[0] - pt1[0])
            dy = abs(pt2[1] - pt1[1])

            if dy > 5 and pt2[1] > height * 0.4:  # In lower part of image
                close_points.append((int(pt2[0]), int(pt2[1])))

        # Cluster close points
        if len(close_points) > 5:
            points = np.array(close_points, np.int32)
            rect = cv2.minAreaRect(points)
            box = cv2.boxPoints(rect)
            box = np.int0(box)

            w = int(rect[1][0])
            h = int(rect[1][1])
            center = rect[0]

            if w * h > self.min_obstacle_area:
                depth_estimate = self._estimate_depth(center[1], h, height)
                obstacles.append({
                    "x": int(center[0]),
                    "y": int(center[1]),
                    "width": w,
                    "height": h,
                    "depth_estimate": depth_estimate,
                    "type": "depth",
                })

        return obstacles

    def _estimate_depth(self, y, height_obj, image_height):
        """
        Estimate relative depth based on object position in image.

        Objects lower in the image are closer (ground plane assumption).
        Returns relative depth: 0.0 (very close) to 1.0 (far away).
        """
        # Normalize y position (0 = top, 1 = bottom)
        y_norm = y / image_height

        # Objects at bottom of image are closer
        # Objects near horizon are farther
        depth = 1.0 - (y_norm - 0.3) / 0.7  # Horizon at ~30% from top
        depth = max(0.0, min(1.0, depth))

        # Adjust for object size (larger = closer)
        size_factor = min(1.0, height_obj / (image_height * 0.3))
        depth = depth * (1 - size_factor * 0.5)

        return depth

    def _merge_obstacles(self, obstacles, width, height):
        """Merge overlapping obstacle detections."""
        if not obstacles:
            return []

        # Sort by depth (closest first)
        obstacles.sort(key=lambda o: o["depth_estimate"])

        merged = []
        for obs in obstacles:
            is_new = True
            for existing in merged:
                # Check if obstacles overlap
                dx = abs(obs["x"] - existing["x"])
                dy = abs(obs["y"] - existing["y"])
                if dx < 50 and dy < 50:
                    # Merge: keep the closer one
                    if obs["depth_estimate"] < existing["depth_estimate"]:
                        existing.update(obs)
                    is_new = False
                    break

            if is_new:
                merged.append(obs)

        # Keep only the closest N obstacles
        return merged[:3]

    def _get_obstacle_direction(self, obstacles, width):
        """Determine the direction of the closest obstacle."""
        if not obstacles:
            return None

        closest = obstacles[0]  # Already sorted by depth
        x = closest["x"]

        if x < width * 0.33:
            return "left"
        elif x > width * 0.67:
            return "right"
        else:
            return "center"

    def _draw_debug(self, img, obstacles, height, width):
        """Draw debug visualization for obstacles."""
        ground_y = int(height * self.ground_plane_y)
        cv2.line(img, (0, ground_y), (width, ground_y), (0, 255, 255), 1)

        for i, obs in enumerate(obstacles):
            x, y = obs["x"], obs["y"]
            w, h = obs["width"], obs["height"]

            # Draw bounding box
            color = (0, 0, 255) if obs["depth_estimate"] < 0.3 else (255, 255, 0)
            cv2.rectangle(
                img,
                (x - w // 2, y - h // 2),
                (x + w // 2, y + h // 2),
                color, 2
            )

            # Draw depth label
            label = f"d={obs['depth_estimate']:.2f}"
            cv2.putText(
                img, label, (x - 20, y - h // 2 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1
            )
