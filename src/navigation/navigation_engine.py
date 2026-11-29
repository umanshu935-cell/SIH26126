"""Autonomous Navigation Engine & Decision State Machine.

Generates image-space visual waypoints, estimates vehicle steering angle,
and determines navigation safety states with temporal smoothing across frames.
"""

import math
from enum import Enum
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.navigation.corridor_detector import CorridorDetector
from src.navigation.traversability import TraversabilityPolicy


class NavigationState(str, Enum):
    PATH_CLEAR = "PATH_CLEAR"
    PATH_PARTIALLY_BLOCKED = "PATH_PARTIALLY_BLOCKED"
    PATH_BLOCKED = "PATH_BLOCKED"
    NO_SUITABLE_PATH = "NO_SUITABLE_PATH"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    INSUFFICIENT_INFORMATION = "INSUFFICIENT_INFORMATION"


class NavigationEngine:
    """Computes waypoints, steering commands, and safety state transitions."""

    def __init__(
        self,
        num_waypoints: int = 6,
        lookahead_ratio: float = 0.55,
        smoothing_alpha: float = 0.40,
        min_safe_width_px: int = 45,
        confidence_threshold: float = 0.38,
    ):
        self.num_waypoints = num_waypoints
        self.lookahead_ratio = lookahead_ratio
        self.smoothing_alpha = smoothing_alpha
        self.min_safe_width_px = min_safe_width_px
        self.confidence_threshold = confidence_threshold

        self.corridor_detector = CorridorDetector()
        self.traversability_policy = TraversabilityPolicy()

        # State memory for temporal smoothing across video frames
        self.prev_heading_deg: Optional[float] = None
        self.prev_waypoints: Optional[List[Tuple[int, int]]] = None
        self.frame_index: int = 0

    def reset_temporal_state(self) -> None:
        """Resets temporal smoothing history (e.g., when switching video sequences)."""
        self.prev_heading_deg = None
        self.prev_waypoints = None
        self.frame_index = 0

    def compute_waypoints(
        self,
        corridor_mask: np.ndarray,
        origin: Tuple[int, int],
        horizon_y: int,
    ) -> List[Tuple[int, int]]:
        """Extracts smooth centerline waypoints from bottom origin to furthest corridor depth."""
        h, w = corridor_mask.shape
        ox, oy = origin

        # Slices from bottom (oy) up to horizon_y
        slice_y_levels = np.linspace(oy - 10, horizon_y + 20, self.num_waypoints).astype(int)
        waypoints = []

        for y in slice_y_levels:
            if y < 0 or y >= h:
                continue
            row = corridor_mask[y, :]
            active_x = np.where(row > 0)[0]
            if len(active_x) > 0:
                cx = int(np.mean(active_x))
                waypoints.append((cx, int(y)))
            else:
                # If corridor terminates early, break
                break

        # Always include vehicle origin as base waypoint
        full_path = [(ox, oy)] + waypoints
        return full_path

    def estimate_steering_heading(
        self,
        waypoints: List[Tuple[int, int]],
        origin: Tuple[int, int],
    ) -> float:
        """Calculates steering angle in degrees (-45.0 left to +45.0 right, 0.0 straight ahead)."""
        if len(waypoints) < 2:
            return 0.0

        # Select lookahead target (approx 60% along the path)
        target_idx = min(len(waypoints) - 1, max(1, int(len(waypoints) * 0.6)))
        tx, ty = waypoints[target_idx]
        ox, oy = origin

        dx = tx - ox
        dy = oy - ty  # Positive upwards

        if dy <= 0:
            return 0.0

        raw_heading_rad = math.atan2(dx, dy)
        raw_heading_deg = math.degrees(raw_heading_rad)
        bounded_deg = max(-45.0, min(45.0, raw_heading_deg))

        # Apply exponential moving average smoothing
        if self.prev_heading_deg is not None:
            smoothed_deg = (
                self.smoothing_alpha * bounded_deg
                + (1.0 - self.smoothing_alpha) * self.prev_heading_deg
            )
        else:
            smoothed_deg = bounded_deg

        self.prev_heading_deg = smoothed_deg
        return round(smoothed_deg, 2)

    def determine_navigation_state(
        self,
        corridor_info: Dict,
        detected_obstacles: List[Dict],
        mean_confidence: float,
        void_fraction: float,
        image_shape: Tuple[int, int],
    ) -> Tuple[NavigationState, str]:
        """Evaluates environmental evidence and assigns an unambiguous navigation state."""
        h, w = image_shape

        # 1. Check visual information validity
        if void_fraction > 0.30:
            return (
                NavigationState.INSUFFICIENT_INFORMATION,
                f"Severe camera occlusion or unobserved void terrain ({void_fraction * 100:.1f}%).",
            )

        # 2. Check confidence
        if mean_confidence < self.confidence_threshold:
            return (
                NavigationState.LOW_CONFIDENCE,
                f"Model uncertainty is high (confidence: {mean_confidence * 100:.1f}%).",
            )

        # 3. Check for immediate near-field obstacles directly ahead
        near_field_y = int(h * 0.75)
        center_x_min = int(w * 0.30)
        center_x_max = int(w * 0.70)

        for obs in detected_obstacles:
            cx, cy = obs["centroid"]
            if cy > near_field_y and center_x_min <= cx <= center_x_max and obs["area_pixels"] > 400:
                return (
                    NavigationState.PATH_BLOCKED,
                    f"Immediate forward obstacle detected: {obs['class_name']} at [{cx}, {cy}].",
                )

        # 4. Check corridor viability
        if not corridor_info["is_corridor_viable"] or corridor_info["corridor_area_pixels"] < (w * h * 0.03):
            return (
                NavigationState.NO_SUITABLE_PATH,
                "No continuous traversable corridor detected ahead of vehicle.",
            )

        # 5. Check bottleneck / clearance
        if corridor_info["min_width_pixels"] < self.min_safe_width_px:
            return (
                NavigationState.PATH_PARTIALLY_BLOCKED,
                f"Navigable corridor narrows to bottleneck ({corridor_info['min_width_pixels']}px width).",
            )

        return (
            NavigationState.PATH_CLEAR,
            f"Clear navigation corridor ahead (width: {corridor_info['mean_width_pixels']}px).",
        )

    def process_frame(
        self,
        class_mask: np.ndarray,
        confidence_map: Optional[np.ndarray] = None,
    ) -> Dict:
        """Processes one semantic segmentation frame and outputs navigation directives and telemetry."""
        h, w = class_mask.shape
        mean_conf = float(np.mean(confidence_map)) if confidence_map is not None else 0.80

        # Calculate void fraction in lower half
        lower_half = class_mask[h // 2 :, :]
        void_fraction = float(np.mean(lower_half == 0))

        # 1. Traversability & Obstacles
        cost_map, traversability_rgb, obstacle_binary, detected_obstacles = (
            self.traversability_policy.generate_maps(
                class_mask, confidence_map=confidence_map
            )
        )

        # 2. Corridor Detection
        corridor_info = self.corridor_detector.detect_corridor(
            cost_map, obstacle_mask=obstacle_binary
        )

        # 3. Waypoint Generation
        raw_waypoints = self.compute_waypoints(
            corridor_info["corridor_mask"],
            tuple(corridor_info["origin"]),
            corridor_info["horizon_y"],
        )

        # Smooth waypoints temporally
        if self.prev_waypoints is not None and len(self.prev_waypoints) == len(raw_waypoints):
            smoothed_waypoints = []
            for (rx, ry), (px, py) in zip(raw_waypoints, self.prev_waypoints):
                sx = int(self.smoothing_alpha * rx + (1.0 - self.smoothing_alpha) * px)
                sy = int(self.smoothing_alpha * ry + (1.0 - self.smoothing_alpha) * py)
                smoothed_waypoints.append((sx, sy))
            waypoints = smoothed_waypoints
        else:
            waypoints = raw_waypoints

        self.prev_waypoints = waypoints

        # 4. Steering Heading
        heading_deg = self.estimate_steering_heading(
            waypoints, tuple(corridor_info["origin"])
        )

        # 5. Navigation State
        nav_state, status_reason = self.determine_navigation_state(
            corridor_info,
            detected_obstacles,
            mean_conf,
            void_fraction,
            (h, w),
        )

        self.frame_index += 1

        return {
            "frame_index": self.frame_index,
            "navigation_state": nav_state.value,
            "status_reason": status_reason,
            "heading_degrees": heading_deg,
            "turn_direction": (
                "STRAIGHT"
                if abs(heading_deg) < 3.0
                else ("RIGHT" if heading_deg > 0 else "LEFT")
            ),
            "waypoints": waypoints,
            "detected_obstacles": detected_obstacles,
            "corridor_area_pixels": corridor_info["corridor_area_pixels"],
            "corridor_polygon": corridor_info["corridor_polygon"],
            "min_width_pixels": corridor_info["min_width_pixels"],
            "mean_confidence": round(mean_conf, 4),
            "cost_map": cost_map,
            "traversability_rgb": traversability_rgb,
            "obstacle_binary": obstacle_binary,
            "corridor_mask": corridor_info["corridor_mask"],
        }
