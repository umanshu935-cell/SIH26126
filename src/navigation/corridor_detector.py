"""Free-Space Navigation Corridor Detector.

Implements radial ray-casting and polar corridor analysis to identify
the navigable corridor ahead of the ego-vehicle in camera image coordinates.
"""

import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


class CorridorDetector:
    """Detects continuous navigable free space using polar ray casting from bottom-center."""

    def __init__(
        self,
        num_rays: int = 41,
        angle_range_deg: Tuple[float, float] = (-60.0, 60.0),
        cost_threshold: float = 0.55,
        horizon_ratio: float = 0.40,
        step_size: int = 3,
    ):
        self.num_rays = num_rays
        self.angle_range_deg = angle_range_deg
        self.cost_threshold = cost_threshold
        self.horizon_ratio = horizon_ratio
        self.step_size = step_size

    def detect_corridor(
        self,
        cost_map: np.ndarray,
        obstacle_mask: Optional[np.ndarray] = None,
    ) -> Dict:
        """Casts radial rays from the bottom-center of the image to trace the safe corridor.

        Args:
            cost_map: (H, W) float32 array of pixel traversal costs [0.0..1.0].
            obstacle_mask: Optional (H, W) binary mask of detected obstacles.

        Returns:
            Dictionary containing corridor polygon, ray endpoints, clearances, and bottleneck info.
        """
        h, w = cost_map.shape
        origin_x = w / 2.0
        origin_y = float(h - 1)
        horizon_y = h * self.horizon_ratio

        angles = np.linspace(
            math.radians(self.angle_range_deg[0]),
            math.radians(self.angle_range_deg[1]),
            self.num_rays,
        )

        ray_points = []
        distances = []

        max_diagonal = math.hypot(w, h)

        for theta in angles:
            # theta = 0 is straight up along negative Y axis
            dx = math.sin(theta)
            dy = -math.cos(theta)

            dist = 0.0
            cur_x = origin_x
            cur_y = origin_y

            while True:
                next_x = cur_x + dx * self.step_size
                next_y = cur_y + dy * self.step_size

                # Boundary check
                if next_x < 0 or next_x > (w - 1) or next_y < horizon_y or next_y > (h - 1):
                    break

                ix = min(w - 1, max(0, int(round(next_x))))
                iy = min(h - 1, max(0, int(round(next_y))))

                # Check cost and obstacle status
                if cost_map[iy, ix] >= self.cost_threshold:
                    break
                if obstacle_mask is not None and obstacle_mask[iy, ix] > 0:
                    break

                dist += self.step_size
                cur_x = next_x
                cur_y = next_y

                if dist >= max_diagonal:
                    break

            ray_points.append((float(cur_x), float(cur_y)))
            distances.append(float(dist))

        # Build corridor polygon with realistic vehicle base width at bottom
        base_w = w * 0.15
        base_left = [max(0.0, origin_x - base_w), origin_y]
        base_right = [min(float(w - 1), origin_x + base_w), origin_y]
        corridor_polygon = np.array(
            [base_left] + ray_points + [base_right],
            dtype=np.int32,
        )

        # Compute corridor area and bottleneck width
        corridor_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(corridor_mask, [corridor_polygon], 255)
        corridor_area = int(np.sum(corridor_mask > 0))

        # Check bottleneck in near field safe zone (between 60% and 92% of frame height)
        near_field = corridor_mask[int(h * 0.60) : int(h * 0.92), :]
        widths = np.sum(near_field > 0, axis=1)
        valid_widths = widths[widths > 0]
        min_width = int(np.min(valid_widths)) if len(valid_widths) > 0 else 0
        mean_width = float(np.mean(valid_widths)) if len(valid_widths) > 0 else 0.0

        return {
            "origin": [int(origin_x), int(origin_y)],
            "horizon_y": int(horizon_y),
            "corridor_polygon": corridor_polygon.tolist(),
            "corridor_mask": corridor_mask,
            "corridor_area_pixels": corridor_area,
            "ray_points": [[int(px), int(py)] for px, py in ray_points],
            "ray_distances": distances,
            "min_width_pixels": min_width,
            "mean_width_pixels": round(mean_width, 1),
            "is_corridor_viable": bool(corridor_area > (w * h * 0.04) and min_width > 20),
        }
