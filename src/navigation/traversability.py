"""Traversability Mapping & Obstacle Classification Module.

Implements a configurable multi-tier traversability policy that converts 25-class
semantic segmentation masks into continuous cost maps, traversability categories,
and obstacle contours without coupling physical safety claims to raw predictions.
"""

from enum import IntEnum
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.dataset.rugd_dataset import NUM_CLASSES, RUGD_CLASSES


class TraversabilityTier(IntEnum):
    TRAVERSABLE = 0      # Fully traversable (Cost: 0.0)
    CONDITIONAL = 1      # Conditional / caution (Cost: 0.4)
    OBSTACLE = 2         # Non-traversable obstacle (Cost: 1.0)
    IGNORED = 3          # Invalid / Sky / Void (Cost: NaN or ignored)


# Color mapping for traversability visualization (RGB)
TRAVERSABILITY_COLORS: Dict[TraversabilityTier, Tuple[int, int, int]] = {
    TraversabilityTier.TRAVERSABLE: (46, 204, 113),  # Emerald Green
    TraversabilityTier.CONDITIONAL: (241, 196, 15),  # Sunflower Yellow
    TraversabilityTier.OBSTACLE: (231, 76, 60),      # Coral Red
    TraversabilityTier.IGNORED: (52, 73, 94),        # Dark Slate Gray
}


class TraversabilityPolicy:
    """Configurable traversability policy engine for RUGD classes."""

    def __init__(self, custom_mapping: Optional[Dict[int, TraversabilityTier]] = None):
        self.class_tiers: Dict[int, TraversabilityTier] = {}
        self.tier_costs: Dict[TraversabilityTier, float] = {
            TraversabilityTier.TRAVERSABLE: 0.0,
            TraversabilityTier.CONDITIONAL: 0.4,
            TraversabilityTier.OBSTACLE: 1.0,
            TraversabilityTier.IGNORED: 1.0,
        }
        self._init_default_policy()
        if custom_mapping:
            self.class_tiers.update(custom_mapping)

    def _init_default_policy(self) -> None:
        """Sets up default 4-tier traversability classification for all 25 RUGD classes."""
        # 1. Traversable (Dirt, Asphalt, Concrete)
        for c in [1, 10, 23]:
            self.class_tiers[c] = TraversabilityTier.TRAVERSABLE

        # 2. Conditional (Sand, Grass, Gravel, Mulch, Rock-bed, Bridge)
        for c in [2, 3, 11, 13, 14, 22]:
            self.class_tiers[c] = TraversabilityTier.CONDITIONAL

        # 3. Obstacles (Tree, Pole, Water, Vehicle, Object, Building, Log, Bicycle, Person, Fence, Bush, Sign, Rock, Picnic-table)
        for c in [4, 5, 6, 8, 9, 12, 15, 16, 17, 18, 19, 20, 21, 24]:
            self.class_tiers[c] = TraversabilityTier.OBSTACLE

        # 4. Ignored / Non-terrain (Void, Sky)
        for c in [0, 7]:
            self.class_tiers[c] = TraversabilityTier.IGNORED

    def get_tier(self, class_id: int) -> TraversabilityTier:
        return self.class_tiers.get(class_id, TraversabilityTier.OBSTACLE)

    def generate_maps(
        self,
        class_mask: np.ndarray,
        confidence_map: Optional[np.ndarray] = None,
        confidence_threshold: float = 0.35,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Dict]]:
        """Transforms a 25-class segmentation mask into cost and obstacle maps.

        Args:
            class_mask: (H, W) uint8 array of class IDs [0..24].
            confidence_map: Optional (H, W) float32 array of prediction probabilities.
            confidence_threshold: Confidence below which pixels are penalized as uncertain.

        Returns:
            Tuple of:
                cost_map: (H, W) float32 array with normalized costs [0.0..1.0].
                traversability_rgb: (H, W, 3) RGB color-coded map.
                obstacle_binary: (H, W) uint8 binary mask (255 = obstacle).
                detected_obstacles: List of detected obstacle bounding boxes and centroids.
        """
        h, w = class_mask.shape
        cost_map = np.ones((h, w), dtype=np.float32)
        traversability_rgb = np.zeros((h, w, 3), dtype=np.uint8)
        obstacle_binary = np.zeros((h, w), dtype=np.uint8)

        for c in range(NUM_CLASSES):
            pixel_indices = class_mask == c
            if not np.any(pixel_indices):
                continue

            tier = self.get_tier(c)
            cost_map[pixel_indices] = self.tier_costs[tier]
            traversability_rgb[pixel_indices] = TRAVERSABILITY_COLORS[tier]

            if tier == TraversabilityTier.OBSTACLE:
                obstacle_binary[pixel_indices] = 255

        # Incorporate confidence: low-confidence traversable pixels are boosted into conditional cost
        if confidence_map is not None:
            uncertain_mask = (confidence_map < confidence_threshold) & (cost_map < 0.8)
            cost_map[uncertain_mask] = np.maximum(cost_map[uncertain_mask], 0.5)

        # Detect obstacle contours and calculate metadata
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        cleaned_obstacles = cv2.morphologyEx(obstacle_binary, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(
            cleaned_obstacles, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        detected_obstacles = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 80:  # Filter out tiny noise specks
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            M = cv2.moments(cnt)
            cx = int(M["m10"] / M["m00"]) if M["m00"] != 0 else x + bw // 2
            cy = int(M["m01"] / M["m00"]) if M["m00"] != 0 else y + bh // 2

            # Find majority class in this obstacle contour
            contour_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(contour_mask, [cnt], -1, 255, -1)
            classes_in_cnt = class_mask[contour_mask > 0]
            majority_class = (
                int(np.bincount(classes_in_cnt).argmax()) if len(classes_in_cnt) > 0 else 9
            )

            detected_obstacles.append({
                "bbox": [int(x), int(y), int(bw), int(bh)],
                "centroid": [int(cx), int(cy)],
                "area_pixels": int(area),
                "class_id": majority_class,
                "class_name": RUGD_CLASSES[majority_class],
            })

        return cost_map, traversability_rgb, obstacle_binary, detected_obstacles
