"""RUGD Dataset Module for 25-Class Semantic Segmentation.

Handles authentic RUGD rural off-road driving images and ground-truth masks.
Preserves official sequence splits (Train: 12 sequences, Val: 2, Test: 4).
"""

import os
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_MANIFEST_PATH = Path(os.environ.get("RUGD_MANIFEST_PATH", PROJECT_ROOT / "processed" / "rugd_processed_manifest.csv"))

# 25 Official RUGD Classes and IDs
RUGD_CLASSES: List[str] = [
    "void",          # 0
    "dirt",          # 1
    "sand",          # 2
    "grass",         # 3
    "tree",          # 4
    "pole",          # 5
    "water",         # 6
    "sky",           # 7
    "vehicle",       # 8
    "container/object",  # 9
    "asphalt",       # 10
    "gravel",        # 11
    "building",      # 12
    "mulch",         # 13
    "rock-bed",      # 14
    "log",           # 15
    "bicycle",       # 16
    "person",        # 17
    "fence",         # 18
    "bush",          # 19
    "sign",          # 20
    "rock",          # 21
    "bridge",        # 22
    "concrete",      # 23
    "picnic-table"   # 24
]

NUM_CLASSES = len(RUGD_CLASSES)

# Verified ground-truth RGB palette for all 25 classes
RUGD_COLOR_MAP: Dict[int, Tuple[int, int, int]] = {
    0: (0, 0, 0),         # Void (Black)
    1: (108, 64, 20),     # Dirt (Brown)
    2: (255, 229, 204),   # Sand (Pale beige)
    3: (0, 102, 0),       # Grass (Dark green)
    4: (0, 255, 0),       # Tree (Bright green)
    5: (0, 153, 153),     # Pole (Teal)
    6: (0, 128, 255),     # Water (Sky-blue)
    7: (0, 0, 255),       # Sky (Blue)
    8: (255, 255, 0),     # Vehicle (Yellow)
    9: (255, 0, 127),     # Object (Magenta-pink)
    10: (64, 64, 64),     # Asphalt (Dark gray)
    11: (255, 128, 0),    # Gravel (Orange)
    12: (255, 0, 0),      # Building (Red)
    13: (153, 76, 0),     # Mulch (Ochre)
    14: (102, 102, 0),    # Rock-bed (Olive)
    15: (102, 0, 0),      # Log (Dark maroon)
    16: (0, 255, 128),    # Bicycle (Spring green)
    17: (204, 153, 255),  # Person (Lavender)
    18: (102, 0, 204),    # Fence (Indigo)
    19: (255, 153, 204),  # Bush (Pink)
    20: (0, 102, 102),    # Sign (Dark cyan)
    21: (153, 204, 255),  # Rock (Light blue)
    22: (102, 255, 255),  # Bridge (Cyan)
    23: (101, 101, 11),   # Concrete (Olive gray)
    24: (114, 85, 47)     # Picnic-table (Tan wood)
}

# ImageNet normalization parameters
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def mask_to_color(mask: np.ndarray) -> np.ndarray:
    """Converts a 2D integer class mask (H, W) to a 3-channel RGB image (H, W, 3)."""
    h, w = mask.shape
    color_img = np.zeros((h, w, 3), dtype=np.uint8)
    for class_id, color in RUGD_COLOR_MAP.items():
        color_img[mask == class_id] = color
    return color_img


def color_to_mask(color_img: np.ndarray) -> np.ndarray:
    """Converts a 3-channel RGB image (H, W, 3) to a 2D integer class mask (H, W)."""
    h, w = color_img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    for class_id, color in RUGD_COLOR_MAP.items():
        matches = np.all(color_img == np.array(color, dtype=np.uint8), axis=-1)
        mask[matches] = class_id
    return mask


class RUGDDataset(Dataset):
    """PyTorch Dataset for RUGD semantic segmentation.

    Args:
        manifest_path: Path to `processed/rugd_processed_manifest.csv`.
        split: One of 'train', 'val', 'test', or 'all'.
        target_size: Optional (height, width) tuple for resizing during training.
        augment: Whether to apply data augmentations (horizontal flip, brightness).
    """

    def __init__(
        self,
        manifest_path: Union[str, Path] = DEFAULT_MANIFEST_PATH,
        split: str = "train",
        target_size: Optional[Tuple[int, int]] = None,
        augment: bool = False,
    ):
        self.manifest_path = Path(manifest_path)
        self.split = split.lower()
        self.target_size = target_size
        self.augment = augment

        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found: {self.manifest_path}")

        df = pd.read_csv(self.manifest_path)
        if self.split != "all":
            df = df[df["split"] == self.split].reset_index(drop=True)

        self.samples = df

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, str]]:
        row = self.samples.iloc[idx]
        img_path = str(row["image_path"])
        mask_path = str(row["class_mask_path"])

        # Load RGB image (OpenCV loads BGR, convert to RGB)
        bgr = cv2.imread(img_path)
        if bgr is None:
            raise FileNotFoundError(f"Failed to load image: {img_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        # Load single-channel uint8 class mask [0..24]
        mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
        if mask is None:
            raise FileNotFoundError(f"Failed to load mask: {mask_path}")

        # Optional resizing
        if self.target_size is not None:
            th, tw = self.target_size
            rgb = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(mask, (tw, th), interpolation=cv2.INTER_NEAREST)

        # Augmentations for training
        if self.augment:
            if np.random.rand() > 0.5:
                rgb = np.ascontiguousarray(np.fliplr(rgb))
                mask = np.ascontiguousarray(np.fliplr(mask))
            # Minor random brightness adjustment
            if np.random.rand() > 0.5:
                factor = np.random.uniform(0.85, 1.15)
                rgb = np.clip(rgb.astype(np.float32) * factor, 0, 255).astype(np.uint8)

        # Normalize image to [0, 1] and standardize with ImageNet mean/std
        normalized_img = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        # HWC -> CHW
        image_tensor = torch.from_numpy(normalized_img).permute(2, 0, 1).float()
        mask_tensor = torch.from_numpy(mask).long()

        metadata = {
            "image_path": img_path,
            "mask_path": mask_path,
            "sequence": str(row["sequence"]),
            "split": str(row["split"]),
        }

        return image_tensor, mask_tensor, metadata
