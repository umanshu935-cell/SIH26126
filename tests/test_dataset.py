"""Tests for RUGD Dataset and Color Mapping."""

import numpy as np
import pytest
import torch

from src.dataset.rugd_dataset import (
    NUM_CLASSES,
    RUGD_CLASSES,
    RUGD_COLOR_MAP,
    RUGDDataset,
    color_to_mask,
    mask_to_color,
)


def test_class_definitions():
    """Verify exactly 25 classes are defined and all IDs have RGB mappings."""
    assert len(RUGD_CLASSES) == 25
    assert NUM_CLASSES == 25
    assert len(RUGD_COLOR_MAP) == 25
    for i in range(25):
        assert i in RUGD_COLOR_MAP
        assert len(RUGD_COLOR_MAP[i]) == 3


def test_mask_color_roundtrip():
    """Verify roundtrip conversion between mask and RGB colors."""
    dummy_mask = np.array([
        [0, 1, 2, 3, 4],
        [5, 6, 7, 8, 9],
        [10, 11, 12, 13, 14],
        [15, 16, 17, 18, 19],
        [20, 21, 22, 23, 24]
    ], dtype=np.uint8)

    color_img = mask_to_color(dummy_mask)
    assert color_img.shape == (5, 5, 3)
    assert color_img.dtype == np.uint8

    reconstructed_mask = color_to_mask(color_img)
    assert np.array_equal(dummy_mask, reconstructed_mask)


def test_dataset_splits_and_sample():
    """Verify sequence-based dataset loading and tensor dimensions."""
    val_dataset = RUGDDataset(split="val", target_size=(288, 384))
    assert len(val_dataset) == 733

    img_tensor, mask_tensor, meta = val_dataset[0]
    assert img_tensor.shape == (3, 288, 384)
    assert mask_tensor.shape == (288, 384)
    assert img_tensor.dtype == torch.float32
    assert mask_tensor.dtype == torch.int64
    assert meta["split"] == "val"
    assert meta["sequence"] in ["park-8", "trail-5"]

    # Verify mask class values are within [0, 24]
    unique_vals = torch.unique(mask_tensor).numpy()
    assert (unique_vals >= 0).all()
    assert (unique_vals < 25).all()
