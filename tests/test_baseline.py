"""Unit tests for HSV Baseline Detector."""

import numpy as np
import pytest

from src.baseline.hsv_baseline import HSVBaselineDetector
from src.dataset.rugd_dataset import RUGDDataset


def test_baseline_config_loading():
    """Verify loading from JSON config and attribute types."""
    detector = HSVBaselineDetector(r"C:\SIH26126\outputs\hsv_config.json")
    assert detector.hsv_lower.shape == (3,)
    assert detector.hsv_upper.shape == (3,)
    assert 0 <= detector.roi_top_percent <= 100


def test_baseline_detection_and_roi():
    """Verify detection on dummy frame respects ROI boundary."""
    detector = HSVBaselineDetector(
        hsv_lower=[10, 50, 50],
        hsv_upper=[30, 255, 255],
        roi_top_percent=50
    )

    # Synthetic image (100x100) all within HSV range
    dummy_bgr = np.full((100, 100, 3), (20, 150, 150), dtype=np.uint8)
    mask = detector.detect(dummy_bgr)

    assert mask.shape == (100, 100)
    assert mask.dtype == np.uint8
    # Top 50% must be strictly 0 due to ROI cutoff
    assert (mask[:50, :] == 0).all()
    # Bottom 50% should have detections
    assert (mask[50:, :] > 0).any()


def test_baseline_evaluation_val_subset():
    """Verify evaluation runs on a small subset of the validation split."""
    detector = HSVBaselineDetector(r"C:\SIH26126\outputs\hsv_config.json")
    val_dataset = RUGDDataset(split="val", target_size=(288, 384))

    # Evaluate on first 10 samples
    metrics = detector.evaluate_on_dataset(val_dataset, max_samples=10)

    assert metrics["samples_evaluated"] == 10
    assert "precision" in metrics
    assert "recall" in metrics
    assert "f1_score" in metrics
    assert "iou" in metrics
    assert "fps" in metrics
    assert metrics["fps"] > 0
