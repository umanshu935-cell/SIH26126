"""Unit tests for Segmentation Model and Inference."""

import numpy as np
import pytest
import torch

from src.models.segmentation_module import (
    SegmentationInference,
    build_segmentation_model,
)


def test_build_lraspp_model():
    """Verify LRASPP model instantiation and output channel count."""
    model = build_segmentation_model(architecture="lraspp", num_classes=25, pretrained_backbone=False)
    assert model is not None
    x = torch.randn(1, 3, 128, 128)
    with torch.no_grad():
        out = model(x)
        logits = out["out"] if isinstance(out, dict) else out
    assert logits.shape == (1, 25, 128, 128)


def test_segmentation_inference_outputs():
    """Verify SegmentationInference prediction shapes, dtypes, and ranges."""
    inferencer = SegmentationInference(architecture="lraspp")

    dummy_bgr = np.full((200, 300, 3), 120, dtype=np.uint8)
    pred_mask, conf_map = inferencer.predict(dummy_bgr, target_size=(144, 192))

    # Mask should be restored to original image resolution (200, 300)
    assert pred_mask.shape == (200, 300)
    assert pred_mask.dtype == np.uint8
    assert (pred_mask >= 0).all() and (pred_mask < 25).all()

    assert conf_map.shape == (200, 300)
    assert conf_map.dtype == np.float32
    assert (conf_map >= 0.0).all() and (conf_map <= 1.0).all()


def test_segmentation_visuals():
    """Verify visual overlays and mean confidence calculation."""
    inferencer = SegmentationInference(architecture="lraspp")
    dummy_bgr = np.zeros((100, 100, 3), dtype=np.uint8)
    pred_mask, color_bgr, overlay, mean_conf = inferencer.predict_visuals(
        dummy_bgr, target_size=(72, 96)
    )

    assert pred_mask.shape == (100, 100)
    assert color_bgr.shape == (100, 100, 3)
    assert overlay.shape == (100, 100, 3)
    assert 0.0 <= mean_conf <= 1.0


def test_checkpoint_integrity_verification():
    """Verify cryptographic SHA256 checksum verification on trained checkpoint."""
    from src.config import MODEL_CHECKPOINT_PATH, MODEL_EXPECTED_SHA256
    from src.models.model_loader import verify_checkpoint_integrity

    if MODEL_CHECKPOINT_PATH.exists():
        metadata = verify_checkpoint_integrity(MODEL_CHECKPOINT_PATH, MODEL_EXPECTED_SHA256)
        assert metadata["integrity_verified"] is True
        assert metadata["sha256"] == MODEL_EXPECTED_SHA256
        assert metadata["size_bytes"] > 0
        assert metadata["epoch"] == 3


def test_missing_checkpoint_fails_explicitly():
    """Verify SegmentationInference fails explicitly when weights are missing and does not substitute random heads."""
    with pytest.raises(FileNotFoundError):
        SegmentationInference(
            model_path="nonexistent_fake_checkpoint.pt",
            require_trained_weights=True,
        )
