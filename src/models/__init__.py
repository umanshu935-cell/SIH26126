"""Models package for semantic segmentation architectures."""

from src.models.segmentation_module import (
    SegmentationInference,
    build_segmentation_model,
)

__all__ = ["build_segmentation_model", "SegmentationInference"]
