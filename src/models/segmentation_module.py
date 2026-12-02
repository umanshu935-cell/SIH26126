"""Semantic Segmentation Model Module for RUGD 25-Class Off-Road Driving.

Provides lightweight, CPU-efficient segmentation architectures (LRASPP / DeepLabV3+
with MobileNetV3-Large backbone) with 25-class output, confidence estimation,
and visualization utilities.
"""

from pathlib import Path
import threading
from typing import Optional, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models.segmentation as seg
from torchvision.models.segmentation import (
    DeepLabV3_MobileNet_V3_Large_Weights,
    LRASPP_MobileNet_V3_Large_Weights,
)

from src.config import MODEL_CHECKPOINT_PATH, MODEL_EXPECTED_SHA256
from src.dataset.rugd_dataset import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    NUM_CLASSES,
    mask_to_color,
)
from src.models.model_loader import download_weights_if_missing, verify_checkpoint_integrity


def build_segmentation_model(
    architecture: str = "lraspp",
    num_classes: int = NUM_CLASSES,
    pretrained_backbone: bool = True,
) -> nn.Module:
    """Builds a semantic segmentation model with 25-class output.

    Args:
        architecture: 'lraspp' (Lite R-ASPP MobileNetV3) or 'deeplabv3' (DeepLabV3 MobileNetV3).
        num_classes: Number of semantic classes (25 for RUGD).
        pretrained_backbone: Whether to initialize with ImageNet pretrained backbone weights.

    Returns:
        Configured PyTorch nn.Module.
    """
    arch = architecture.lower()
    if arch == "lraspp":
        weights = LRASPP_MobileNet_V3_Large_Weights.DEFAULT if pretrained_backbone else None
        model = seg.lraspp_mobilenet_v3_large(weights=weights)
        # Replace classifier head for 25 RUGD classes
        # LRASPP classifier has low_classifier and high_classifier convs
        in_c_low = model.classifier.low_classifier.in_channels
        in_c_high = model.classifier.high_classifier.in_channels
        model.classifier.low_classifier = nn.Conv2d(in_c_low, num_classes, kernel_size=1)
        model.classifier.high_classifier = nn.Conv2d(in_c_high, num_classes, kernel_size=1)
    elif arch == "deeplabv3":
        weights = (
            DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT if pretrained_backbone else None
        )
        model = seg.deeplabv3_mobilenet_v3_large(weights=weights)
        # Replace classifier conv
        in_c = model.classifier[4].in_channels
        model.classifier[4] = nn.Conv2d(in_c, num_classes, kernel_size=1)
    else:
        raise ValueError(
            f"Unsupported architecture: {architecture}. Supported: 'lraspp', 'deeplabv3'."
        )

    return model


class SegmentationInference:
    """Handles inference, confidence extraction, and visualization for single images and frames.

    Strictly requires trained model weights for production inference. Fails explicitly
    if weights are missing or corrupt, preventing accidental random-head inference.
    """

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        architecture: str = "lraspp",
        device: Optional[str] = None,
        require_trained_weights: bool = True,
    ):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.architecture = architecture
        self.require_trained_weights = require_trained_weights
        self._predict_lock = threading.Lock()
        self.model = build_segmentation_model(
            architecture=architecture, num_classes=NUM_CLASSES, pretrained_backbone=True
        )

        resolved_path = Path(model_path) if model_path is not None else MODEL_CHECKPOINT_PATH
        self.checkpoint_metadata: Optional[dict] = None

        if require_trained_weights:
            if not resolved_path.exists():
                # Attempt secure remote retrieval if configured
                resolved_path = download_weights_if_missing(resolved_path)

            # Cryptographically verify checkpoint integrity
            self.checkpoint_metadata = verify_checkpoint_integrity(resolved_path)
            state = torch.load(resolved_path, map_location=self.device)
            if "model_state_dict" in state:
                self.model.load_state_dict(state["model_state_dict"])
            else:
                self.model.load_state_dict(state)
            print(
                f"[SegmentationInference] Loaded verified trained weights from: {resolved_path} "
                f"(SHA256: {self.checkpoint_metadata['sha256'][:12]}..., Epoch: {self.checkpoint_metadata.get('epoch')})"
            )
        else:
            if resolved_path and resolved_path.exists():
                state = torch.load(resolved_path, map_location=self.device)
                if "model_state_dict" in state:
                    self.model.load_state_dict(state["model_state_dict"])
                else:
                    self.model.load_state_dict(state)
                print(f"[SegmentationInference] Loaded weights from: {resolved_path}")
            else:
                print(
                    "[SegmentationInference] WARNING: Running with untrained, randomly-initialized "
                    "classifier heads! (Allowed only because require_trained_weights=False)"
                )

        self.model.to(self.device)
        self.model.eval()

    def predict(
        self,
        bgr_image: np.ndarray,
        target_size: Optional[Tuple[int, int]] = (288, 384),
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Runs segmentation inference on a BGR image.

        Args:
            bgr_image: Input BGR image (H, W, 3).
            target_size: Processing resolution (height, width). If None, uses original shape.

        Returns:
            Tuple of:
                pred_class_mask: (H, W) uint8 class IDs in [0..24].
                confidence_map: (H, W) float32 probabilities in [0.0..1.0].
        """
        orig_h, orig_w = bgr_image.shape[:2]
        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)

        if target_size is not None:
            th, tw = target_size
            proc_img = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_LINEAR)
        else:
            proc_img = rgb

        # Normalize with ImageNet stats
        norm = (proc_img.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        tensor = (
            torch.from_numpy(norm).permute(2, 0, 1).unsqueeze(0).float().to(self.device)
        )

        with self._predict_lock:
            with torch.no_grad():
                output = self.model(tensor)
                logits = output["out"] if isinstance(output, dict) else output
                probs = torch.softmax(logits, dim=1)
                conf_tensor, preds_tensor = torch.max(probs, dim=1)

                pred_mask = preds_tensor.squeeze(0).cpu().numpy().astype(np.uint8)
                conf_map = conf_tensor.squeeze(0).cpu().numpy().astype(np.float32)

        # Upscale back to original resolution if downscaled
        if pred_mask.shape != (orig_h, orig_w):
            pred_mask = cv2.resize(
                pred_mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST
            )
            conf_map = cv2.resize(
                conf_map, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR
            )

        return pred_mask, conf_map

    def predict_visuals(
        self,
        bgr_image: np.ndarray,
        target_size: Optional[Tuple[int, int]] = (288, 384),
        alpha: float = 0.45,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Convenience method returning predictions, color mask, blended overlay, and mean confidence."""
        pred_mask, conf_map = self.predict(bgr_image, target_size=target_size)
        color_mask_rgb = mask_to_color(pred_mask)
        color_mask_bgr = cv2.cvtColor(color_mask_rgb, cv2.COLOR_RGB2BGR)
        overlay = cv2.addWeighted(bgr_image, 1.0 - alpha, color_mask_bgr, alpha, 0)
        mean_conf = float(np.mean(conf_map))

        return pred_mask, color_mask_bgr, overlay, mean_conf
