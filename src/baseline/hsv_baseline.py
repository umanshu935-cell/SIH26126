"""Colour-Threshold Baseline Terrain Detection Module.

Implements traditional HSV-based path and terrain detection as required by SIH26126.
Evaluates binary path detection against ground-truth semantic segmentation labels.
"""

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from src.config import HSV_CONFIG_PATH


class HSVBaselineDetector:
    """Detects traversable terrain using HSV color thresholding and ROI gating."""

    def __init__(
        self,
        config_path: Union[str, Path] = HSV_CONFIG_PATH,
        hsv_lower: Optional[List[int]] = None,
        hsv_upper: Optional[List[int]] = None,
        roi_top_percent: Optional[int] = None,
    ):
        self.config_path = Path(config_path)

        if hsv_lower is not None and hsv_upper is not None and roi_top_percent is not None:
            self.hsv_lower = np.array(hsv_lower, dtype=np.uint8)
            self.hsv_upper = np.array(hsv_upper, dtype=np.uint8)
            self.roi_top_percent = int(roi_top_percent)
        else:
            self.load_config(self.config_path)

    def load_config(self, config_path: Union[str, Path]) -> None:
        """Loads HSV threshold bounds and ROI percentage from JSON."""
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"HSV config file not found: {path}")

        with open(path, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        self.hsv_lower = np.array(cfg.get("hsv_lower", [105, 10, 75]), dtype=np.uint8)
        self.hsv_upper = np.array(cfg.get("hsv_upper", [160, 100, 255]), dtype=np.uint8)
        self.roi_top_percent = int(cfg.get("roi_top_percent", 50))

    def save_config(self, output_path: Union[str, Path]) -> None:
        """Saves current HSV parameters to JSON."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "hsv_lower": self.hsv_lower.tolist(),
            "hsv_upper": self.hsv_upper.tolist(),
            "roi_top_percent": self.roi_top_percent,
        }
        with open(out, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)

    def detect(self, bgr_image: np.ndarray) -> np.ndarray:
        """Processes a BGR image and returns a binary mask (H, W) where 255 = detected."""
        if bgr_image is None or bgr_image.size == 0:
            raise ValueError("Input image is invalid or empty.")

        height, width = bgr_image.shape[:2]
        hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)

        # In-range thresholding
        mask = cv2.inRange(hsv, self.hsv_lower, self.hsv_upper)

        # Zero out upper ROI (e.g. sky, trees above horizon)
        roi_start = int(height * self.roi_top_percent / 100)
        mask[:roi_start, :] = 0

        # Morphological opening and closing to reduce noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        return mask

    def create_overlay(
        self,
        bgr_image: np.ndarray,
        mask: np.ndarray,
        alpha: float = 0.35,
        color: Tuple[int, int, int] = (0, 255, 0),
    ) -> np.ndarray:
        """Generates an intuitive visual overlay of detected regions onto the original image."""
        highlighted = bgr_image.copy()
        highlighted[mask > 0] = color
        overlay = cv2.addWeighted(bgr_image, 1.0 - alpha, highlighted, alpha, 0)

        # Draw ROI boundary line
        h, w = bgr_image.shape[:2]
        roi_y = int(h * self.roi_top_percent / 100)
        cv2.line(overlay, (0, roi_y), (w, roi_y), (255, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(
            overlay,
            f"ROI Top: {self.roi_top_percent}%",
            (10, max(20, roi_y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 0),
            1,
            cv2.LINE_AA,
        )
        return overlay

    def evaluate_on_dataset(
        self,
        dataset: Any,
        positive_classes: List[int] = [1, 10, 23],  # Dirt, Asphalt, Concrete
        max_samples: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Evaluates baseline detection against ground-truth segmentation masks.

        Args:
            dataset: RUGDDataset instance.
            positive_classes: List of class IDs considered traversable ground truth.
            max_samples: Optional limit for faster evaluation.

        Returns:
            Dictionary containing precision, recall, f1, iou, fps, and confusion counts.
        """
        total_tp = 0
        total_fp = 0
        total_fn = 0
        total_tn = 0
        total_time_ms = 0.0

        n_samples = len(dataset) if max_samples is None else min(len(dataset), max_samples)

        for i in range(n_samples):
            # Dataset returns normalized image tensor and class mask tensor
            _, mask_tensor, meta = dataset[i]
            img_bgr = cv2.imread(meta["image_path"])
            gt_mask = mask_tensor.numpy().astype(np.uint8)

            # Ground-truth binary mask (positive_classes)
            gt_binary = np.isin(gt_mask, positive_classes)

            # Apply ROI top cutoff to ground truth as well for fair comparison
            h, w = gt_binary.shape
            roi_y = int(h * self.roi_top_percent / 100)
            gt_binary[:roi_y, :] = False

            t0 = time.perf_counter()
            pred_mask = self.detect(img_bgr)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            total_time_ms += dt_ms

            # Pred binary
            if pred_mask.shape != gt_binary.shape:
                pred_mask = cv2.resize(pred_mask, (w, h), interpolation=cv2.INTER_NEAREST)

            pred_binary = pred_mask > 0

            tp = np.logical_and(pred_binary, gt_binary).sum()
            fp = np.logical_and(pred_binary, ~gt_binary).sum()
            fn = np.logical_and(~pred_binary, gt_binary).sum()
            tn = np.logical_and(~pred_binary, ~gt_binary).sum()

            total_tp += int(tp)
            total_fp += int(fp)
            total_fn += int(fn)
            total_tn += int(tn)

        precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
        recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        iou = (
            total_tp / (total_tp + total_fp + total_fn)
            if (total_tp + total_fp + total_fn) > 0
            else 0.0
        )
        mean_latency_ms = total_time_ms / max(1, n_samples)
        fps = 1000.0 / mean_latency_ms if mean_latency_ms > 0 else 0.0

        return {
            "samples_evaluated": n_samples,
            "positive_classes": positive_classes,
            "precision": float(round(precision, 4)),
            "recall": float(round(recall, 4)),
            "f1_score": float(round(f1, 4)),
            "iou": float(round(iou, 4)),
            "mean_latency_ms": float(round(mean_latency_ms, 2)),
            "fps": float(round(fps, 1)),
            "confusion": {
                "tp": total_tp,
                "fp": total_fp,
                "fn": total_fn,
                "tn": total_tn,
            },
        }
