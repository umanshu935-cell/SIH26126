"""Comprehensive Evaluator for Semantic Segmentation on RUGD Test Split.

Computes Per-Class IoU, Precision, Recall, F1-Score, overall mIoU,
Confusion Matrix, and Inference Latency on the isolated RUGD test split.
"""

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.config import (
    MODEL_CHECKPOINT_PATH,
    MODEL_METRICS_PATH,
    MODEL_VAL_METRICS_PATH,
    TRAVERSABILITY_PROB_THRESHOLD,
)
from src.dataset.rugd_dataset import NUM_CLASSES, RUGD_CLASSES, RUGDDataset
from src.models.segmentation_module import SegmentationInference


class RUGDEvaluator:
    """Evaluates a trained model against authentic ground truth RUGD sequences."""

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        architecture: str = "lraspp",
        device: Optional[str] = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_path = Path(model_path) if model_path else MODEL_CHECKPOINT_PATH
        self.architecture = architecture
        self.inferencer = SegmentationInference(
            model_path=self.model_path,
            architecture=architecture,
            device=self.device,
            require_trained_weights=True,
        )

    def evaluate_split(
        self,
        split: str = "test",
        output_path: Optional[Union[str, Path]] = None,
        target_size: tuple = (288, 384),
        max_samples: Optional[int] = None,
        batch_size: int = 1,
    ) -> Dict:
        eval_ds = RUGDDataset(split=split, target_size=target_size, augment=False)
        if max_samples:
            eval_ds.samples = eval_ds.samples.iloc[:max_samples].reset_index(drop=True)

        loader = DataLoader(eval_ds, batch_size=batch_size, shuffle=False)
        num_classes = NUM_CLASSES

        # 25x25 Multi-Class Confusion Matrix
        conf_matrix = np.zeros((num_classes, num_classes), dtype=np.int64)

        # Binary Traversability Counters (Classes 1: Dirt, 10: Asphalt, 23: Concrete)
        bin_tp = 0
        bin_fp = 0
        bin_fn = 0
        bin_tn = 0

        latencies_ms = []

        print(f"Evaluating model on {len(eval_ds)} '{split}' split samples...")
        t_start = time.perf_counter()

        for idx, (images, masks, _) in enumerate(loader):
            images = images.to(self.device)
            targets = masks.numpy().flatten()

            t0 = time.perf_counter()
            with torch.no_grad():
                output = self.inferencer.model(images)
                logits = output["out"] if isinstance(output, dict) else output
                probs = torch.softmax(logits, dim=1)
                preds = torch.argmax(logits, dim=1).cpu().numpy().flatten()
                trav_prob = (probs[:, 1] + probs[:, 10] + probs[:, 23]).cpu().numpy().flatten()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(dt_ms)

            # Accumulate 25-class confusion matrix
            valid_mask = (targets >= 0) & (targets < num_classes) & (preds >= 0) & (preds < num_classes)
            np.add.at(
                conf_matrix,
                (targets[valid_mask], preds[valid_mask]),
                1,
            )

            # Binary traversability accumulation (threshold tuned on validation split only)
            gt_trav = (targets == 1) | (targets == 10) | (targets == 23)
            pred_trav = trav_prob >= TRAVERSABILITY_PROB_THRESHOLD
            bin_tp += int((pred_trav & gt_trav).sum())
            bin_fp += int((pred_trav & (~gt_trav)).sum())
            bin_fn += int(((~pred_trav) & gt_trav).sum())
            bin_tn += int(((~pred_trav) & (~gt_trav)).sum())

        total_time = time.perf_counter() - t_start

        # Compute per-class metrics
        per_class_results = []
        ious = []
        precisions = []
        recalls = []
        f1s = []

        for c in range(num_classes):
            tp = int(conf_matrix[c, c])
            fp = int(conf_matrix[:, c].sum() - tp)
            fn = int(conf_matrix[c, :].sum() - tp)

            cls_prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
            cls_rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
            cls_f1 = (
                float(2 * cls_prec * cls_rec / (cls_prec + cls_rec))
                if (cls_prec + cls_rec) > 0
                else 0.0
            )
            cls_iou = float(tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else 0.0

            gt_count = int(conf_matrix[c, :].sum())
            if gt_count > 0:
                ious.append(cls_iou)
                precisions.append(cls_prec)
                recalls.append(cls_rec)
                f1s.append(cls_f1)

            per_class_results.append({
                "class_id": c,
                "class_name": RUGD_CLASSES[c],
                "ground_truth_pixels": gt_count,
                "predicted_pixels": int(conf_matrix[:, c].sum()),
                "iou": round(cls_iou, 4),
                "precision": round(cls_prec, 4),
                "recall": round(cls_rec, 4),
                "f1_score": round(cls_f1, 4),
            })

        overall_accuracy = float(np.diag(conf_matrix).sum() / max(1, conf_matrix.sum()))
        mean_iou = float(np.mean(ious)) if ious else 0.0
        mean_precision = float(np.mean(precisions)) if precisions else 0.0
        mean_recall = float(np.mean(recalls)) if recalls else 0.0
        mean_f1 = float(np.mean(f1s)) if f1s else 0.0
        mean_latency = float(np.mean(latencies_ms)) if latencies_ms else 0.0
        fps = float(1000.0 / mean_latency) if mean_latency > 0 else 0.0

        # Binary Traversability Summary
        bin_denom = bin_tp + bin_fp + bin_fn
        bin_iou = float(bin_tp / bin_denom) if bin_denom > 0 else 0.0
        bin_prec = float(bin_tp / (bin_tp + bin_fp)) if (bin_tp + bin_fp) > 0 else 0.0
        bin_rec = float(bin_tp / (bin_tp + bin_fn)) if (bin_tp + bin_fn) > 0 else 0.0
        bin_f1 = (
            float(2 * bin_prec * bin_rec / (bin_prec + bin_rec))
            if (bin_prec + bin_rec) > 0
            else 0.0
        )

        report = {
            "evaluation_split": split,
            "samples_evaluated": len(eval_ds),
            "target_resolution": list(target_size),
            "multiclass_25_class": {
                "mean_iou": round(mean_iou, 4),
                "overall_pixel_accuracy": round(overall_accuracy, 4),
                "macro_precision": round(mean_precision, 4),
                "macro_recall": round(mean_recall, 4),
                "macro_f1": round(mean_f1, 4),
                "mean_inference_latency_ms": round(mean_latency, 2),
                "fps": round(fps, 1),
            },
            "binary_traversability": {
                "task": "Binary Traversable Ground (Dirt, Asphalt, Concrete)",
                "threshold": TRAVERSABILITY_PROB_THRESHOLD,
                "iou": round(bin_iou, 4),
                "precision": round(bin_prec, 4),
                "recall": round(bin_rec, 4),
                "f1_score": round(bin_f1, 4),
                "tp": bin_tp,
                "fp": bin_fp,
                "fn": bin_fn,
                "tn": bin_tn,
            },
            "mean_iou": round(mean_iou, 4),
            "overall_pixel_accuracy": round(overall_accuracy, 4),
            "macro_precision": round(mean_precision, 4),
            "macro_recall": round(mean_recall, 4),
            "macro_f1": round(mean_f1, 4),
            "mean_inference_latency_ms": round(mean_latency, 2),
            "fps": round(fps, 1),
            "total_evaluation_time_sec": round(total_time, 2),
            "per_class_metrics": per_class_results,
            "confusion_matrix": conf_matrix.tolist(),
        }

        # Save report
        out_file = Path(output_path) if output_path else (
            MODEL_VAL_METRICS_PATH if split == "val" else MODEL_METRICS_PATH
        )
        out_file.parent.mkdir(parents=True, exist_ok=True)
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=4)

        print(f"\n--- Segmentation Evaluation on '{split}' Split ({len(eval_ds)} images) ---")
        print(f"Overall Accuracy:  {report['overall_pixel_accuracy']:.4f}")
        print(f"Mean IoU (mIoU):   {report['mean_iou']:.4f}")
        print(f"Macro Precision:   {report['macro_precision']:.4f}")
        print(f"Macro Recall:      {report['macro_recall']:.4f}")
        print(f"Macro F1-Score:    {report['macro_f1']:.4f}")
        print(f"Binary Path IoU:   {report['binary_traversability']['iou']:.4f}")
        print(f"Mean Latency:      {report['mean_inference_latency_ms']:.2f} ms ({report['fps']} FPS)")
        print(f"Report saved to:   {out_file}")

        return report

    def evaluate_test_split(
        self,
        target_size: tuple = (288, 384),
        max_samples: Optional[int] = None,
        batch_size: int = 1,
    ) -> Dict:
        return self.evaluate_split(
            split="test",
            output_path=MODEL_METRICS_PATH,
            target_size=target_size,
            max_samples=max_samples,
            batch_size=batch_size,
        )

    def evaluate_val_binary_traversability(
        self,
        target_size: tuple = (288, 384),
        batch_size: int = 1,
    ) -> Dict:
        """Evaluates on the full 733-image validation split for apples-to-apples HSV comparison."""
        return self.evaluate_split(
            split="val",
            output_path=MODEL_VAL_METRICS_PATH,
            target_size=target_size,
            max_samples=None,
            batch_size=batch_size,
        )
