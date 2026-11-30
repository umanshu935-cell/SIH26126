"""Evaluates HSV Baseline on the validation split and outputs a metrics report."""

import json
from pathlib import Path

from src.baseline.hsv_baseline import HSVBaselineDetector
from src.config import BASELINE_METRICS_PATH, HSV_CONFIG_PATH
from src.dataset.rugd_dataset import RUGDDataset


def main():
    print("Evaluating HSV Baseline on RUGD Validation Split (733 images)...")
    detector = HSVBaselineDetector(HSV_CONFIG_PATH)

    val_dataset = RUGDDataset(split="val", target_size=(288, 384))
    print(f"Loaded {len(val_dataset)} validation samples.")

    # Positive ground truth classes: Dirt (1), Asphalt (10), Concrete (23)
    results = detector.evaluate_on_dataset(val_dataset, positive_classes=[1, 10, 23])

    print("\n--- HSV Baseline Evaluation Results ---")
    print(f"Samples Evaluated: {results['samples_evaluated']}")
    print(f"Precision:         {results['precision']:.4f}")
    print(f"Recall:            {results['recall']:.4f}")
    print(f"F1-Score:          {results['f1_score']:.4f}")
    print(f"IoU:               {results['iou']:.4f}")
    print(f"Mean Latency:      {results['mean_latency_ms']:.2f} ms")
    print(f"FPS:               {results['fps']:.1f}")

    out_path = BASELINE_METRICS_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)
    print(f"\nSaved metrics to: {out_path}")


if __name__ == "__main__":
    main()
