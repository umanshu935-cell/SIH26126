"""Model Trainer for RUGD Semantic Segmentation.

Trains/fine-tunes lightweight segmentation models on RUGD training sequences,
validates on validation sequences, computes mIoU, and saves best model checkpoints.
"""

import json
import time
from pathlib import Path
from typing import Dict, Optional, Union

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from src.config import MODEL_CHECKPOINT_PATH, MODELS_DIR, TRAINING_HISTORY_PATH
from src.dataset.rugd_dataset import NUM_CLASSES, RUGDDataset
from src.models.segmentation_module import build_segmentation_model


def compute_enet_class_weights(
    dataset: RUGDDataset,
    num_classes: int = NUM_CLASSES,
    c_param: float = 1.02,
    sample_stride: int = 1,
) -> torch.Tensor:
    """Computes bounded log-inverse class weights w_c = 1 / ln(c + p_c) from train masks only."""
    counts = np.zeros(num_classes, dtype=np.int64)
    for idx in range(0, len(dataset), sample_stride):
        mask_path = str(dataset.samples.iloc[idx]["class_mask_path"])
        mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
        if mask is None:
            continue
        u, c = np.unique(mask, return_counts=True)
        for uv, cv_ in zip(u, c):
            if 0 <= uv < num_classes:
                counts[uv] += cv_
    total = max(1, int(counts.sum()))
    probs = counts.astype(np.float64) / float(total)
    weights = 1.0 / np.log(c_param + probs)
    # Normalize mean weight to 1.0 to keep loss scale stable
    weights = weights / np.mean(weights)
    return torch.tensor(weights, dtype=torch.float32)


def update_confusion_matrix(
    conf_matrix: np.ndarray, preds: torch.Tensor, targets: torch.Tensor, num_classes: int = NUM_CLASSES
) -> None:
    """Accumulates dataset-level confusion matrix: rows = ground truth, cols = predicted."""
    p_flat = preds.view(-1).detach().cpu().numpy()
    t_flat = targets.view(-1).detach().cpu().numpy()
    valid = (t_flat >= 0) & (t_flat < num_classes) & (p_flat >= 0) & (p_flat < num_classes)
    np.add.at(conf_matrix, (t_flat[valid], p_flat[valid]), 1)


def metrics_from_confusion_matrix(conf_matrix: np.ndarray) -> Dict[str, float]:
    """Computes exact dataset-level mIoU, overall pixel accuracy, precision, recall, and F1."""
    num_classes = conf_matrix.shape[0]
    total_pixels = int(conf_matrix.sum())
    correct_pixels = int(np.diag(conf_matrix).sum())
    accuracy = float(correct_pixels / max(1, total_pixels))

    ious = []
    precisions = []
    recalls = []
    f1s = []

    for c in range(num_classes):
        tp = int(conf_matrix[c, c])
        fp = int(conf_matrix[:, c].sum() - tp)
        fn = int(conf_matrix[c, :].sum() - tp)
        gt_count = int(conf_matrix[c, :].sum())

        if gt_count > 0:
            iou = float(tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else 0.0
            prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
            rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
            f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

            ious.append(iou)
            precisions.append(prec)
            recalls.append(rec)
            f1s.append(f1)

    # Binary traversability metrics for classes {1: dirt, 10: asphalt, 23: concrete}
    trav_classes = [1, 10, 23]
    bin_tp = int(conf_matrix[np.ix_(trav_classes, trav_classes)].sum())
    bin_pred = int(conf_matrix[:, trav_classes].sum())
    bin_gt = int(conf_matrix[trav_classes, :].sum())
    bin_fp = bin_pred - bin_tp
    bin_fn = bin_gt - bin_tp
    bin_iou = float(bin_tp / (bin_tp + bin_fp + bin_fn)) if (bin_tp + bin_fp + bin_fn) > 0 else 0.0
    bin_prec = float(bin_tp / (bin_tp + bin_fp)) if (bin_tp + bin_fp) > 0 else 0.0
    bin_rec = float(bin_tp / (bin_tp + bin_fn)) if (bin_tp + bin_fn) > 0 else 0.0
    bin_f1 = float(2 * bin_prec * bin_rec / (bin_prec + bin_rec)) if (bin_prec + bin_rec) > 0 else 0.0

    return {
        "accuracy": accuracy,
        "miou": float(np.mean(ious)) if ious else 0.0,
        "macro_precision": float(np.mean(precisions)) if precisions else 0.0,
        "macro_recall": float(np.mean(recalls)) if recalls else 0.0,
        "macro_f1": float(np.mean(f1s)) if f1s else 0.0,
        "binary_iou": bin_iou,
        "binary_precision": bin_prec,
        "binary_recall": bin_rec,
        "binary_f1": bin_f1,
    }


class RUGDTrainer:
    """Orchestrates training, validation, early stopping, and checkpointing."""

    def __init__(
        self,
        architecture: str = "lraspp",
        target_size: tuple = (288, 384),
        batch_size: int = 8,
        learning_rate: float = 8e-4,
        device: Optional[str] = None,
        output_dir: Optional[Union[str, Path]] = None,
        use_class_weights: bool = True,
    ):
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        if self.device.type == "cpu":
            torch.set_num_threads(6)
        self.architecture = architecture
        self.target_size = target_size
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.use_class_weights = use_class_weights
        self.output_dir = Path(output_dir) if output_dir else MODELS_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.model = build_segmentation_model(
            architecture=architecture, num_classes=NUM_CLASSES, pretrained_backbone=True
        ).to(self.device)

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = AdamW(self.model.parameters(), lr=learning_rate, weight_decay=1e-4)

    def train_epoch(self, dataloader: DataLoader) -> Dict[str, float]:
        self.model.train()
        total_loss = 0.0
        conf_matrix = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)

        for batch_idx, (images, masks, _) in enumerate(dataloader, start=1):
            images = images.to(self.device)
            masks = masks.to(self.device)

            self.optimizer.zero_grad()
            output = self.model(images)
            logits = output["out"] if isinstance(output, dict) else output

            loss = self.criterion(logits, masks)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            preds = torch.argmax(logits, dim=1)
            update_confusion_matrix(conf_matrix, preds, masks, NUM_CLASSES)

            if batch_idx % 150 == 0 or batch_idx == len(dataloader):
                print(
                    f"  [Train] Batch {batch_idx}/{len(dataloader)} - Loss: {total_loss / batch_idx:.4f}",
                    flush=True,
                )

        n = len(dataloader)
        metrics = metrics_from_confusion_matrix(conf_matrix)
        metrics["loss"] = total_loss / max(1, n)
        return metrics

    def validate(self, dataloader: DataLoader) -> Dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        conf_matrix = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)

        with torch.no_grad():
            for images, masks, _ in dataloader:
                images = images.to(self.device)
                masks = masks.to(self.device)

                output = self.model(images)
                logits = output["out"] if isinstance(output, dict) else output
                loss = self.criterion(logits, masks)

                total_loss += loss.item()
                preds = torch.argmax(logits, dim=1)
                update_confusion_matrix(conf_matrix, preds, masks, NUM_CLASSES)

        n = len(dataloader)
        metrics = metrics_from_confusion_matrix(conf_matrix)
        metrics["loss"] = total_loss / max(1, n)
        return metrics

    def train(
        self,
        epochs: int = 5,
        max_train_samples: Optional[int] = None,
        max_val_samples: Optional[int] = None,
    ) -> Dict[str, list]:
        train_ds = RUGDDataset(split="train", target_size=self.target_size, augment=True)
        val_ds = RUGDDataset(split="val", target_size=self.target_size, augment=False)

        if max_train_samples:
            train_ds.samples = train_ds.samples.iloc[:max_train_samples].reset_index(drop=True)
        if max_val_samples:
            val_ds.samples = val_ds.samples.iloc[:max_val_samples].reset_index(drop=True)

        if self.use_class_weights:
            class_weights = compute_enet_class_weights(train_ds, sample_stride=2).to(self.device)
            self.criterion = nn.CrossEntropyLoss(weight=class_weights)
            print("Using ENet log-inverse class weights computed from train split.")
        else:
            self.criterion = nn.CrossEntropyLoss()

        train_loader = DataLoader(
            train_ds, batch_size=self.batch_size, shuffle=True, drop_last=True
        )
        val_loader = DataLoader(
            val_ds, batch_size=self.batch_size, shuffle=False
        )

        scheduler = CosineAnnealingLR(self.optimizer, T_max=epochs)
        best_val_miou = -1.0
        history = {
            "train_loss": [], "train_miou": [],
            "val_loss": [], "val_miou": [], "val_acc": [],
            "val_binary_iou": [], "val_binary_precision": [],
            "val_binary_recall": [], "val_binary_f1": [],
        }

        print(f"Starting training for {epochs} epochs on {self.device}...")
        print(f"Train samples: {len(train_ds)}, Val samples: {len(val_ds)}")

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            train_metrics = self.train_epoch(train_loader)
            val_metrics = self.validate(val_loader)
            scheduler.step()
            duration = time.time() - t0

            history["train_loss"].append(train_metrics["loss"])
            history["train_miou"].append(train_metrics["miou"])
            history["val_loss"].append(val_metrics["loss"])
            history["val_miou"].append(val_metrics["miou"])
            history["val_acc"].append(val_metrics["accuracy"])
            history["val_binary_iou"].append(val_metrics["binary_iou"])
            history["val_binary_precision"].append(val_metrics["binary_precision"])
            history["val_binary_recall"].append(val_metrics["binary_recall"])
            history["val_binary_f1"].append(val_metrics["binary_f1"])

            print(
                f"Epoch {epoch:02d}/{epochs:02d} [{duration:.1f}s] "
                f"Train Loss: {train_metrics['loss']:.4f} mIoU: {train_metrics['miou']:.4f} | "
                f"Val Loss: {val_metrics['loss']:.4f} mIoU: {val_metrics['miou']:.4f} Acc: {val_metrics['accuracy']:.4f} | "
                f"Val BinIoU: {val_metrics['binary_iou']:.4f} P: {val_metrics['binary_precision']:.4f} R: {val_metrics['binary_recall']:.4f}",
                flush=True,
            )

            # Checkpoint saving (best on validation mIoU)
            if val_metrics["miou"] > best_val_miou:
                best_val_miou = val_metrics["miou"]
                best_path = self.output_dir / "best_model.pt"
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": self.model.state_dict(),
                        "optimizer_state_dict": self.optimizer.state_dict(),
                        "val_miou": best_val_miou,
                        "val_binary_iou": val_metrics["binary_iou"],
                        "val_binary_recall": val_metrics["binary_recall"],
                        "architecture": self.architecture,
                    },
                    best_path,
                )
                print(f"  --> Saved new best checkpoint to: {best_path} (mIoU: {best_val_miou:.4f})", flush=True)

            # Save training history incrementally after every epoch
            with open(self.output_dir / "training_history.json", "w") as f:
                json.dump(history, f, indent=4)

        return history
