"""Model Trainer for RUGD Semantic Segmentation.

Trains/fine-tunes lightweight segmentation models on RUGD training sequences,
validates on validation sequences, computes mIoU, and saves best model checkpoints.
"""

import json
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from src.dataset.rugd_dataset import NUM_CLASSES, RUGDDataset
from src.models.segmentation_module import build_segmentation_model


def compute_batch_iou(preds: torch.Tensor, targets: torch.Tensor, num_classes: int = NUM_CLASSES) -> float:
    """Computes mean Intersection over Union (mIoU) across present classes in a batch."""
    ious = []
    preds_flat = preds.view(-1)
    targets_flat = targets.view(-1)

    for cls in range(num_classes):
        pred_inds = preds_flat == cls
        target_inds = targets_flat == cls
        intersection = (pred_inds & target_inds).sum().item()
        union = (pred_inds | target_inds).sum().item()
        if union > 0:
            ious.append(intersection / union)

    return float(np.mean(ious)) if ious else 0.0


class RUGDTrainer:
    """Orchestrates training, validation, early stopping, and checkpointing."""

    def __init__(
        self,
        architecture: str = "lraspp",
        target_size: tuple = (288, 384),
        batch_size: int = 4,
        learning_rate: float = 8e-4,
        device: Optional[str] = None,
        output_dir: str = r"C:\SIH26126\outputs\models",
    ):
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.architecture = architecture
        self.target_size = target_size
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.model = build_segmentation_model(
            architecture=architecture, num_classes=NUM_CLASSES, pretrained_backbone=True
        ).to(self.device)

        # CrossEntropyLoss: ignore void (0) if desired or train all classes
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = AdamW(self.model.parameters(), lr=learning_rate, weight_decay=1e-4)

    def train_epoch(self, dataloader: DataLoader) -> Dict[str, float]:
        self.model.train()
        total_loss = 0.0
        total_correct = 0
        total_pixels = 0
        total_iou = 0.0

        for images, masks, _ in dataloader:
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
            total_correct += (preds == masks).sum().item()
            total_pixels += masks.numel()
            total_iou += compute_batch_iou(preds, masks)

        n = len(dataloader)
        return {
            "loss": total_loss / n,
            "accuracy": total_correct / max(1, total_pixels),
            "miou": total_iou / n,
        }

    def validate(self, dataloader: DataLoader) -> Dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        total_correct = 0
        total_pixels = 0
        total_iou = 0.0

        with torch.no_grad():
            for images, masks, _ in dataloader:
                images = images.to(self.device)
                masks = masks.to(self.device)

                output = self.model(images)
                logits = output["out"] if isinstance(output, dict) else output
                loss = self.criterion(logits, masks)

                total_loss += loss.item()
                preds = torch.argmax(logits, dim=1)
                total_correct += (preds == masks).sum().item()
                total_pixels += masks.numel()
                total_iou += compute_batch_iou(preds, masks)

        n = len(dataloader)
        return {
            "loss": total_loss / n,
            "accuracy": total_correct / max(1, total_pixels),
            "miou": total_iou / n,
        }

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
            "val_loss": [], "val_miou": [], "val_acc": []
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

            print(
                f"Epoch {epoch:02d}/{epochs:02d} [{duration:.1f}s] "
                f"Train Loss: {train_metrics['loss']:.4f} mIoU: {train_metrics['miou']:.4f} | "
                f"Val Loss: {val_metrics['loss']:.4f} mIoU: {val_metrics['miou']:.4f} Acc: {val_metrics['accuracy']:.4f}"
            )

            # Checkpoint saving
            if val_metrics["miou"] > best_val_miou:
                best_val_miou = val_metrics["miou"]
                best_path = self.output_dir / "best_model.pt"
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": self.model.state_dict(),
                        "optimizer_state_dict": self.optimizer.state_dict(),
                        "val_miou": best_val_miou,
                        "architecture": self.architecture,
                    },
                    best_path,
                )
                print(f"  --> Saved new best checkpoint to: {best_path} (mIoU: {best_val_miou:.4f})")

        # Save training history
        with open(self.output_dir / "training_history.json", "w") as f:
            json.dump(history, f, indent=4)

        return history
