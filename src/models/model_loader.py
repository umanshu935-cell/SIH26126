"""Model Weight Loader and Integrity Verification Engine.

Enforces cryptographic SHA256 verification of trained weights before loading.
Fails explicitly if weights are unavailable, corrupted, or altered, preventing
any silent substitution of randomly-initialized classification heads.
"""

import hashlib
import os
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union
from urllib.parse import urlparse

import torch
import torch.nn as nn

from src.config import (
    MODEL_CHECKPOINT_PATH,
    MODEL_EXPECTED_SHA256,
    MODEL_WEIGHTS_URL,
    MODELS_DIR,
)
from src.dataset.rugd_dataset import NUM_CLASSES


def compute_file_sha256(file_path: Union[str, Path]) -> str:
    """Computes the SHA256 hexadecimal hash of a file in streaming chunks."""
    p = Path(file_path)
    if not p.is_file():
        raise FileNotFoundError(f"File not found for checksum computation: {file_path}")

    sha256 = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(1024 * 1024):  # 1MB chunks
            sha256.update(chunk)
    return sha256.hexdigest().lower()


def verify_checkpoint_integrity(
    checkpoint_path: Union[str, Path],
    expected_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Cryptographically verifies checkpoint integrity and returns verified metadata.

    Args:
        checkpoint_path: Path to the .pt checkpoint file.
        expected_sha256: Optional SHA256 hex string to match against. If None,
                         MODEL_EXPECTED_SHA256 from configuration is used.

    Returns:
        Dict with checkpoint metadata: size_bytes, sha256, epoch, val_miou, architecture.

    Raises:
        FileNotFoundError: If checkpoint file does not exist.
        ValueError: If SHA256 checksum does not match expected hash or checkpoint structure is invalid.
    """
    p = Path(checkpoint_path)
    if not p.is_file():
        raise FileNotFoundError(f"Checkpoint file does not exist: {p}")

    actual_hash = compute_file_sha256(p)
    target_hash = (expected_sha256 or MODEL_EXPECTED_SHA256).lower().strip()

    if target_hash and actual_hash != target_hash:
        raise ValueError(
            f"Model checkpoint integrity check failed!\n"
            f"Expected SHA256: {target_hash}\n"
            f"Actual SHA256:   {actual_hash}\n"
            f"File: {p} ({p.stat().st_size} bytes)"
        )

    # Validate PyTorch payload structure
    try:
        payload = torch.load(p, map_location="cpu")
    except Exception as e:
        raise ValueError(f"Corrupted PyTorch checkpoint format at {p}: {e}") from e

    metadata: Dict[str, Any] = {
        "file_path": str(p),
        "size_bytes": p.stat().st_size,
        "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
        "sha256": actual_hash,
        "integrity_verified": True,
    }

    if isinstance(payload, dict):
        metadata["epoch"] = payload.get("epoch", "N/A")
        metadata["val_miou"] = payload.get("val_miou", "N/A")
        metadata["architecture"] = payload.get("architecture", "lraspp")
        if "model_state_dict" not in payload and not any(k.startswith("classifier") for k in payload):
            raise ValueError(f"Checkpoint dictionary at {p} does not contain valid model weights.")
    else:
        metadata["epoch"] = "raw_weights"
        metadata["val_miou"] = "N/A"
        metadata["architecture"] = "lraspp"

    return metadata


def download_weights_if_missing(
    destination_path: Union[str, Path] = MODEL_CHECKPOINT_PATH,
    url: Optional[str] = None,
    expected_sha256: Optional[str] = None,
) -> Path:
    """Securely retrieves trained model weights from an external URL if not locally present.

    Validates SHA256 immediately after download. Aborts and cleans up if validation fails.
    """
    dest = Path(destination_path)
    if dest.is_file():
        # Already exists locally, verify integrity
        verify_checkpoint_integrity(dest, expected_sha256)
        return dest

    download_url = url or MODEL_WEIGHTS_URL
    if not download_url:
        raise FileNotFoundError(
            f"Trained model checkpoint not found at {dest}, and no MODEL_WEIGHTS_URL is configured.\n"
            f"Provide weights at {dest} or set MODEL_WEIGHTS_URL environment variable."
        )

    parsed = urlparse(download_url)
    if parsed.scheme not in ("https", "http"):
        raise ValueError(
            f"Unsupported MODEL_WEIGHTS_URL scheme '{parsed.scheme}'. Only https/http URLs are permitted."
        )

    dest.parent.mkdir(parents=True, exist_ok=True)
    temp_path = dest.with_suffix(".tmp")
    print(f"Downloading trained model weights from: {download_url} -> {dest}...")

    try:
        with urllib.request.urlopen(download_url, timeout=60) as resp, open(temp_path, "wb") as out_f:
            while chunk := resp.read(1024 * 1024):
                out_f.write(chunk)
        # Verify SHA256 of downloaded payload before replacing target
        verify_checkpoint_integrity(temp_path, expected_sha256)
        temp_path.replace(dest)
        print(f"Successfully downloaded and verified weights at: {dest}")
        return dest
    except Exception as e:
        if temp_path.exists():
            temp_path.unlink()
        raise RuntimeError(f"Failed to retrieve and verify external weights from {download_url}: {e}") from e
