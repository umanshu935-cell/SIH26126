"""Centralized, portable configuration for SIH26126 Autonomous Navigation System.

Eliminates all hardcoded machine-specific file paths and supports runtime
environment variable overrides for local development, Docker, and Linux cloud hosting.
"""

import os
from pathlib import Path
from typing import List

# ----------------- PATH CONFIGURATION ----------------- #

# Project root dynamically resolved from file location
PROJECT_ROOT: Path = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parent.parent))

# Datasets and Processed Labels
DATASET_DIR: Path = Path(os.environ.get("RUGD_DATASET_ROOT", PROJECT_ROOT / "datasets"))
PROCESSED_DIR: Path = Path(os.environ.get("RUGD_PROCESSED_ROOT", PROJECT_ROOT / "processed"))
PROCESSED_LABELS_DIR: Path = PROCESSED_DIR / "labels"
PROCESSED_MANIFEST_PATH: Path = PROCESSED_DIR / "rugd_processed_manifest.csv"
SPLIT_MANIFEST_PATH: Path = Path(os.environ.get("RUGD_MANIFEST_PATH", PROJECT_ROOT / "manifests" / "rugd_split_manifest.csv"))
DATASET_CONFIG_PATH: Path = PROJECT_ROOT / "configs" / "rugd_dataset_config.json"
SAMPLES_DIR: Path = Path(os.environ.get("SAMPLES_DIR", PROJECT_ROOT / "samples"))
SAMPLES_MANIFEST_PATH: Path = SAMPLES_DIR / "samples_manifest.json"

# Outputs & Storage
OUTPUTS_DIR: Path = Path(os.environ.get("OUTPUTS_DIR", PROJECT_ROOT / "outputs"))
MODELS_DIR: Path = Path(os.environ.get("MODELS_DIR", OUTPUTS_DIR / "models"))
JOBS_DIR: Path = Path(os.environ.get("JOBS_DIR", OUTPUTS_DIR / "jobs"))
UPLOADS_DIR: Path = Path(os.environ.get("UPLOADS_DIR", OUTPUTS_DIR / "uploads"))
JOBS_DB_PATH: Path = Path(os.environ.get("JOBS_DB_PATH", OUTPUTS_DIR / "jobs.db"))

# Model Weights & Verification
MODEL_CHECKPOINT_PATH: Path = Path(
    os.environ.get("MODEL_CHECKPOINT_PATH", MODELS_DIR / "best_model.pt")
)
# Expected SHA256 checksum of the trained best_model.pt checkpoint
MODEL_EXPECTED_SHA256: str = os.environ.get(
    "MODEL_EXPECTED_SHA256",
    "854945a03665bed154a11edbf737c8a8d46c0bdbe658a871465bb3b0cd9bde8b",
)
MODEL_WEIGHTS_URL: str = os.environ.get("MODEL_WEIGHTS_URL", "")
TRAVERSABILITY_PROB_THRESHOLD: float = float(os.environ.get("TRAVERSABILITY_PROB_THRESHOLD", "0.60"))

# Metrics & Configuration Reports
HSV_CONFIG_PATH: Path = Path(os.environ.get("HSV_CONFIG_PATH", OUTPUTS_DIR / "hsv_config.json"))
BASELINE_METRICS_PATH: Path = Path(
    os.environ.get("BASELINE_METRICS_PATH", OUTPUTS_DIR / "baseline_val_metrics.json")
)
MODEL_METRICS_PATH: Path = Path(
    os.environ.get("MODEL_METRICS_PATH", OUTPUTS_DIR / "model_test_metrics.json")
)
MODEL_VAL_METRICS_PATH: Path = Path(
    os.environ.get("MODEL_VAL_METRICS_PATH", OUTPUTS_DIR / "model_val_binary_metrics.json")
)
TRAINING_HISTORY_PATH: Path = MODELS_DIR / "training_history.json"
BENCHMARK_COMPARISON_PATH: Path = OUTPUTS_DIR / "benchmark_comparison.json"

# ----------------- SECURITY & LIMITS ----------------- #

MAX_IMAGE_SIZE_MB: int = int(os.environ.get("MAX_IMAGE_SIZE_MB", "15"))
MAX_VIDEO_SIZE_MB: int = int(os.environ.get("MAX_VIDEO_SIZE_MB", "100"))

ALLOWED_IMAGE_EXTENSIONS: set = {".png", ".jpg", ".jpeg"}
ALLOWED_VIDEO_EXTENSIONS: set = {".mp4", ".avi", ".mov", ".mkv"}

# CORS Origins
_raw_cors = os.environ.get(
    "CORS_ORIGINS",
    "http://localhost:3000,http://127.0.0.1:3000,https://sih26126.vercel.app",
)
CORS_ORIGINS: List[str] = [orig.strip() for orig in _raw_cors.split(",") if orig.strip()]

# Server Host & Port
BACKEND_HOST: str = os.environ.get("BACKEND_HOST", "127.0.0.1")
BACKEND_PORT: int = int(os.environ.get("BACKEND_PORT", "8000"))

# Ensure runtime directories exist
for d in [OUTPUTS_DIR, MODELS_DIR, JOBS_DIR, UPLOADS_DIR]:
    d.mkdir(parents=True, exist_ok=True)
