# SIH26126 – Project Status Report

**Last Updated**: 2026-11-30  
**Branch**: `main`

---

## Model Checkpoint

| Property | Value |
|---|---|
| Path | `outputs/models/best_model.pt` (excluded from GitHub via `.gitignore`) |
| Architecture | LRASPP MobileNetV3-Large |
| SHA256 | `854945a03665bed154a11edbf737c8a8d46c0bdbe658a871465bb3b0cd9bde8b` |
| Size | 37.21 MB |
| Training Split & Epochs | Full 4,779-image train split, 3 epochs (`4,712.7s` / ~78.5 min on CPU) |
| Class-Imbalance Handling | ENet log-inverse class weights $w_c = 1 / \ln(1.02 + p_c)$ computed from train split only |
| Validation mIoU (733 images) | 35.86% |
| Validation Binary Threshold | `tau = 0.60` (selected on validation split only; never tuned on test) |
| Integrity Verification | Cryptographic SHA256 verified on load and after remote download |
| Failure Mode | Raises `FileNotFoundError` / `RuntimeError` explicitly when weights missing or tampered |

---

## Verified Benchmark Metrics (Frozen Model, `tau = 0.60`)

### 1. Apples-to-Apples Binary Traversability Comparison (Validation Split, 733 images)

Target: Binary Traversable Ground (`Dirt`, `Asphalt`, `Concrete`) vs. non-traversable.

| Metric | HSV Baseline (`outputs/baseline_val_metrics.json`) | AI Segmentation (`outputs/model_val_binary_metrics.json`) |
|---|---|---|
| Samples Evaluated | 733 | 733 |
| Binary IoU | 17.47% | **86.94%** |
| Precision | 24.15% | **97.73%** |
| Recall | 38.71% | **88.73%** |
| F1-Score | 29.74% | **93.02%** |
| Mean Latency | **2.06 ms (485.0 FPS)** | 81.04 ms (12.3 FPS) |

### 2. Frozen Isolated Test Split Evaluation (1,924 images)

Source: `outputs/model_test_metrics.json` (sequences: `creek`, `park-1`, `trail-7`, `trail-13`).

| Metric | Value |
|---|---|
| Samples Evaluated | 1,924 |
| Mean IoU (mIoU, 25-class) | **28.37%** |
| Overall Pixel Accuracy | **71.18%** |
| Macro Precision | **38.41%** |
| Macro Recall | **46.13%** |
| Macro F1-Score | **37.61%** |
| Binary Path IoU (`tau = 0.60`) | **64.56%** |
| Binary Precision / Recall / F1 | **81.27%** / **75.85%** / **78.47%** |
| Mean Inference Latency | 85.86 ms (11.6 FPS) |

---

## Completed Hardening & Fixes

- **Full-Split Class-Weighted Training**: Retrained LRASPP MobileNetV3-Large on all 4,779 training images with ENet log-inverse class weights, raising validation binary recall from 15.57% to 88.73% (`tau = 0.60`) and test mIoU from 17.47% to 28.37%.
- **Genuine-Only Video Testing**: Removed all synthetic video and camera-frame test fixtures (`test_live_video_job.py`, `test_api.py`). Video end-to-end tests explicitly skip unless `GENUINE_TEST_VIDEO_PATH` points to a genuine recorded outdoor video.
- **Sample-Path Whitelisting**: `sample_path` in `/api/v1/jobs/image` is strictly whitelisted against resolved paths in `PROCESSED_MANIFEST_PATH` / `SPLIT_MANIFEST_PATH` and blocks `..` traversal (HTTP 403).
- **Restricted Static Serving**: Static file serving is mounted exclusively at `/static/jobs` (`JOBS_DIR`), never exposing `outputs/models`, `jobs.db`, or raw `outputs/`.
- **Streaming Image Upload Limits**: `/api/v1/jobs/image` streams uploads in 256 KB chunks and aborts immediately with HTTP 413 if `MAX_IMAGE_SIZE_MB` (15 MB) is exceeded.
- **Production Frontend URL Enforcement**: Removed production `localhost:8000` fallback; requires `NEXT_PUBLIC_API_URL` in production and renders a configuration error banner if missing.
- **Aligned File Limits & Extensions**: Unified to `.png/.jpg/.jpeg` (max 15 MB) and `.mp4/.avi/.mov/.mkv` (max 100 MB) across `src/config.py`, `frontend/src/app/page.tsx`, and `PROJECT_REQUIREMENTS.md`.
- **Reproducible Backend Packaging**: Added `requirements.txt`, `Dockerfile`, `.dockerignore`, and `render.yaml`.
- **Dataset Provenance & Terms**: Removed unsupported license claims across `README.md`, `configs/rugd_dataset_config.json`, and `frontend/src/app/page.tsx`; cites Wigness et al. (IROS 2019) and references `http://rugd.vision`.
- **Secure Remote Checkpoint Download**: Hardened `download_weights_if_missing` with scheme validation (`https`/`http`), streaming timeout, SHA256 verification, atomic `Path.replace()`, and local HTTP server verification tests.

---

## Known Limitations

| Limitation | Description |
|---|---|
| CPU-Only Host & No Cloud CLIs | Host has no CUDA GPU (`CUDA: False`, 6 CPU threads) and no `vercel`/`render`/`docker`/`gh` CLIs or cloud credentials installed; remote deployment must be triggered from an authenticated environment. |
| No Genuine Recorded Video Fixture in Repo | Live video end-to-end tests skip when `GENUINE_TEST_VIDEO_PATH` is unset. |
| 2D Image-Space Navigation Only | No metric depth, LiDAR, GPS, or physical vehicle actuation. |
