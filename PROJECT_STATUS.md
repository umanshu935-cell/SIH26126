# SIH26126 – Project Status Report

**Last Updated**: 2026-11-30  
**Branch**: `main`

---

## Model Checkpoint

| Property | Value |
|---|---|
| Path | `outputs/models/best_model.pt` (excluded from GitHub via `.gitignore`) |
| Architecture | LRASPP MobileNetV3-Large |
| SHA256 | `f530a7a0e0eb3186b8dfc0914ae185ca721231329e5f622bce4e537812b26081` |
| Size | 37.21 MB |
| Training Epochs | 3 (400-sample subset; CPU-constrained baseline) |
| Validation mIoU (training subset) | 22.22% |
| Integrity Verification | Cryptographic SHA256 verified on load and after remote download |
| Failure Mode | Raises `FileNotFoundError` / `RuntimeError` explicitly when weights missing or tampered |

---

## Verified Benchmark Metrics (Freshly Regenerated)

### 1. Apples-to-Apples Binary Traversability Comparison (Validation Split, 733 images)

Target: Binary Traversable Ground (`Dirt`, `Asphalt`, `Concrete`) vs. non-traversable.

| Metric | HSV Baseline (`outputs/baseline_val_metrics.json`) | AI Segmentation (`outputs/model_val_binary_metrics.json`) |
|---|---|---|
| Samples Evaluated | 733 | 733 |
| Binary IoU | **17.47%** | **15.34%** |
| Precision | 24.15% | **91.04%** |
| Recall | **38.71%** | 15.57% |
| F1-Score | **29.74%** | 26.60% |
| Mean Latency | **2.06 ms (485.0 FPS)** | 71.25 ms (14.0 FPS) |

### 2. 25-Class Semantic Segmentation (Complete Isolated Test Split, 1,924 images)

Source: `outputs/model_test_metrics.json` (sequences: `creek`, `park-1`, `trail-7`, `trail-13`).

| Metric | Value |
|---|---|
| Samples Evaluated | 1,924 |
| Mean IoU (mIoU) | **17.47%** |
| Overall Pixel Accuracy | **66.89%** |
| Macro Precision | **27.29%** |
| Macro Recall | **24.62%** |
| Macro F1-Score | **23.41%** |
| Binary Path IoU (test split) | 28.91% |
| Mean Inference Latency | 81.45 ms (12.3 FPS) |

---

## Completed Hardening & Fixes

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
| CPU-Limited Training | Host has no CUDA GPU (`CUDA: False`, 6 CPU threads). One full epoch on 4,779 train + 733 val images takes ~20–25 min on CPU, so extended 20–50 epoch training was not run locally; checkpoint remains the 3-epoch/400-sample baseline. |
| Low Recall on Rare Ground Classes | Binary recall on `val` is 15.57% (with 91.04% precision), reflecting under-prediction of rare ground classes in the 3-epoch baseline. |
| No Genuine Recorded Video Fixture in Repo | Live video end-to-end tests skip when `GENUINE_TEST_VIDEO_PATH` is unset. |
| 2D Image-Space Navigation Only | No metric depth, GPS, or physical vehicle actuation. |
