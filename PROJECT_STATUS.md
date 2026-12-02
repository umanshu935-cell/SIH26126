# SIH26126 – Project Status Report (Experimental Demonstration)

**Last Updated**: 2026-11-30  
**Branch**: `main`  
**Deployment Stage**: Ready for Experimental Demonstration (Frozen Model)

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

## Known Limitations & Terrain Generalization

| Limitation | Technical Detail & Impact |
|---|---|
| Validation-to-Test Generalization Gap | Binary IoU drops from 86.94% on validation to 64.56% on test. This is driven by split composition differences: validation (`park-8`, `trail-5`) is 94.7% Asphalt (where IoU is 88.40%), whereas test (`creek`, `park-1`, `trail-7`, `trail-13`) is 76.8% Concrete and 18.3% Dirt. |
| Dirt Misclassification Weakness | Dirt (Class 1) achieves 0.00% IoU on validation and 0.42% on test. In training, Gravel has 32.4M pixels (8.95%) and Mulch has 41.0M pixels (11.34%), while Dirt has only 752k pixels (0.21%) — a 43:1 to 54:1 disparity. In unpaved trails, 43%–53% of dirt pixels are predicted as Gravel and 14%–15% as Mulch. In navigation, gravel/mulch are classified as `CONDITIONAL` (cost 0.4), but they count as False Negatives against the strict 3-class academic binary target. |
| Concrete Sequence Sparsity in Val | Concrete (Class 23) achieves only 0.97% IoU in validation because it represents only 0.07% (63k px) of the validation split. When present in volume in the test split (2.67M px / 76.8% of traversable ground), the model achieves **82.97% IoU and 91.60% recall**, confirming concrete features are properly learned. |
| CPU-Only Host & No Cloud CLIs | Host has no CUDA GPU (`CUDA: False`, 6 CPU threads) and no `vercel`/`render`/`docker`/`gh` CLIs or cloud credentials installed; remote deployment commands must be executed from an authenticated environment. |
| No Genuine Recorded Video Fixture in Repo | Live video end-to-end tests skip when `GENUINE_TEST_VIDEO_PATH` is unset (synthetic video generation is strictly prohibited). |
| Ephemeral Job Storage on Render Free | On Render's Free tier (`plan: free`), container disk is ephemeral with no persistent volume: SQLite job records (`outputs/jobs.db`), uploads, and generated video/CSV files (`outputs/jobs/`) do not persist across container restarts, redeploys, or idle spin-down. |
| Single-Job Free-Tier Video Concurrency | Concurrent video submissions while another video job is active or queued are rejected with HTTP 429, and jobs are capped at 1–100 frames on Render Free (512 MB RAM). |
| 2D Image-Space Navigation Only | No metric depth, LiDAR, GPS, or physical vehicle actuation. Operates in 2D camera coordinates. |

---

## Test Suite Verification

- **Total Tests Collected**: 33
- **Passed**: **31 passed** in 56.22s
- **Skipped**: **2 skipped** (`test_api_video_job_with_uploaded_file`, `test_video_job_lifecycle` — skipped due to strict prohibition of synthetic video fixtures)
- **Failed**: **0 failed**
- **Frontend Build**: `next build` compiled with exit code 0; ESLint passed with 0 errors.
