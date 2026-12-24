# SIH26126 – RGB-Based Vision Autonomous Navigation System

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.136-green.svg)](https://fastapi.tiangolo.com)
[![Next.js](https://img.shields.io/badge/Next.js-16.4-black.svg)](https://nextjs.org/)
[![RUGD Citation: IROS 2019](https://img.shields.io/badge/Dataset-RUGD%20(IROS%202019)-yellow.svg)](#9-dataset-provenance--licensing)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

An end-to-end, laptop-based autonomous vision navigation and environment understanding software system developed for the Smart India Hackathon problem statement **SIH26126**.

> [!NOTE]
> **Scope & Credibility Statement:** This is a **laptop CPU software application** that analyzes genuine **monocular RGB** outdoor imagery and recorded video from the **RUGD** dataset. It computes traversability, free-space corridors, and steering waypoints strictly in **2D image camera coordinates `(u, v)`** — it is **not** a physical vehicle controller and does **not** use LiDAR, GPS, depth cameras, or synthetic/simulated frames.

### Quick Summary

- **Problem**: Unstructured off-road terrain lacks lane markings, making naive color-thresholding fail under grass shadows and foliage (`17.47%` binary IoU).
- **Solution**: 25-class semantic segmentation (**LRASPP MobileNetV3-Large**, PyTorch) paired with a 4-tier traversability cost engine, polar ray-casting free-space detector, temporal safety state machine, **FastAPI** backend, and **Next.js 16** telemetry dashboard.
- **Verified Results**: Improves validation binary traversable-ground IoU from **`17.47%`** (HSV baseline) to **`86.94%`** (`tau = 0.60`, F1 `93.02%`), and achieves **`64.56%`** binary path IoU / **`28.37%`** 25-class mIoU on the isolated 1,924-image RUGD test split at **`11.6 FPS`** (`85.86 ms`) on laptop CPU.
- **Live Frontend**: [sih-26126-taupe.vercel.app](https://sih-26126-taupe.vercel.app)

---

## 1. System Architecture

```mermaid
graph TD
    A[RGB Camera Input: Image / Video] --> B[Input Validation & Preprocessing]
    B --> C1[Colour-Threshold Baseline: HSV + ROI]
    B --> C2[AI Semantic Segmentation: LRASPP MobileNetV3]
    C1 --> D1[Binary Path Mask]
    C2 --> D2[25-Class Semantic Mask & Confidence Map]
    D2 --> E[4-Tier Traversability Policy Engine]
    E --> F[Continuous Cost Map & Obstacle Contours]
    F --> G[Free-Space Corridor & Polar Ray-Caster]
    G --> H[Centerline Waypoints & Steering Estimator]
    H --> I[Temporal Filter & Safety State Machine]
    I --> J[Autonomous Telemetry HUD & Logger]
    J --> K[FastAPI Backend REST & Background Worker]
    K --> L[Next.js 16 Web Dashboard on Vercel]
```

---

## 2. Strict Adherence to Non-Negotiable Constraints

1. **Hardware Constraints**: Entirely software-based. Optimized for laptop CPU execution (12-core AMD Ryzen, 16 GB RAM). No physical actuators, vehicle controllers, or microcontrollers required.
2. **Sensor Constraints**: Exclusively monocular RGB visual data. No LiDAR, no GPS coordinates, no ultrasonic or depth cameras.
3. **Data Constraints**: Authenticated on the official RUGD dataset (7,436 authentic image-mask pairs across 18 sequences). Zero synthetic, AI-generated, or simulated data.
4. **Navigation Constraints**: All corridors and waypoints are computed strictly in image camera coordinates `(u, v)`. Does not invent real-world GPS coordinates or physical vehicle dynamics.
5. **Safety Claims**: Disclaims physical vehicle actuation; explicitly models failure and uncertainty states (`PATH_BLOCKED`, `NO_SUITABLE_PATH`, `LOW_CONFIDENCE`, `INSUFFICIENT_INFORMATION`).

---

## 3. Dataset Integrity & Sequence-Based Split

Dataset: **RUGD (Rural Unstructured Ground Driving)**
- Total Verified Image-Mask Pairs: **7,436** (550 × 688 resolution, RGB image + uint8 class mask [0..24]).
- Sequence-Based Partition (no frame leakage):
  - **Train Split (12 sequences, 4,779 images)**: `park-2`, `trail`, `trail-3`, `trail-4`, `trail-6`, `trail-9`, `trail-10`, `trail-11`, `trail-12`, `trail-14`, `trail-15`, `village`
  - **Validation Split (2 sequences, 733 images)**: `park-8`, `trail-5`
  - **Test Split (4 sequences, 1,924 images)**: `creek`, `park-1`, `trail-7`, `trail-13`

### 25-Class Semantic Taxonomy
| ID | Class | RGB Color | Traversability Tier | Cost |
|---|---|---|---|---|
| 0 | Void | (0, 0, 0) | Ignored / Background | 1.0 |
| 1 | Dirt | (108, 64, 20) | Traversable | 0.0 |
| 2 | Sand | (255, 229, 204) | Conditional | 0.4 |
| 3 | Grass | (0, 102, 0) | Conditional | 0.4 |
| 4 | Tree | (0, 255, 0) | Obstacle | 1.0 |
| 5 | Pole | (0, 153, 153) | Obstacle | 1.0 |
| 6 | Water | (0, 128, 255) | Obstacle | 1.0 |
| 7 | Sky | (0, 0, 255) | Ignored / Background | 1.0 |
| 8 | Vehicle | (255, 255, 0) | Obstacle | 1.0 |
| 9 | Generic Object | (255, 0, 127) | Obstacle | 1.0 |
| 10 | Asphalt | (64, 64, 64) | Traversable | 0.0 |
| 11 | Gravel | (255, 128, 0) | Conditional | 0.4 |
| 12 | Building | (255, 0, 0) | Obstacle | 1.0 |
| 13 | Mulch | (153, 76, 0) | Conditional | 0.4 |
| 14 | Rock-bed | (102, 102, 0) | Conditional | 0.4 |
| 15 | Log | (102, 0, 0) | Obstacle | 1.0 |
| 16 | Bicycle | (0, 255, 128) | Obstacle | 1.0 |
| 17 | Person | (204, 153, 255) | Obstacle | 1.0 |
| 18 | Fence | (102, 0, 204) | Obstacle | 1.0 |
| 19 | Bush | (255, 153, 204) | Obstacle | 1.0 |
| 20 | Sign | (0, 102, 102) | Obstacle | 1.0 |
| 21 | Rock | (153, 204, 255) | Obstacle | 1.0 |
| 22 | Bridge | (102, 255, 255) | Conditional | 0.4 |
| 23 | Concrete | (101, 101, 11) | Traversable | 0.0 |
| 24 | Picnic-table | (114, 85, 47) | Obstacle | 1.0 |

---

## 4. Experimental Benchmark Results

> [!IMPORTANT]
> All metrics are computed from actual model inference on authentic RUGD images using dataset-level confusion matrix accumulation. Binary traversability and 25-class segmentation are **different tasks** and are reported separately — their IoU values are not directly comparable.

### 4.1 Binary Traversability Comparison (Apples-to-Apples)
Both systems evaluated on the **same RUGD validation split (733 images)** detecting the same binary target: traversable ground (`Dirt`, `Asphalt`, `Concrete`) vs. non-traversable. The AI model uses a validation-tuned probability threshold (`tau = 0.60`) on summed traversable ground probabilities.

| Metric | Colour-Threshold Baseline (HSV + ROI) | AI Segmentation — Binary Ground (LRASPP) |
|---|---|---|
| **Task** | Binary traversable ground mask | Binary traversable ground (3 classes merged, `tau = 0.60`) |
| **Evaluation Split** | Validation — 733 images (`outputs/baseline_val_metrics.json`) | Validation — 733 images (`outputs/model_val_binary_metrics.json`) |
| **Binary IoU** | 17.47% | **86.94%** |
| **Precision** | 24.15% | **97.73%** |
| **Recall** | 38.71% | **88.73%** |
| **F1-Score** | 29.74% | **93.02%** |
| **CPU Latency** | **2.06 ms (485.0 FPS)** | 81.04 ms (12.3 FPS) |
| **Failure Modes** | High false positives on grass shadows & foliage | Occasional boundary misses on shaded dirt/concrete transitions |

### 4.2 25-Class Semantic Segmentation (AI Model — Separate Task)
Evaluated on the **complete isolated test split (1,924 images from `creek`, `park-1`, `trail-7`, `trail-13`)** (`outputs/model_test_metrics.json`). This measures full 25-class understanding — a strictly harder task than binary traversability.

| Metric | AI Semantic Segmentation (LRASPP MobileNetV3-Large) |
|---|---|
| **Task** | 25-class pixel-level semantic segmentation |
| **Evaluation Split** | Test — complete 1,924 images (isolated sequences) |
| **Mean IoU (mIoU)** | **28.37%** (25-class macro) |
| **Overall Pixel Accuracy** | **71.18%** |
| **Macro Precision** | **38.41%** |
| **Macro Recall** | **46.13%** |
| **Macro F1-Score** | **37.61%** |
| **Binary Path IoU (Test, `tau = 0.60`)** | **64.56%** (Precision: 81.27%, Recall: 75.85%, F1: 78.47%) |
| **CPU Inference Latency** | 85.86 ms (11.6 FPS, real-time capable) |

> [!NOTE]
> Trained for 3 full epochs (`4,712.7s` / ~78.5 min on CPU, `CUDA: False`, 6 threads) across all **4,779 training images** using ENet log-inverse class weights ($w_c = 1 / \ln(1.02 + p_c)$) computed from the training split only, with checkpoint selection and binary threshold tuning ($\tau = 0.60$) performed strictly on the **733-image validation split**. Test data was never used for training, threshold tuning, or model selection.

---

## 5. Directory Structure

```
SIH26126/
├── .github/
│   ├── workflows/ci.yml              # GitHub Actions CI (pytest + Next.js lint/build)
│   └── dependabot.yml                # Automated pip, npm, and Actions updates
├── configs/                          # RUGD dataset taxonomy & config
├── outputs/
│   ├── baseline_val_metrics.json     # HSV baseline empirical evaluation
│   ├── model_val_binary_metrics.json # Validation binary traversability metrics
│   ├── model_test_metrics.json       # 25-class test split evaluation
│   ├── hsv_config.json               # Tuned HSV bounds & ROI
│   └── models/training_history.json  # Training loss/metric log (.pt weights hosted externally)
├── samples/                          # Sample RUGD frames & manifest
├── src/
│   ├── dataset/rugd_dataset.py       # PyTorch Dataset & color conversion
│   ├── baseline/                     # HSV baseline detector & evaluator
│   ├── models/                       # LRASPP builder, trainer, evaluator, SHA256 loader
│   ├── navigation/                   # Traversability, ray-casting, waypoints, video HUD
│   └── backend/                      # FastAPI REST API & SQLite job store
├── frontend/                         # Next.js 16 App Router Dashboard
└── tests/                            # Unit, navigation, model, and API integration tests
```

---

## 6. Local Installation & Execution Guide

### 6.1 Backend Setup (Python 3.12)

```bash
# Clone the repository
git clone https://github.com/umanshu935-cell/SIH26126.git
cd SIH26126

# Create and activate virtual environment (Linux/macOS)
python3 -m venv .venv
source .venv/bin/activate

# Or on Windows PowerShell:
# python -m venv .venv
# .\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
cp .env.example .env
```

### 6.2 Run Automated Tests

```bash
# Portable unit tests (no local RUGD dataset or checkpoint required)
pytest tests/test_navigation.py tests/test_live_video_job.py tests/test_dataset.py tests/test_model.py \
  -k "not test_dataset_splits_and_sample and not test_segmentation_inference_outputs and not test_segmentation_visuals" -v

# Full backend & API suite (requires outputs/models/best_model.pt or MODEL_WEIGHTS_URL, and processed RUGD manifest)
pytest tests/ --ignore=tests/test_browser_ui.py -v
```

> **Optional Browser E2E Tests**: `tests/test_browser_ui.py` uses Playwright (`pip install playwright && playwright install`) against a running backend + frontend server.

### 6.3 Start FastAPI Backend & Next.js Frontend

```bash
# Terminal 1: FastAPI Backend (docs at http://127.0.0.1:8000/docs)
uvicorn src.backend.api:app --host 127.0.0.1 --port 8000 --reload

# Terminal 2: Next.js Frontend Dashboard (http://localhost:3000)
cd frontend
npm install
npm run dev
```

---

## 7. Production Deployment (Vercel & Docker Backend)

### 7.1 Frontend Deployment to Vercel
1. Set `NEXT_PUBLIC_API_URL` in Vercel Environment Variables to your deployed backend HTTPS URL.
2. Deploy `frontend/` via `vercel deploy --prod`.

### 7.2 Backend Hosting
The Python FastAPI backend is containerized via `Dockerfile` (Python 3.12-slim + OpenCV/FFmpeg system libs) and configured in `render.yaml`:
- Required environment variables: `PROJECT_ROOT=/app`, `MODEL_WEIGHTS_URL`, `MODEL_EXPECTED_SHA256`, `TRAVERSABILITY_PROB_THRESHOLD=0.60`, and `CORS_ORIGINS`.
- **Render Free Tier Ephemeral Storage Limitation**: On Render's Free plan (`plan: free`), the container filesystem is ephemeral (`outputs/jobs.db`, `outputs/uploads/`, and `outputs/jobs/` do not survive restarts/redeploys), and background video processing is serialized to 1 active job (up to 100 frames) to fit within 512 MB RAM.

```bash
uvicorn src.backend.api:app --host 0.0.0.0 --port $PORT
```

---

## 8. Limitations & Future Improvements

### Current Limitations
- **25-Class Generalization Gap**: Validation mIoU (`35.86%`) drops to `28.37%` on unseen test sequences (`creek`, `park-1`, `trail-7`, `trail-13`), and binary path IoU drops from `86.94%` to `64.56%` under unseen lighting and terrain conditions.
- **CPU Inference Speed**: LRASPP MobileNetV3-Large runs at `85.86 ms` (`11.6 FPS`) on laptop CPU, compared to `2.06 ms` (`485.0 FPS`) for the HSV baseline.
- **2D Image-Space Navigation Only**: Corridors and waypoints operate strictly in pixel coordinates `(u, v)` with no metric depth estimation, GPS localization, or physical vehicle actuation.
- **Free-Tier Hosting Constraints**: Ephemeral job storage and 100-frame video cap on Render Free Tier.

### Planned Improvements
- Extended multi-epoch GPU fine-tuning and evaluation of lightweight segmentation backbones (selecting strictly on `val`).
- Modularizing `frontend/src/app/page.tsx` and `src/backend/api.py` into smaller feature components and FastAPI routers.
- Adding genuine recorded outdoor video verification via `GENUINE_TEST_VIDEO_PATH` in `tests/test_live_video_job.py`.

---

## 9. Dataset Provenance & Licensing

- **Code License**: Original project source code is licensed under the [MIT License](LICENSE).
- **Dataset Provenance**: The **RUGD (Rural Unstructured Ground Driving)** dataset was collected and published by Wigness et al.:

> M. Wigness, S. Eum, J. G. Rogers, D. Han, and H. Kwon, "A RUGD Dataset for Autonomous Navigation and Visual Perception in Unstructured Outdoor Environments," in *Proc. IEEE/RSJ Int. Conf. Intelligent Robots and Systems (IROS)*, 2019.

- **Access**: Refer to the [official RUGD project page](http://rugd.vision) for current access terms and redistribution restrictions.
- **Redistribution Policy**: Raw bulk dataset archives are **never** bundled or redistributed in this repository. Only model outputs and anonymised evaluation metrics are included.
