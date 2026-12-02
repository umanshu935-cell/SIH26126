# SIH26126 – RGB-Based Vision Autonomous Navigation System

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.136-green.svg)](https://fastapi.tiangolo.com)
[![Next.js](https://img.shields.io/badge/Next.js-16.4-black.svg)](https://nextjs.org/)
[![RUGD Citation: IROS 2019](https://img.shields.io/badge/Dataset-RUGD%20(IROS%202019)-yellow.svg)](#8-dataset-provenance--terms)

An end-to-end, production-grade autonomous vision navigation and environment understanding system developed for the Smart India Hackathon problem statement **SIH26126**.

The system analyzes genuine outdoor imagery and recorded off-road video streams to classify terrain, perform 25-class pixel-level semantic segmentation, detect obstacles, map traversability costs, compute collision-free navigation corridors via radial ray-casting, estimate visual waypoints and steering angles, and render real-time telemetry HUDs.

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
├── manifests/
│   └── rugd_split_manifest.csv       # 7,436 authentic image-annotation pairs
├── processed\
│   ├── labels\                       # Single-channel uint8 class masks [0..24]
│   │   ├── train\                    # 4,779 training masks
│   │   ├── val\                      # 733 validation masks
│   │   └── test\                     # 1,924 test masks
│   └── rugd_processed_manifest.csv
├── outputs\
│   ├── baseline_val_metrics.json     # HSV baseline empirical evaluation
│   ├── model_test_metrics.json       # 25-class test split evaluation
│   ├── hsv_config.json               # Tuned HSV bounds & ROI
│   └── models\
│       ├── best_model.pt             # Trained LRASPP checkpoint
│       └── training_history.json
├── src\
│   ├── dataset\
│   │   └── rugd_dataset.py           # PyTorch Dataset & color conversion
│   ├── baseline\
│   │   ├── hsv_baseline.py           # Configurable HSV baseline detector
│   │   └── evaluate_baseline.py      # Automated validation evaluator
│   ├── models\
│   │   ├── segmentation_module.py    # LRASPP / DeepLabV3+ builder & inference
│   │   ├── trainer.py                # Sequence-split training loop & checkpointing
│   │   └── evaluator.py              # Confusion matrix & test evaluation
│   ├── navigation\
│   │   ├── traversability.py         # 4-tier cost mapping & obstacle extraction
│   │   ├── corridor_detector.py      # Polar ray-casting free space detector
│   │   ├── navigation_engine.py      # Waypoints, steering & state machine
│   │   └── video_pipeline.py         # Video processor & HUD overlay renderer
│   └── backend\
│       └── api.py                    # FastAPI REST API & background worker
├── frontend\                         # Next.js 16 App Router Dashboard
│   ├── src\
│   │   ├── app\page.tsx              # Interactive HUD & multi-tab dashboard
│   │   └── types\navigation.ts       # TypeScript definitions
│   └── vercel.json                   # Vercel deployment config
└── tests\
    ├── test_dataset.py               # Dataset & color roundtrip tests
    ├── test_baseline.py              # Baseline detection & ROI tests
    ├── test_model.py                 # Segmentation forward pass tests
    ├── test_navigation.py            # Corridor & state machine tests
    └── test_api.py                   # FastAPI endpoint integration tests
```

---

## 6. Local Execution Guide

### 6.1 Run Automated Tests
```powershell
cd C:\SIH26126
.\.venv\Scripts\python.exe -m pytest tests/ -v
```
All 23 unit and integration tests pass cleanly (run from project root).

### 6.2 Start FastAPI Backend Server
```powershell
cd C:\SIH26126
.\.venv\Scripts\python.exe -m uvicorn src.backend.api:app --host 127.0.0.1 --port 8000 --reload
```
API documentation is accessible at `http://127.0.0.1:8000/docs`.

### 6.3 Start Next.js Frontend Dashboard
```powershell
cd C:\SIH26126\frontend
npm.cmd run dev
```
Open `http://localhost:3000` in any web browser.

---

## 7. Production Deployment (Vercel & Python Backend)

### 7.1 Frontend Deployment to Vercel
1. Authenticate with Vercel:
   ```powershell
   cd C:\SIH26126\frontend
   .\node_modules\.bin\vercel.cmd login
   ```
2. Deploy production build:
   ```powershell
   .\node_modules\.bin\vercel.cmd deploy --prod --yes
   ```
3. Set the production backend URL environment variable:
   ```powershell
   .\node_modules\.bin\vercel.cmd env add NEXT_PUBLIC_API_URL production
   ```

### 7.2 Backend Hosting
The Python FastAPI backend can be containerized and hosted on platforms supporting Python 3.12 (e.g. Render, Railway, AWS EC2, or GCP Cloud Run).
- **Render Free Tier Ephemeral Storage Limitation**: On Render's Free web service plan (`plan: free`), the container filesystem is ephemeral. The SQLite job database (`outputs/jobs.db`), uploaded videos (`outputs/uploads/`), and generated video/CSV artifacts (`outputs/jobs/`) do **not** survive container restarts, redeploys, or idle spin-downs. Background video execution is also serialized to one active job at a time (up to 100 frames) to respect the 512 MB RAM ceiling.

Run command:
```bash
uvicorn src.backend.api:app --host 0.0.0.0 --port $PORT
```

---

## 8. Dataset Provenance & Licensing

The **RUGD (Rural Unstructured Ground Driving)** dataset was collected and published by Wigness et al.:

> M. Wigness, S. Eum, J. G. Rogers, D. Han, and H. Kwon, "A RUGD Dataset for Autonomous Navigation and Visual Perception in Unstructured Outdoor Environments," in *Proc. IEEE/RSJ Int. Conf. Intelligent Robots and Systems (IROS)*, 2019.

- **Access**: The dataset is made available by the original authors for research purposes. Refer to the [official RUGD project page](http://rugd.vision) for current access terms and any redistribution restrictions.
- **Usage in this project**: Used strictly for academic research and evaluation under terms consistent with the original publication. No claim is made as to any specific license permitting redistribution.
- **Redistribution Policy**: Raw bulk dataset archives are **never** bundled or redistributed. Only model outputs and anonymised evaluation metrics are included in the repository and production deployment.
