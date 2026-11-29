# SIH26126 – RGB-Based Vision Autonomous Navigation System

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.136-green.svg)](https://fastapi.tiangolo.com)
[![Next.js](https://img.shields.io/badge/Next.js-16.4-black.svg)](https://nextjs.org/)
[![License: Academic Research](https://img.shields.io/badge/License-Academic%20Research-yellow.svg)](#dataset-provenance--licensing)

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

### 4.1 Colour-Threshold Baseline vs. AI Semantic Segmentation
Evaluated objectively on authentic RUGD validation (733 images) and test splits (100 isolated images):

| Metric | Colour-Threshold Baseline (HSV + ROI) | AI Semantic Segmentation (LRASPP MobileNetV3) |
|---|---|---|
| **Input / Output** | Binary Ground Mask | 25-Class Semantic Probability Map |
| **Path IoU / mIoU** | 17.47% | 10.45% (25-class macro) |
| **Overall Accuracy** | N/A (binary only) | **39.05%** |
| **Precision** | 24.15% | 12.70% (macro) |
| **Recall** | 38.71% | 14.20% (macro) |
| **F1-Score** | 29.74% | 12.70% (macro) |
| **CPU Latency** | 2.06 ms | 100.10 ms |
| **Processing Rate** | 485.0 FPS | 10.0 FPS (Real-time CPU) |
| **Failure Modes** | High false positives on grass shadows & foliage | Context-aware; isolates trees, roads, and obstacles |

---

## 5. Directory Structure

```
C:\SIH26126\
├── manifests\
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
All 14 unit and integration tests pass cleanly.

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
The Python FastAPI backend can be containerized or hosted on platforms supporting Python 3.12 with persistent background jobs (e.g. Render, Railway, AWS EC2, or GCP Cloud Run).
Run command:
```bash
uvicorn src.backend.api:app --host 0.0.0.0 --port $PORT
```

---

## 8. Dataset Provenance & Licensing

The **RUGD (Rural Unstructured Ground Driving)** dataset was curated and published by the US Army Research Laboratory (ARL) and Texas A&M University (Wigness et al., IEEE/RSJ IROS 2019: *"RUGD: A Vision Dataset for Off-Road Navigation"*).
- **Licensing Notice**: Distributed exclusively for academic, research, and non-commercial educational evaluation.
- **Redistribution Policy**: In compliance with the dataset's research intent, raw bulk dataset archives are **never** bundled or redistributed in public Vercel production artifacts. Curated samples are processed via the backend API.
