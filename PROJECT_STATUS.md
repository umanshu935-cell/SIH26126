# SIH26126 – Project Status Report

**Last Updated**: 2026-11-30  
**Branch**: `main`  
**Latest Commit**: Code-review corrections (see `git log --oneline`)

---

## Test Suite Status

```
Platform: Windows, Python 3.12.10
Test Framework: pytest 9.2.0
Total Tests: 23
Passed: 23 ✅
Failed: 0
Skipped: 0
```

**Modules covered**: `test_api` (7), `test_baseline` (3), `test_dataset` (3), `test_model` (5), `test_navigation` (5)

---

## Model Checkpoint

| Property | Value |
|---|---|
| Path | `outputs/models/best_model.pt` |
| Architecture | LRASPP MobileNetV3-Large |
| SHA256 | `f530a7a0e0eb3186b8dfc0914ae185ca721231329e5f622bce4e537812b26081` |
| Size | 37.21 MB |
| Training Epochs | 3 (baseline; compute-limited) |
| Validation mIoU | 22.22% |
| Integrity Verification | ✅ Cryptographic SHA256 on every load |
| Failure Mode | Raises `FileNotFoundError` explicitly when weights missing |

---

## Verified Benchmark Metrics

### Binary Traversability (HSV Baseline — Validation Split, 733 images)

| Metric | Value |
|---|---|
| Traversable Ground IoU | 17.47% |
| Precision | 24.15% |
| Recall | 38.71% |
| F1-Score | 29.74% |
| Mean Latency | 2.06 ms |
| FPS | 485.0 |

*Source*: `outputs/baseline_val_metrics.json`

### 25-Class Semantic Segmentation (AI Model — Test Split, 100 samples)

| Metric | Value |
|---|---|
| Mean IoU (mIoU) | 10.45% |
| Overall Pixel Accuracy | 39.05% |
| Macro Precision | 11.21% |
| Macro Recall | 16.97% |
| Macro F1-Score | 12.70% |
| Mean Inference Latency | 100.10 ms |
| FPS | 10.0 |

*Source*: `outputs/model_test_metrics.json`

> **Note**: 10.45% mIoU reflects a 3-epoch baseline trained on 400 samples due to compute constraints. Extending training to all 4,779 images over 50+ epochs would materially improve mIoU. The model already achieves 39.05% pixel accuracy and real-time 10 FPS CPU inference.

---

## Completed Code-Review Corrections

| Issue | Description | Status |
|---|---|---|
| Issue 1 | Model checkpoint integrity — SHA256 verification; explicit failure on missing weights | ✅ Done |
| Issue 2a | Metric accumulation — dataset-level confusion matrix (not batch-average) | ✅ Done |
| Issue 2b | Binary traversability comparison metrics separated from 25-class | ✅ Done |
| Issue 3 | README benchmark table split into two separate apples-to-apples tables; corrected recall (14.20% → 16.97%) and precision (12.70% → 11.21%) | ✅ Done |
| Issue 4 | Video endpoint requires genuine uploaded file; synthetic still-image video generation removed | ✅ Done |
| Issue 5 | Backend portability — all hardcoded `C:\SIH26126` paths removed; central `src/config.py` with env-var overrides | ✅ Done |
| Issue 6 | Production job store — SQLite-backed `JobStore`; orphan recovery on restart | ✅ Done |
| Issue 7 | Frontend hardening — no hardcoded CPU description; benchmark shows N/A not invented defaults; video requires real file | ✅ Done |
| Issue 8 | RUGD dataset licensing — accurate citation (Wigness et al., IROS 2019); no unsupported legal claims | ✅ Done |
| Issue 9 | Test suite — updated for new API contract; added integrity and missing-weights tests; pytest path config fixed | ✅ Done |

---

## Known Limitations

| Limitation | Description | Mitigation |
|---|---|---|
| Low mIoU | 10.45% mIoU from 3 epochs / 400 samples; compute-limited baseline | Report honestly; note that pixel accuracy (39.05%) and real-time FPS (10) are achieved |
| No real-world distance | Navigation estimates are 2D image-space only; no metric depth | Explicitly disclosed in UI and documentation |
| No physical vehicle | Software simulation only; no actuation | Explicitly disclosed throughout |
| Binary traversability comparison | AI binary IoU for the same val split requires a fresh evaluator run | `model_test_metrics.json` now records `binary_traversability` sub-dict |
| Playwright UI test | Full browser test requires backend running and Playwright installed | Separate test; not in standard CI run |

---

## Architecture Summary

```
RGB Image / Video
        │
        ▼
Input Validation & Security Checks
        │
   ┌────┴────┐
   │         │
HSV Baseline  LRASPP MobileNetV3-Large (25 classes)
   │         │
   │    Confidence Map + Semantic Mask
   │         │
   │    4-Tier Traversability Policy Engine
   │         │
   │    Cost Map + Obstacle Contours
   │         │
   │    Polar Ray-Casting Corridor Detector
   │         │
   │    Waypoints + Steering Estimator
   │         │
   │    Temporal Filter + Safety State Machine
   └─────────┤
             │
        FastAPI REST API (async)
             │
        Next.js 16 Dashboard (Vercel)
```

---

## File Structure

```
SIH26126/
├── conftest.py                       # pytest root path configuration
├── pytest.ini                        # pytest configuration
├── src/
│   ├── config.py                     # Portable centralised configuration
│   ├── dataset/rugd_dataset.py
│   ├── baseline/
│   │   ├── hsv_baseline.py
│   │   └── evaluate_baseline.py
│   ├── models/
│   │   ├── model_loader.py           # SHA256 verification + secure download
│   │   ├── segmentation_module.py    # Requires trained weights; explicit failure
│   │   ├── trainer.py                # Dataset-level confusion matrix accumulation
│   │   └── evaluator.py             # Binary + 25-class separated evaluation
│   ├── navigation/
│   │   ├── traversability.py
│   │   ├── corridor_detector.py
│   │   ├── navigation_engine.py
│   │   └── video_pipeline.py
│   └── backend/
│       ├── api.py                    # Production FastAPI (portable, secure)
│       └── job_store.py              # SQLite-backed persistent jobs
├── frontend/src/
│   ├── app/page.tsx                  # Next.js 16 dashboard (hardened)
│   └── types/navigation.ts           # TypeScript types (matches API)
├── tests/
│   ├── test_api.py
│   ├── test_baseline.py
│   ├── test_dataset.py
│   ├── test_model.py
│   └── test_navigation.py
├── outputs/
│   ├── baseline_val_metrics.json
│   └── model_test_metrics.json
├── manifests/rugd_split_manifest.csv
├── PROJECT_REQUIREMENTS.md
├── PROJECT_STATUS.md
└── NEXT_TASK.md
```
