# SIH26126 – Project Requirements Specification

## Problem Statement

**SIH Problem Number**: SIH26126  
**Domain**: Autonomous Navigation / Computer Vision  
**Category**: Software Application  

Develop an RGB-camera-based vision autonomous navigation system capable of understanding outdoor, unstructured environments. The system must analyse genuine outdoor images and recorded videos to identify terrain, obstacles, and possible navigable regions.

---

## Functional Requirements

### FR-1: Semantic Segmentation
- FR-1.1: Perform pixel-level 25-class semantic segmentation on genuine RGB images.
- FR-1.2: Use RUGD taxonomy (25 outdoor terrain and obstacle classes).
- FR-1.3: Run inference at ≥ 5 FPS on a standard laptop CPU (Intel/AMD).
- FR-1.4: Produce a colour-coded semantic mask and an overlay on the original image.
- FR-1.5: Output per-pixel class confidence scores.

### FR-2: Traversability Analysis
- FR-2.1: Classify all 25 classes into a 4-tier traversability hierarchy: Traversable, Conditional, Obstacle, Ignored.
- FR-2.2: Generate a continuous cost map (0.0–1.0) from the segmentation mask.
- FR-2.3: Produce a colour-coded traversability visualisation (green/yellow/red).
- FR-2.4: Detect and localise obstacle contours with bounding boxes and centroids.
- FR-2.5: Penalise low-confidence pixels by elevating their traversability cost.

### FR-3: Navigation Corridor & Waypoints
- FR-3.1: Detect the widest free-space corridor using polar ray-casting from a bottom-centre origin.
- FR-3.2: Estimate a safe steering heading angle (degrees) relative to image centre.
- FR-3.3: Generate up to 6 image-space visual waypoints along the corridor centreline.
- FR-3.4: Output a navigation state from: PATH_CLEAR, PATH_PARTIALLY_BLOCKED, PATH_BLOCKED, NO_SUITABLE_PATH, LOW_CONFIDENCE, INSUFFICIENT_INFORMATION.
- FR-3.5: Apply temporal exponential smoothing across consecutive video frames.

### FR-4: Image Analysis API
- FR-4.1: Accept uploaded images (PNG, JPG, JPEG) up to 15 MB, enforcing size limits while streaming.
- FR-4.2: Accept authenticated RUGD sample images strictly whitelisted in the approved RUGD manifest.
- FR-4.3: Return 6 visual telemetry layers as base64 data URIs: original image, segmentation mask, semantic overlay, traversability map, obstacle map, HUD overlay.
- FR-4.4: Validate file extension and size; reject disallowed types with HTTP 400 and oversized payloads with HTTP 413.
- FR-4.5: Return structured JSON with navigation state, steering angle, waypoints, corridor metrics, and class distribution.

### FR-5: Video Processing API
- FR-5.1: Accept a genuine uploaded video file (MP4, AVI, MOV, MKV) up to 100 MB only — no synthetic generation.
- FR-5.2: Process at most one active video job at a time (`1 <= max_frames <= 100`, rejecting busy concurrent requests with HTTP 429) on free-tier hosting.
- FR-5.3: Track job progress with SQLite-backed storage (`jobs.db`); durable persistence across restarts requires a persistent disk (Render Free containers use ephemeral storage).
- FR-5.4: Output an annotated HUD video (MP4) and a frame-by-frame telemetry CSV.
- FR-5.5: Recover orphaned `processing` jobs as `failed` on startup when local/persistent storage retains `jobs.db`.

### FR-6: Benchmark Evaluation
- FR-6.1: Report binary traversability metrics (IoU, Precision, Recall, F1) separately from 25-class segmentation.
- FR-6.2: Compute all metrics using dataset-level confusion matrix accumulation — not batch-level averaging.
- FR-6.3: Never display hardcoded fallback metric values; show "N/A" / "unavailable" when data is absent.
- FR-6.4: Preserve sequence-based train/val/test split with no data leakage.

### FR-7: Web Dashboard
- FR-7.1: Provide a Next.js web frontend with four tabs: Live Visual Analysis, Video Processing, Benchmark Evaluation, Traversability Policy.
- FR-7.2: Display all 6 visual telemetry layers with switchable view.
- FR-7.3: Show real-time navigation telemetry: state badge, steering heading compass, corridor width, latency, FPS.
- FR-7.4: Display live progress for video jobs with polling.
- FR-7.5: Show hardware information from live API health check — no hardcoded machine-specific values.

---

## Non-Functional Requirements

### NFR-1: Hardware Constraints
- Entirely software-based.
- Must run on a standard laptop (CPU only) with 8+ GB RAM.
- No physical hardware, vehicle, motors, or actuators.

### NFR-2: Sensor Constraints
- RGB visual input only.
- No LiDAR, GPS, depth camera, or IMU dependency.

### NFR-3: Data Authenticity
- No synthetic or AI-generated training images.
- No simulated environments or fabricated ground truth.
- Use genuine outdoor imagery from the RUGD dataset.

### NFR-4: Safety & Accuracy
- Navigation estimation is 2D image-space only. No metric real-world distances or GPS coordinates.
- Explicitly model and report failure states (blocked, uncertain, insufficient information).
- Do not claim physical vehicle control or guarantee physical safety.

### NFR-5: Security
- Validate file types and sizes before processing.
- Protect against path traversal attacks in sample_path parameter.
- Verify SHA256 integrity of model checkpoint before loading.
- Fail explicitly when trained weights are missing; never use randomly-initialized weights silently.

### NFR-6: Portability
- No hardcoded machine-specific paths in source code.
- All paths configurable via environment variables.
- Compatible with Windows (development) and Linux (production deployment).

### NFR-7: Performance
- Image inference latency ≤ 500 ms on a standard laptop CPU.
- Video pipeline operates at ≥ 1 FPS on CPU.

---

## Dataset Specification

**Dataset**: RUGD (Rural Unstructured Ground Driving)  
**Citation**: Wigness et al., IEEE/RSJ IROS 2019  
**Total Pairs**: 7,436 (authentic image-mask pairs)  
**Resolution**: 550 × 688 px (RGB image + uint8 class mask [0..24])  

| Split | Sequences | Images |
|---|---|---|
| Train | park-2, trail, trail-3, trail-4, trail-6, trail-9, trail-10, trail-11, trail-12, trail-14, trail-15, village | 4,779 |
| Validation | park-8, trail-5 | 733 |
| Test | creek, park-1, trail-7, trail-13 | 1,924 |

**Rule**: Test sequences are never seen during training or hyperparameter tuning.

---

## Model Specification

**Architecture**: LRASPP (Lite Reduced ASPP) with MobileNetV3-Large backbone (torchvision)  
**Input Size**: 384 × 288 px (resized from 688 × 550)  
**Output**: 25-class logit map + softmax probability (confidence)  
**Training**: Cross-entropy loss, Adam optimizer, sequence-based split  
**Checkpoint Verification**: SHA256 cryptographic integrity check on load  

---

## Deliverables

1. `src/` — Python backend: dataset, baseline, models, navigation, API modules
2. `frontend/` — Next.js 16 web dashboard
3. `tests/` — pytest unit and integration test suite (≥ 20 tests)
4. `outputs/` — Evaluation metrics JSON files (not committed if large)
5. `manifests/` — Portable dataset split manifest (CSV)
6. `README.md` — System documentation with accurate benchmark results
7. `PROJECT_REQUIREMENTS.md` — This document
8. `PROJECT_STATUS.md` — Verified current status
