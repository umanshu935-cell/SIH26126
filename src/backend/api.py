"""FastAPI Backend REST API for SIH26126 Autonomous Navigation System.

Production-grade, secure, portable backend providing:
- Health and hardware status with cryptographic model weight verification
- Authentic RUGD sample inspection with path-traversal protection
- Real-time image inference generating 6 visual telemetry layers
- SQLite-backed asynchronous video job tracking (in-container; ephemeral on Render Free restarts)
- Structured apples-to-apples binary traversability & 25-class benchmark reports
- Decoupled 4-tier traversability policies
"""

import base64
import json
import os
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import pandas as pd
import psutil
from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from src.backend.job_store import JobStore
from src.config import (
    ALLOWED_IMAGE_EXTENSIONS,
    ALLOWED_VIDEO_EXTENSIONS,
    BASELINE_METRICS_PATH,
    CORS_ORIGINS,
    DATASET_CONFIG_PATH,
    DATASET_DIR,
    JOBS_DIR,
    MAX_IMAGE_SIZE_MB,
    MAX_VIDEO_SIZE_MB,
    MODEL_CHECKPOINT_PATH,
    MODEL_EXPECTED_SHA256,
    MODEL_METRICS_PATH,
    MODEL_VAL_METRICS_PATH,
    OUTPUTS_DIR,
    PROCESSED_MANIFEST_PATH,
    PROJECT_ROOT,
    SAMPLES_DIR,
    SAMPLES_MANIFEST_PATH,
    SPLIT_MANIFEST_PATH,
    UPLOADS_DIR,
)
from src.dataset.rugd_dataset import (
    NUM_CLASSES,
    RUGD_CLASSES,
    RUGD_COLOR_MAP,
    mask_to_color,
)
from src.models.segmentation_module import SegmentationInference
from src.navigation.navigation_engine import NavigationEngine, NavigationState
from src.navigation.traversability import TraversabilityPolicy, TraversabilityTier
from src.navigation.video_pipeline import VideoNavigationPipeline, render_navigation_hud

# Initialize FastAPI App
app = FastAPI(
    title="SIH26126 Vision Autonomous Navigation API",
    version="2.0.0",
    description="RGB Vision-Based Autonomous Navigation & Semantic Segmentation System for Rural & Unstructured Terrains.",
)

# Configurable CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount ONLY public job artifacts directory (never expose models, DBs, or raw outputs)
app.mount("/static/jobs", StaticFiles(directory=str(JOBS_DIR)), name="static_jobs")

# Global Inference, Job Store, and Free-Tier Concurrency Guards
inferencer: Optional[SegmentationInference] = None
traversability_policy = TraversabilityPolicy()
job_store = JobStore()
thread_pool = ThreadPoolExecutor(max_workers=1)
_video_job_lock = threading.Lock()
_video_job_active: bool = False


@app.on_event("startup")
def startup_event():
    """Initializes vision inferencer and cryptographically verifies trained weights."""
    global inferencer
    print("[API Startup] Initializing Vision & Navigation engines...")

    try:
        inferencer = SegmentationInference(
            model_path=MODEL_CHECKPOINT_PATH,
            architecture="lraspp",
            require_trained_weights=True,
        )
        print(f"[API Startup] Trained model verified and loaded from: {MODEL_CHECKPOINT_PATH}")
    except Exception as e:
        print(f"[API Startup] WARNING: Trained weights could not be loaded: {e}")
        inferencer = None

    print("[API Startup] Ready to serve navigation requests.")


def _get_allowed_sample_paths() -> set[Path]:
    """Loads resolved image paths explicitly approved in bundled samples or RUGD manifests."""
    allowed: set[Path] = set()

    # 1. Bundled authentic sample images
    if SAMPLES_MANIFEST_PATH.exists():
        try:
            with open(SAMPLES_MANIFEST_PATH, "r", encoding="utf-8") as f:
                items = json.load(f)
            for item in items:
                fn = item.get("filename")
                if fn:
                    allowed.add((SAMPLES_DIR / fn).resolve())
        except Exception as e:
            print(f"[Sample Security] Failed reading bundled samples manifest: {e}")

    # 2. Host datasets split and processed manifests (if present locally)
    for manifest_path in (PROCESSED_MANIFEST_PATH, SPLIT_MANIFEST_PATH):
        if manifest_path.exists():
            try:
                df = pd.read_csv(manifest_path, usecols=["image_path"])
                for raw_path in df["image_path"].dropna().astype(str):
                    allowed.add(Path(raw_path).resolve())
            except Exception as e:
                print(f"[Sample Security] Failed reading manifest {manifest_path}: {e}")
    return allowed


def encode_image_base64(bgr_img: np.ndarray, format: str = ".jpg") -> str:
    """Encodes a BGR image array into a base64 data URI."""
    success, buffer = cv2.imencode(format, bgr_img)
    if not success:
        return ""
    b64_str = base64.b64encode(buffer).decode("utf-8")
    mime = "image/jpeg" if format.lower() in [".jpg", ".jpeg"] else "image/png"
    return f"data:{mime};base64,{b64_str}"


# ----------------- API ENDPOINTS ----------------- #


@app.get("/api/v1/health")
def get_health(response: Response):
    """Returns system health, hardware statistics, and cryptographic model integrity."""
    vm = psutil.virtual_memory()

    is_model_available = inferencer is not None and inferencer.checkpoint_metadata is not None

    model_info: Dict[str, Any] = {
        "architecture": "LRASPP MobileNetV3-Large",
        "num_classes": NUM_CLASSES,
        "weights_loaded": is_model_available,
        "weights_path": str(MODEL_CHECKPOINT_PATH),
    }

    if is_model_available and inferencer.checkpoint_metadata:
        model_info["sha256"] = inferencer.checkpoint_metadata.get("sha256")
        model_info["integrity_verified"] = inferencer.checkpoint_metadata.get("integrity_verified", True)
        model_info["epoch"] = inferencer.checkpoint_metadata.get("epoch")
        model_info["val_miou"] = inferencer.checkpoint_metadata.get("val_miou")
        model_info["size_mb"] = inferencer.checkpoint_metadata.get("size_mb")
        response.status_code = status.HTTP_200_OK
        system_status = "online"
    else:
        model_info["sha256"] = None
        model_info["integrity_verified"] = False
        model_info["error"] = "Trained model checkpoint unavailable or failed integrity check."
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        system_status = "degraded"

    return {
        "status": system_status,
        "timestamp": time.time(),
        "service": "SIH26126 RGB Navigation System",
        "hardware": {
            "cpu_cores": os.cpu_count(),
            "cpu_usage_percent": psutil.cpu_percent(),
            "ram_total_gb": round(vm.total / (1024**3), 2),
            "ram_available_gb": round(vm.available / (1024**3), 2),
            "ram_usage_percent": vm.percent,
        },
        "model": model_info,
    }


@app.get("/api/v1/samples")
def get_sample_images():
    """Returns a curated list of authentic RUGD test and validation images with security validation."""
    # 1. First priority: Bundled authentic sample images (guaranteed in container and local deployment)
    if SAMPLES_MANIFEST_PATH.exists():
        try:
            with open(SAMPLES_MANIFEST_PATH, "r", encoding="utf-8") as f:
                items = json.load(f)
            samples = []
            for item in items:
                img_p = (SAMPLES_DIR / item["filename"]).resolve()
                if img_p.is_file():
                    samples.append({
                        "sample_id": item["sample_id"],
                        "sequence": item["sequence"],
                        "split": item["split"],
                        "image_path": str(img_p),
                        "description": item["description"],
                    })
            if samples:
                return {"samples": samples}
        except Exception as e:
            print(f"[Samples API] Error loading bundled samples manifest: {e}")

    # 2. Fallback to host processed manifest if available
    if PROCESSED_MANIFEST_PATH.exists():
        try:
            df = pd.read_csv(PROCESSED_MANIFEST_PATH)
            samples = []
            for seq in ["creek", "park-1", "trail-7", "trail-13", "park-8", "trail-5"]:
                seq_df = df[df["sequence"] == seq]
                if len(seq_df) > 0:
                    row = seq_df.iloc[len(seq_df) // 2]
                    raw_path = str(row["image_path"])
                    if Path(raw_path).exists():
                        samples.append({
                            "sample_id": f"{seq}_{Path(raw_path).stem}",
                            "sequence": str(row["sequence"]),
                            "split": str(row["split"]),
                            "image_path": raw_path,
                            "description": f"Authentic RUGD {row['sequence']} sequence ({row['split']} split)",
                        })
            if samples:
                return {"samples": samples}
        except Exception as e:
            return {"samples": [], "error": str(e)}

    # 3. Fallback to dataset config metadata
    if DATASET_CONFIG_PATH.exists():
        with open(DATASET_CONFIG_PATH, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        return {
            "samples": [],
            "dataset_config": cfg.get("provenance", {}),
            "notice": "Manifest not found on current host; upload image or configure RUGD_PROCESSED_ROOT.",
        }

    return {"samples": []}


@app.post("/api/v1/jobs/image")
async def process_image_job(
    file: Optional[UploadFile] = File(None),
    sample_path: Optional[str] = Form(None),
):
    """Processes an authentic image and returns 6 visual telemetry layers and navigation directives."""
    global inferencer
    if inferencer is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Trained AI model is unavailable or failed integrity verification.",
        )

    # Fresh NavigationEngine per still image so requests never inherit prior temporal smoothing
    request_nav_engine = NavigationEngine()

    img_bgr: Optional[np.ndarray] = None
    source_name = "unknown"

    # 1. Process uploaded file
    if file is not None and file.filename:
        ext = Path(file.filename).suffix.lower()
        if ext not in ALLOWED_IMAGE_EXTENSIONS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported image extension '{ext}'. Allowed: {sorted(list(ALLOWED_IMAGE_EXTENSIONS))}",
            )

        # Stream upload in chunks and enforce size limit before full buffering
        max_bytes = MAX_IMAGE_SIZE_MB * 1024 * 1024
        chunks: List[bytes] = []
        total_bytes = 0
        while chunk := await file.read(256 * 1024):
            total_bytes += len(chunk)
            if total_bytes > max_bytes:
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail=f"Image size exceeds maximum allowed limit of {MAX_IMAGE_SIZE_MB} MB.",
                )
            chunks.append(chunk)

        contents = b"".join(chunks)
        nparr = np.frombuffer(contents, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        source_name = Path(file.filename).name

    # 2. Process curated sample image with manifest whitelist & path security check
    elif sample_path:
        if ".." in Path(sample_path).parts:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access denied: path traversal is not permitted.",
            )
        p = Path(sample_path).resolve()
        allowed_paths = _get_allowed_sample_paths()
        if p not in allowed_paths:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access denied: sample_path is not in the approved RUGD manifest.",
            )
        if not p.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Sample image not found on server filesystem.",
            )
        img_bgr = cv2.imread(str(p))
        source_name = p.name

    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide an uploaded image file or a valid sample_path.",
        )

    if img_bgr is None or img_bgr.size == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Could not decode image content. Verify image is not corrupted.",
        )

    # 3. Neural Network Semantic Inference (thread-safe via inferencer._predict_lock)
    t0 = time.perf_counter()
    pred_mask, conf_map = await run_in_threadpool(inferencer.predict, img_bgr, (288, 384))
    seg_time_ms = (time.perf_counter() - t0) * 1000.0

    # 4. Navigation & Ray-Casting Engine (stateless per still image)
    t1 = time.perf_counter()
    nav_result = request_nav_engine.process_frame(pred_mask, confidence_map=conf_map)
    nav_time_ms = (time.perf_counter() - t1) * 1000.0

    total_latency_ms = seg_time_ms + nav_time_ms
    fps = 1000.0 / total_latency_ms if total_latency_ms > 0 else 0.0

    # 5. Visual Telemetry Layer Generation
    color_mask_rgb = mask_to_color(pred_mask)
    color_mask_bgr = cv2.cvtColor(color_mask_rgb, cv2.COLOR_RGB2BGR)
    seg_overlay = cv2.addWeighted(img_bgr, 0.55, color_mask_bgr, 0.45, 0)

    trav_bgr = cv2.cvtColor(nav_result["traversability_rgb"], cv2.COLOR_RGB2BGR)

    obs_overlay = img_bgr.copy()
    obs_overlay[nav_result["obstacle_binary"] > 0] = (0, 0, 240)
    obs_blended = cv2.addWeighted(img_bgr, 0.60, obs_overlay, 0.40, 0)

    hud_overlay = render_navigation_hud(
        img_bgr, nav_result, latency_ms=total_latency_ms, fps=fps
    )

    # 6. Class Distribution Statistics
    unique_ids, counts = np.unique(pred_mask, return_counts=True)
    total_px = pred_mask.size
    class_dist = [
        {
            "class_id": int(cid),
            "class_name": RUGD_CLASSES[cid],
            "pixel_count": int(cnt),
            "percentage": round(float(cnt / total_px * 100), 2),
            "color_rgb": list(RUGD_COLOR_MAP[cid]),
        }
        for cid, cnt in zip(unique_ids, counts)
    ]
    class_dist.sort(key=lambda x: x["pixel_count"], reverse=True)

    return {
        "status": "success",
        "source": source_name,
        "image_dimensions": [img_bgr.shape[0], img_bgr.shape[1]],
        "latency_ms": round(total_latency_ms, 2),
        "fps": round(fps, 1),
        "resolution": {"width": img_bgr.shape[1], "height": img_bgr.shape[0]},
        "performance": {
            "segmentation_latency_ms": round(seg_time_ms, 2),
            "navigation_latency_ms": round(nav_time_ms, 2),
            "total_latency_ms": round(total_latency_ms, 2),
            "fps": round(fps, 1),
        },
        "navigation": {
            "state": nav_result["navigation_state"].value if hasattr(nav_result["navigation_state"], "value") else str(nav_result["navigation_state"]),
            "status_reason": nav_result["status_reason"],
            "heading_degrees": nav_result["heading_degrees"],
            "steering_heading_degrees": nav_result["heading_degrees"],
            "turn_direction": nav_result["turn_direction"],
            "target_direction": nav_result["turn_direction"],
            "waypoints": nav_result["waypoints"],
            "corridor_area_pixels": nav_result.get("corridor_area_pixels", 0),
            "min_corridor_width_px": nav_result.get("min_width_pixels", 0),
            "corridor_width_px": nav_result.get("min_width_pixels", 0),
            "bottleneck_width_px": nav_result.get("min_width_pixels", 0),
            "forward_clearance_px": nav_result.get("corridor_area_pixels", 0),
            "mean_confidence": float(nav_result.get("mean_confidence", 0.0)),
            "detected_obstacles": nav_result["detected_obstacles"],
        },
        "class_distribution": class_dist,
        "visuals": {
            "original_image": encode_image_base64(img_bgr, ".jpg"),
            "segmentation_mask": encode_image_base64(color_mask_bgr, ".png"),
            "segmentation_overlay": encode_image_base64(seg_overlay, ".jpg"),
            "traversability_map": encode_image_base64(trav_bgr, ".png"),
            "obstacle_map": encode_image_base64(obs_blended, ".jpg"),
            "hud_overlay": encode_image_base64(hud_overlay, ".jpg"),
        },
    }


def _release_video_slot() -> None:
    """Releases the single-job concurrency guard after video processing ends or fails to enqueue."""
    global _video_job_active
    with _video_job_lock:
        _video_job_active = False


def _run_video_job(
    job_id: str,
    in_path: str,
    out_vid_path: str,
    out_log_path: str,
    max_frames: Optional[int],
):
    """Background execution worker for video inference with SQLite progress updates."""
    try:
        if inferencer is None:
            raise RuntimeError("Trained AI model inferencer is unavailable.")
        # Re-use global inferencer to eliminate duplicate model weights in memory
        pipeline = VideoNavigationPipeline(inferencer=inferencer)

        def progress_cb(cur: int, total: int, fps: float):
            job_store.update_progress(job_id, cur, total, fps, status="processing")

        result = pipeline.process_video_file(
            in_path,
            out_vid_path,
            out_log_path,
            target_size=(288, 384),
            max_frames=max_frames,
            progress_callback=progress_cb,
        )

        job_store.mark_completed(
            job_id=job_id,
            video_url=f"/static/jobs/{job_id}/annotated_video.mp4",
            log_url=f"/static/jobs/{job_id}/navigation_log.csv",
            result_summary=result,
        )

    except Exception as e:
        job_store.mark_failed(job_id, str(e))
    finally:
        _release_video_slot()


@app.post("/api/v1/jobs/video")
async def create_video_job(
    file: UploadFile = File(...),
    max_frames: Optional[int] = Form(100),
):
    """Submits an authentic video file for asynchronous background navigation processing."""
    global _video_job_active

    if inferencer is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Trained AI model weights are unavailable or failed integrity check.",
        )

    resolved_max_frames = 100 if max_frames is None else max_frames
    if resolved_max_frames < 1 or resolved_max_frames > 100:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="max_frames must be between 1 and 100 on the Free deployment tier.",
        )

    if not file or not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="A genuine outdoor video file (.mp4, .avi, .mov) is required for video analysis.",
        )

    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported video format '{ext}'. Allowed: {sorted(list(ALLOWED_VIDEO_EXTENSIONS))}",
        )

    with _video_job_lock:
        if _video_job_active:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Another video job is already active on this free-tier instance. Please wait for completion before submitting another.",
            )
        _video_job_active = True

    submitted = False
    try:
        job_id = str(uuid.uuid4())
        job_dir = JOBS_DIR / job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        clean_filename = Path(file.filename).name
        in_video_path = job_dir / f"input_{clean_filename}"

        # Stream upload to disk with size validation
        total_bytes = 0
        max_bytes = MAX_VIDEO_SIZE_MB * 1024 * 1024
        oversize = False
        with open(in_video_path, "wb") as f_out:
            while chunk := await file.read(1024 * 1024):
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    oversize = True
                    break
                f_out.write(chunk)

        if oversize:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"Video size exceeds limit of {MAX_VIDEO_SIZE_MB} MB.",
            )

        out_video_path = job_dir / "annotated_video.mp4"
        out_log_path = job_dir / "navigation_log.csv"

        # Register in SQLite JobStore (ephemeral across Render Free container restarts)
        job_store.create_job(
            job_id=job_id,
            job_type="video_navigation",
            total_frames=resolved_max_frames,
            metadata={"filename": clean_filename, "size_bytes": total_bytes},
        )

        # Submit worker to single-worker background thread pool
        thread_pool.submit(
            _run_video_job,
            job_id,
            str(in_video_path),
            str(out_video_path),
            str(out_log_path),
            resolved_max_frames,
        )
        submitted = True
    finally:
        if not submitted:
            _release_video_slot()

    return {
        "job_id": job_id,
        "status": "processing",
        "message": "Video job started. Poll /api/v1/jobs/{job_id} for progress.",
    }


@app.get("/api/v1/jobs/{job_id}")
def get_job_status(job_id: str):
    """Returns job status, progress coordinates, and downloadable asset URLs."""
    job = job_store.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job ID '{job_id}' not found.")
    return job


@app.get("/api/v1/benchmark/summary")
def get_benchmark_summary():
    """Returns apples-to-apples binary traversability benchmark (val split) and 25-class test metrics."""
    baseline_path = BASELINE_METRICS_PATH
    val_model_path = MODEL_VAL_METRICS_PATH
    model_path = MODEL_METRICS_PATH

    baseline_data: Optional[Dict] = None
    val_model_data: Optional[Dict] = None
    model_data: Optional[Dict] = None

    if baseline_path.exists():
        try:
            with open(baseline_path, "r", encoding="utf-8") as f:
                baseline_data = json.load(f)
        except Exception as e:
            print(f"[Benchmark API] Failed to load baseline metrics: {e}")

    if val_model_path.exists():
        try:
            with open(val_model_path, "r", encoding="utf-8") as f:
                val_model_data = json.load(f)
        except Exception as e:
            print(f"[Benchmark API] Failed to load validation AI binary metrics: {e}")

    if model_path.exists():
        try:
            with open(model_path, "r", encoding="utf-8") as f:
                model_data = json.load(f)
        except Exception as e:
            print(f"[Benchmark API] Failed to load model metrics: {e}")

    # Structured response with clear task and split separation
    response: Dict[str, Any] = {
        "status": "available" if (baseline_data and val_model_data and model_data) else "partial",
        "timestamp": time.time(),
        "evaluation_provenance": "Evaluated on authentic RUGD rural dataset sequences preserving official split boundaries.",
    }

    if baseline_data:
        response["baseline_hsv"] = {
            "task": "Binary Traversable Ground (Dirt, Asphalt, Concrete)",
            "split": f"validation ({baseline_data.get('samples_evaluated', 0)} images)",
            "samples_evaluated": baseline_data.get("samples_evaluated"),
            "iou": baseline_data.get("iou"),
            "precision": baseline_data.get("precision"),
            "recall": baseline_data.get("recall"),
            "f1_score": baseline_data.get("f1_score"),
            "latency_ms": baseline_data.get("mean_latency_ms"),
            "fps": baseline_data.get("fps"),
        }

    if baseline_data or val_model_data:
        ai_bin = (val_model_data or {}).get("binary_traversability", {})
        response["binary_traversability_comparison"] = {
            "task": "Binary Traversable Ground (Dirt, Asphalt, Concrete)",
            "split": "validation (733 images)",
            "baseline_samples": baseline_data.get("samples_evaluated") if baseline_data else None,
            "ai_samples": val_model_data.get("samples_evaluated") if val_model_data else None,
            "baseline_iou": baseline_data.get("iou") if baseline_data else None,
            "ai_traversability_iou": ai_bin.get("iou"),
            "baseline_precision": baseline_data.get("precision") if baseline_data else None,
            "ai_traversability_precision": ai_bin.get("precision"),
            "baseline_recall": baseline_data.get("recall") if baseline_data else None,
            "ai_traversability_recall": ai_bin.get("recall"),
            "baseline_f1": baseline_data.get("f1_score") if baseline_data else None,
            "ai_traversability_f1": ai_bin.get("f1_score"),
            "ai_latency_ms": val_model_data.get("mean_inference_latency_ms") if val_model_data else None,
            "ai_fps": val_model_data.get("fps") if val_model_data else None,
        }

    if model_data:
        response["ai_segmentation"] = {
            "task": "25-Class Semantic Segmentation (LRASPP MobileNetV3)",
            "split": f"test ({model_data.get('samples_evaluated', 0)} images from creek, park-1, trail-7, trail-13)",
            "samples_evaluated": model_data.get("samples_evaluated"),
            "pixel_accuracy": model_data.get("overall_pixel_accuracy"),
            "mean_iou": model_data.get("mean_iou"),
            "macro_precision": model_data.get("macro_precision"),
            "macro_recall": model_data.get("macro_recall"),
            "macro_f1": model_data.get("macro_f1"),
            "latency_ms": model_data.get("mean_inference_latency_ms"),
            "fps": model_data.get("fps"),
        }
        response["per_class_metrics"] = model_data.get("per_class_metrics", [])

    return response


@app.get("/api/v1/traversability/policy")
def get_traversability_policy():
    """Returns the operational 4-tier cost mapping for all 25 RUGD categories."""
    tiers_info = [
        {"tier": TraversabilityTier.TRAVERSABLE.value, "cost": 0.0, "description": "Safe navigable terrain"},
        {"tier": TraversabilityTier.CONDITIONAL.value, "cost": 0.4, "description": "Traversable with caution/speed penalty"},
        {"tier": TraversabilityTier.OBSTACLE.value, "cost": 1.0, "description": "Impassable obstacle / hazard"},
        {"tier": TraversabilityTier.IGNORED.value, "cost": 1.0, "description": "Non-terrain / void"},
    ]

    assignments = [
        {
            "class_id": cid,
            "class_name": RUGD_CLASSES[cid],
            "tier": traversability_policy.class_tiers.get(cid, TraversabilityTier.OBSTACLE).value,
            "cost": traversability_policy.tier_costs.get(
                traversability_policy.class_tiers.get(cid, TraversabilityTier.OBSTACLE), 1.0
            ),
            "color_rgb": list(RUGD_COLOR_MAP[cid]),
        }
        for cid in range(NUM_CLASSES)
    ]

    return {
        "policy_name": "4-Tier Outdoor Rural Traversability Policy",
        "tiers": tiers_info,
        "class_assignments": assignments,
    }
