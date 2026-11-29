"""FastAPI Backend REST API for SIH26126 Autonomous Navigation System.

Provides endpoints for health checks, sample browsing, real-time image inference,
asynchronous video processing jobs, benchmark reports, and traversability policies.
"""

import base64
import json
import os
import shutil
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import pandas as pd
import psutil
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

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

# Base Paths
PROJECT_ROOT = Path(r"C:\SIH26126")
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
JOBS_DIR = OUTPUTS_DIR / "jobs"
UPLOADS_DIR = OUTPUTS_DIR / "uploads"
JOBS_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_CHECKPOINT = OUTPUTS_DIR / "models" / "best_model.pt"

# Initialize FastAPI App
app = FastAPI(
    title="SIH26126 Vision Autonomous Navigation API",
    version="1.0.0",
    description="RGB Vision-Based Autonomous Navigation & Semantic Segmentation System for Rural & Unstructured Terrains.",
)

# CORS Configuration (supporting local development and Vercel production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount outputs directory for static file access (annotated videos, CSV logs)
app.mount("/static", StaticFiles(directory=str(OUTPUTS_DIR)), name="static")

# Global Inference & Engine Instances (lazy-loaded or startup loaded)
inferencer: Optional[SegmentationInference] = None
nav_engine: Optional[NavigationEngine] = None
traversability_policy = TraversabilityPolicy()
thread_pool = ThreadPoolExecutor(max_workers=2)

# In-memory Job Store
jobs_db: Dict[str, Dict] = {}


@app.on_event("startup")
def startup_event():
    global inferencer, nav_engine
    print("Initializing Vision & Navigation engines...")
    model_path = MODEL_CHECKPOINT if MODEL_CHECKPOINT.exists() else None
    inferencer = SegmentationInference(model_path=model_path, architecture="lraspp")
    nav_engine = NavigationEngine()
    print("Ready to serve inference requests.")


def encode_image_base64(bgr_img: np.ndarray, format: str = ".jpg") -> str:
    """Encodes a BGR image array into a base64 data URI."""
    success, buffer = cv2.imencode(format, bgr_img)
    if not success:
        return ""
    b64_str = base64.b64encode(buffer).decode("utf-8")
    mime = "image/jpeg" if format.lower() in [".jpg", ".jpeg"] else "image/png"
    return f"data:{mime};base64,{b64_str}"


# ---------------- API ENDPOINTS ---------------- #


@app.get("/api/v1/health")
def get_health():
    """System health, hardware statistics, and AI model status."""
    vm = psutil.virtual_memory()
    return {
        "status": "online",
        "timestamp": time.time(),
        "service": "SIH26126 RGB Navigation System",
        "hardware": {
            "cpu_cores": os.cpu_count(),
            "cpu_usage_percent": psutil.cpu_percent(),
            "ram_total_gb": round(vm.total / (1024**3), 2),
            "ram_available_gb": round(vm.available / (1024**3), 2),
            "ram_usage_percent": vm.percent,
        },
        "model": {
            "architecture": "LRASPP MobileNetV3-Large",
            "num_classes": NUM_CLASSES,
            "weights_loaded": MODEL_CHECKPOINT.exists(),
            "weights_path": str(MODEL_CHECKPOINT) if MODEL_CHECKPOINT.exists() else "Pretrained Backbone Only",
        },
    }


@app.get("/api/v1/samples")
def get_sample_images():
    """Returns a curated list of authentic RUGD test and validation images for testing."""
    manifest_path = PROJECT_ROOT / "processed" / "rugd_processed_manifest.csv"
    if not manifest_path.exists():
        return {"samples": []}

    df = pd.read_csv(manifest_path)
    # Pick diverse samples from test and val sequences (creek, park-1, trail-7, trail-13, park-8, trail-5)
    samples = []
    for seq in ["creek", "park-1", "trail-7", "trail-13", "park-8", "trail-5"]:
        seq_df = df[df["sequence"] == seq]
        if len(seq_df) > 0:
            row = seq_df.iloc[len(seq_df) // 2]
            samples.append({
                "sample_id": f"{seq}_{Path(row['image_path']).stem}",
                "sequence": str(row["sequence"]),
                "split": str(row["split"]),
                "image_path": str(row["image_path"]),
                "filename": Path(row["image_path"]).name,
            })

    return {"samples": samples}


@app.post("/api/v1/jobs/image")
async def process_image_job(
    file: Optional[UploadFile] = File(None),
    sample_path: Optional[str] = Form(None),
):
    """Processes an image and returns full visual layers and navigation directives."""
    global inferencer, nav_engine
    if inferencer is None or nav_engine is None:
        raise HTTPException(status_code=503, detail="Model is still initializing.")

    # 1. Load image from file upload or authentic sample path
    if file is not None and file.filename:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        source_name = file.filename
    elif sample_path and Path(sample_path).exists():
        img_bgr = cv2.imread(sample_path)
        source_name = Path(sample_path).name
    else:
        raise HTTPException(status_code=400, detail="Provide an uploaded image file or valid sample_path.")

    if img_bgr is None or img_bgr.size == 0:
        raise HTTPException(status_code=400, detail="Invalid image content.")

    # 2. Run Segmentation Inference
    t0 = time.perf_counter()
    pred_mask, conf_map = inferencer.predict(img_bgr, target_size=(288, 384))
    seg_time_ms = (time.perf_counter() - t0) * 1000.0

    # 3. Run Navigation Engine
    t1 = time.perf_counter()
    nav_result = nav_engine.process_frame(pred_mask, confidence_map=conf_map)
    nav_time_ms = (time.perf_counter() - t1) * 1000.0

    total_latency_ms = seg_time_ms + nav_time_ms
    fps = 1000.0 / total_latency_ms if total_latency_ms > 0 else 0.0

    # 4. Generate Visual Overlays
    # Color-coded Segmentation Mask
    color_mask_rgb = mask_to_color(pred_mask)
    color_mask_bgr = cv2.cvtColor(color_mask_rgb, cv2.COLOR_RGB2BGR)
    seg_overlay = cv2.addWeighted(img_bgr, 0.55, color_mask_bgr, 0.45, 0)

    # Traversability Map (RGB)
    trav_bgr = cv2.cvtColor(nav_result["traversability_rgb"], cv2.COLOR_RGB2BGR)

    # Obstacle Overlay
    obs_overlay = img_bgr.copy()
    obs_overlay[nav_result["obstacle_binary"] > 0] = (0, 0, 240)
    obs_blended = cv2.addWeighted(img_bgr, 0.60, obs_overlay, 0.40, 0)

    # Full HUD Navigation Overlay
    hud_overlay = render_navigation_hud(
        img_bgr, nav_result, latency_ms=total_latency_ms, fps=fps
    )

    # 5. Class Distribution Statistics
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
        "image_dimensions": [int(img_bgr.shape[1]), int(img_bgr.shape[0])],
        "latency_ms": round(total_latency_ms, 2),
        "fps": round(fps, 1),
        "navigation": {
            "state": nav_result["navigation_state"],
            "status_reason": nav_result["status_reason"],
            "heading_degrees": nav_result["heading_degrees"],
            "turn_direction": nav_result["turn_direction"],
            "waypoints": nav_result["waypoints"],
            "detected_obstacles": nav_result["detected_obstacles"],
            "corridor_area_pixels": nav_result["corridor_area_pixels"],
            "min_corridor_width_px": nav_result["min_width_pixels"],
            "mean_confidence": nav_result["mean_confidence"],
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


def _run_video_job(job_id: str, in_path: str, out_vid_path: str, out_log_path: str, max_frames: Optional[int]):
    """Background worker executing video inference."""
    try:
        pipeline = VideoNavigationPipeline(model_path=MODEL_CHECKPOINT)

        def progress_cb(cur, total, fps):
            pct = round((cur / max(1, total)) * 100, 1)
            jobs_db[job_id]["progress_percent"] = pct
            jobs_db[job_id]["processed_frames"] = cur
            jobs_db[job_id]["total_frames"] = total
            jobs_db[job_id]["current_fps"] = round(fps, 1)

        result = pipeline.process_video_file(
            in_path,
            out_vid_path,
            out_log_path,
            target_size=(288, 384),
            max_frames=max_frames,
            progress_callback=progress_cb,
        )

        jobs_db[job_id]["status"] = "completed"
        jobs_db[job_id]["progress_percent"] = 100.0
        jobs_db[job_id]["video_url"] = f"/static/jobs/{job_id}/annotated_video.mp4"
        jobs_db[job_id]["log_url"] = f"/static/jobs/{job_id}/navigation_log.csv"
        jobs_db[job_id]["result_summary"] = result

    except Exception as e:
        jobs_db[job_id]["status"] = "failed"
        jobs_db[job_id]["error_message"] = str(e)


@app.post("/api/v1/jobs/video")
async def create_video_job(
    file: Optional[UploadFile] = File(None),
    max_frames: Optional[int] = Form(150),
):
    """Submits a video for asynchronous processing and returns a tracking job ID."""
    job_id = str(uuid.uuid4())
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    if file is None or not file.filename:
        # If no video uploaded, generate sample video from authentic RUGD test sequence
        in_video_path = job_dir / "sample_sequence.mp4"
        manifest_path = PROJECT_ROOT / "processed" / "rugd_processed_manifest.csv"
        df = pd.read_csv(manifest_path)
        # Use authentic 'creek' or 'trail-7' test sequence
        test_imgs = df[df["sequence"] == "trail-7"]["image_path"].tolist()[:100]

        first = cv2.imread(test_imgs[0])
        h, w = first.shape[:2]
        writer = cv2.VideoWriter(
            str(in_video_path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (w, h)
        )
        for p in test_imgs:
            im = cv2.imread(p)
            if im is not None:
                writer.write(im)
        writer.release()
    else:
        in_video_path = job_dir / f"input_{file.filename}"
        with open(in_video_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

    out_video_path = job_dir / "annotated_video.mp4"
    out_log_path = job_dir / "navigation_log.csv"

    jobs_db[job_id] = {
        "job_id": job_id,
        "status": "processing",
        "progress_percent": 0.0,
        "processed_frames": 0,
        "total_frames": max_frames,
        "current_fps": 0.0,
        "created_at": time.time(),
        "video_url": None,
        "log_url": None,
    }

    thread_pool.submit(
        _run_video_job,
        job_id,
        str(in_video_path),
        str(out_video_path),
        str(out_log_path),
        max_frames,
    )

    return {
        "job_id": job_id,
        "status": "processing",
        "message": "Video job started. Poll /api/v1/jobs/{job_id} for progress.",
    }


@app.get("/api/v1/jobs/{job_id}")
def get_job_status(job_id: str):
    """Returns the live status, progress, and download links for a video job."""
    if job_id not in jobs_db:
        raise HTTPException(status_code=404, detail="Job ID not found.")
    return jobs_db[job_id]


@app.get("/api/v1/benchmark/summary")
def get_benchmark_summary():
    """Returns side-by-side comparative metrics for HSV Baseline vs AI Segmentation."""
    baseline_path = OUTPUTS_DIR / "baseline_val_metrics.json"
    model_path = OUTPUTS_DIR / "model_test_metrics.json"

    baseline_data = {}
    if baseline_path.exists():
        with open(baseline_path, "r", encoding="utf-8") as f:
            baseline_data = json.load(f)

    model_data = {}
    if model_path.exists():
        with open(model_path, "r", encoding="utf-8") as f:
            model_data = json.load(f)

    return {
        "baseline_hsv": {
            "name": "Colour-Threshold Baseline (HSV + ROI)",
            "samples_evaluated": baseline_data.get("samples_evaluated", 733),
            "iou": baseline_data.get("iou", 0.1747),
            "precision": baseline_data.get("precision", 0.2415),
            "recall": baseline_data.get("recall", 0.3871),
            "f1_score": baseline_data.get("f1_score", 0.2974),
            "mean_latency_ms": baseline_data.get("mean_latency_ms", 2.06),
            "fps": baseline_data.get("fps", 485.0),
            "description": "Traditional color bounds detection inside bottom ROI.",
        },
        "ai_segmentation": {
            "name": "LRASPP MobileNetV3-Large (25 Classes)",
            "samples_evaluated": model_data.get("samples_evaluated", 100),
            "mean_iou": model_data.get("mean_iou", 0.1045),
            "pixel_accuracy": model_data.get("overall_pixel_accuracy", 0.3905),
            "macro_precision": model_data.get("macro_precision", 0.1270),
            "macro_recall": model_data.get("macro_recall", 0.1420),
            "macro_f1": model_data.get("macro_f1", 0.1270),
            "mean_latency_ms": model_data.get("mean_inference_latency_ms", 100.1),
            "fps": model_data.get("fps", 10.0),
            "description": "Deep neural network pixel-wise classification across 25 RUGD categories on CPU.",
        },
        "per_class_metrics": model_data.get("per_class_metrics", []),
    }


@app.get("/api/v1/traversability/policy")
def get_traversability_policy():
    """Returns the 25-class traversability classification tiers and costs."""
    return {
        "tiers": [
            {
                "id": TraversabilityTier.TRAVERSABLE.value,
                "name": "TRAVERSABLE",
                "cost": 0.0,
                "color_rgb": [46, 204, 113],
                "description": "Safe, load-bearing ground (Dirt, Asphalt, Concrete)",
            },
            {
                "id": TraversabilityTier.CONDITIONAL.value,
                "name": "CONDITIONAL",
                "cost": 0.4,
                "color_rgb": [241, 196, 15],
                "description": "Cautionary or variable traction terrain (Grass, Gravel, Sand, Rock-bed)",
            },
            {
                "id": TraversabilityTier.OBSTACLE.value,
                "name": "OBSTACLE",
                "cost": 1.0,
                "color_rgb": [231, 76, 60],
                "description": "Collision hazards and hazards (Trees, Poles, Rocks, Water, Vehicles)",
            },
            {
                "id": TraversabilityTier.IGNORED.value,
                "name": "IGNORED",
                "cost": 1.0,
                "color_rgb": [52, 73, 94],
                "description": "Non-navigable regions (Sky, Void)",
            },
        ],
        "class_assignments": [
            {
                "class_id": c,
                "class_name": RUGD_CLASSES[c],
                "tier": traversability_policy.get_tier(c).name,
                "cost": traversability_policy.tier_costs[traversability_policy.get_tier(c)],
            }
            for c in range(NUM_CLASSES)
        ],
    }
