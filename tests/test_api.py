"""Integration tests for FastAPI Backend Endpoints."""

import pytest
from fastapi.testclient import TestClient

from src.backend.api import app, startup_event

client = TestClient(app)


@pytest.fixture(scope="module", autouse=True)
def setup_api():
    """Trigger startup event to initialize engines."""
    startup_event()


def test_api_health():
    """Verify /health returns system status and hardware stats."""
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "online"
    assert "hardware" in data
    assert "cpu_cores" in data["hardware"]
    assert "model" in data


def test_api_samples():
    """Verify /samples returns curated authentic RUGD test samples."""
    response = client.get("/api/v1/samples")
    assert response.status_code == 200
    data = response.json()
    assert "samples" in data
    assert len(data["samples"]) > 0
    assert "image_path" in data["samples"][0]


def test_api_benchmark_summary():
    """Verify /benchmark/summary returns both baseline and segmentation metrics."""
    response = client.get("/api/v1/benchmark/summary")
    assert response.status_code == 200
    data = response.json()
    assert "baseline_hsv" in data
    assert "ai_segmentation" in data
    assert "iou" in data["baseline_hsv"]
    assert "mean_iou" in data["ai_segmentation"]


def test_api_traversability_policy():
    """Verify /traversability/policy returns 4 tiers and 25 class mappings."""
    response = client.get("/api/v1/traversability/policy")
    assert response.status_code == 200
    data = response.json()
    assert len(data["tiers"]) == 4
    assert len(data["class_assignments"]) == 25


def test_api_process_image_job_sample():
    """Verify image inference on authentic sample path."""
    samples_resp = client.get("/api/v1/samples")
    sample_path = samples_resp.json()["samples"][0]["image_path"]

    response = client.post(
        "/api/v1/jobs/image",
        data={"sample_path": sample_path},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert "navigation" in data
    assert "state" in data["navigation"]
    assert "waypoints" in data["navigation"]
    assert "steering_heading_degrees" in data["navigation"]
    assert "visuals" in data
    assert "hud_overlay" in data["visuals"]
    assert "segmentation_mask" in data["visuals"]
    assert "traversability_map" in data["visuals"]
    assert len(data["class_distribution"]) > 0


def test_api_video_job_missing_file_fails():
    """Verify that submitting a video job without a file fails explicitly with 422 Unprocessable Entity."""
    response = client.post("/api/v1/jobs/video")
    # FastAPI returns 422 when required File(...) parameter is missing
    assert response.status_code in [400, 422]


def test_api_video_job_with_uploaded_file(tmp_path):
    """Verify submitting an authentic video file creates a persistent SQLite job."""
    import cv2
    import numpy as np

    # Create small test video file
    vid_file = tmp_path / "test_outdoor.mp4"
    writer = cv2.VideoWriter(
        str(vid_file), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120)
    )
    for _ in range(5):
        frame = np.full((120, 160, 3), 100, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    with open(vid_file, "rb") as f:
        response = client.post(
            "/api/v1/jobs/video",
            files={"file": ("test_outdoor.mp4", f, "video/mp4")},
            data={"max_frames": 5},
        )
    assert response.status_code == 200
    data = response.json()
    assert "job_id" in data
    assert data["status"] == "processing"

    # Verify persistent job retrieval
    job_id = data["job_id"]
    status_resp = client.get(f"/api/v1/jobs/{job_id}")
    assert status_resp.status_code == 200
    job_data = status_resp.json()
    assert job_data["job_id"] == job_id
    assert job_data["status"] in ["pending", "processing", "completed"]
