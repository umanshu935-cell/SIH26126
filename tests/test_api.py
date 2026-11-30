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
    """Verify /benchmark/summary returns separated apples-to-apples binary and 25-class metrics."""
    response = client.get("/api/v1/benchmark/summary")
    assert response.status_code == 200
    data = response.json()
    assert "baseline_hsv" in data
    assert "ai_segmentation" in data
    assert "binary_traversability_comparison" in data
    assert "iou" in data["baseline_hsv"]
    assert "mean_iou" in data["ai_segmentation"]


def test_api_benchmark_consistency():
    """Verify apples-to-apples binary comparison uses the 733-image validation split and keeps test separate."""
    response = client.get("/api/v1/benchmark/summary")
    assert response.status_code == 200
    data = response.json()

    comp = data["binary_traversability_comparison"]
    assert "validation" in comp["split"]
    assert comp["baseline_samples"] == 733
    if comp["ai_samples"] is not None:
        assert comp["ai_samples"] == 733
        assert comp["ai_traversability_iou"] is not None
        assert comp["ai_traversability_f1"] is not None

    # 25-class segmentation must be reported on the isolated test split, separate from binary val
    assert "test" in data["ai_segmentation"]["split"]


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
    assert response.status_code in [400, 422]


def test_api_video_job_invalid_extension_rejected(tmp_path):
    """Verify non-video file extensions are rejected with HTTP 400."""
    bad_file = tmp_path / "not_a_video.txt"
    bad_file.write_text("plain text")
    with open(bad_file, "rb") as f:
        response = client.post(
            "/api/v1/jobs/video",
            files={"file": ("not_a_video.txt", f, "text/plain")},
            data={"max_frames": 5},
        )
    assert response.status_code == 400


def test_api_video_job_with_uploaded_file():
    """Verify submitting a genuine recorded video file creates a persistent SQLite job."""
    import os
    from pathlib import Path

    raw_path = os.environ.get("GENUINE_TEST_VIDEO_PATH", "").strip()
    if not raw_path or not Path(raw_path).is_file():
        pytest.skip(
            "No genuine recorded outdoor video fixture available "
            "(set GENUINE_TEST_VIDEO_PATH to run; synthetic video fixtures are prohibited)."
        )

    vid_file = Path(raw_path)
    with open(vid_file, "rb") as f:
        response = client.post(
            "/api/v1/jobs/video",
            files={"file": (vid_file.name, f, "video/mp4")},
            data={"max_frames": 5},
        )
    assert response.status_code == 200
    data = response.json()
    assert "job_id" in data
    assert data["status"] == "processing"

    job_id = data["job_id"]
    status_resp = client.get(f"/api/v1/jobs/{job_id}")
    assert status_resp.status_code == 200
    job_data = status_resp.json()
    assert job_data["job_id"] == job_id
    assert job_data["status"] in ["pending", "processing", "completed"]


def test_api_static_does_not_expose_models_or_db():
    """Verify /static never exposes model weights, SQLite DBs, or unrestricted output directories."""
    assert client.get("/static/models/best_model.pt").status_code == 404
    assert client.get("/static/jobs.db").status_code == 404
    assert client.get("/static/model_test_metrics.json").status_code == 404


def test_api_sample_path_traversal_rejected():
    """Verify directory traversal in sample_path is rejected with HTTP 403."""
    response = client.post(
        "/api/v1/jobs/image",
        data={"sample_path": "../../etc/passwd"},
    )
    assert response.status_code == 403


def test_api_sample_path_unlisted_rejected(tmp_path):
    """Verify arbitrary filesystem paths not in the approved RUGD manifest are rejected."""
    import cv2
    import numpy as np

    unlisted_img = tmp_path / "unlisted.png"
    cv2.imwrite(str(unlisted_img), np.zeros((32, 32, 3), dtype=np.uint8))

    response = client.post(
        "/api/v1/jobs/image",
        data={"sample_path": str(unlisted_img)},
    )
    assert response.status_code == 403


def test_api_image_upload_oversize_rejected(monkeypatch):
    """Verify streaming image upload rejects oversized payloads with HTTP 413."""
    import io
    import src.backend.api as api_mod

    # Temporarily set limit to 1 MB and send 1.5 MB payload
    monkeypatch.setattr(api_mod, "MAX_IMAGE_SIZE_MB", 1)
    oversized = io.BytesIO(b"0" * (1536 * 1024))
    response = client.post(
        "/api/v1/jobs/image",
        files={"file": ("huge.jpg", oversized, "image/jpeg")},
    )
    assert response.status_code == 413
