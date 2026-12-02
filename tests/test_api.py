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
    """Verify /health returns system status and hardware stats when model is healthy."""
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "online"
    assert "hardware" in data
    assert "cpu_cores" in data["hardware"]
    assert "model" in data
    assert data["model"]["weights_loaded"] is True


def test_api_health_degraded_when_model_unavailable(monkeypatch):
    """Verify /health returns HTTP 503 and degraded status when trained model weights are missing or failed."""
    import src.backend.api as api_mod

    monkeypatch.setattr(api_mod, "inferencer", None)
    response = client.get("/api/v1/health")
    assert response.status_code == 503
    data = response.json()
    assert data["status"] == "degraded"
    assert data["model"]["weights_loaded"] is False
    assert "error" in data["model"]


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


@pytest.mark.parametrize("bad_frames", [0, -1, -50, 101, 150])
def test_api_video_job_invalid_frame_bounds(tmp_path, bad_frames):
    """Verify max_frames outside [1, 100] (zero, negative, >100) is rejected with HTTP 400."""
    import src.backend.api as api_mod

    dummy_vid = tmp_path / "dummy.mp4"
    dummy_vid.write_bytes(b"\x00" * 1024)
    with open(dummy_vid, "rb") as f:
        response = client.post(
            "/api/v1/jobs/video",
            files={"file": ("dummy.mp4", f, "video/mp4")},
            data={"max_frames": bad_frames},
        )
    assert response.status_code == 400
    assert "between 1 and 100" in response.json()["detail"]
    assert api_mod._video_job_active is False


@pytest.mark.parametrize("submitted_frames,expected_frames", [(None, 100), (100, 100)])
def test_api_video_job_accepts_default_and_100_frames(monkeypatch, tmp_path, submitted_frames, expected_frames):
    """Verify omitted max_frames defaults to 100 and max_frames=100 is accepted cleanly."""
    import src.backend.api as api_mod

    recorded = {}

    class DummyPool:
        def submit(self, fn, job_id, in_path, out_vid, out_log, max_frames):
            recorded["job_id"] = job_id
            recorded["max_frames"] = max_frames
            api_mod._release_video_slot()

    monkeypatch.setattr(api_mod, "thread_pool", DummyPool())
    dummy_vid = tmp_path / "clip.mp4"
    dummy_vid.write_bytes(b"\x00" * 1024)

    form_data = {} if submitted_frames is None else {"max_frames": submitted_frames}
    with open(dummy_vid, "rb") as f:
        response = client.post(
            "/api/v1/jobs/video",
            files={"file": ("clip.mp4", f, "video/mp4")},
            data=form_data,
        )

    assert response.status_code == 200
    assert recorded["max_frames"] == expected_frames
    job = api_mod.job_store.get_job(recorded["job_id"])
    assert job is not None
    assert job["total_frames"] == expected_frames
    assert api_mod._video_job_active is False


def test_api_video_job_busy_returns_429(monkeypatch, tmp_path):
    """Verify concurrent video job submission is rejected with HTTP 429 while a job is active."""
    import src.backend.api as api_mod

    dummy_vid = tmp_path / "busy.mp4"
    dummy_vid.write_bytes(b"\x00" * 1024)

    with api_mod._video_job_lock:
        api_mod._video_job_active = True
    try:
        with open(dummy_vid, "rb") as f:
            response = client.post(
                "/api/v1/jobs/video",
                files={"file": ("busy.mp4", f, "video/mp4")},
                data={"max_frames": 100},
            )
        assert response.status_code == 429
        assert "already active" in response.json()["detail"]
    finally:
        api_mod._release_video_slot()


def test_api_video_job_releases_slot_on_oversize_413(monkeypatch, tmp_path):
    """Verify video concurrency slot is released if streaming upload exceeds MAX_VIDEO_SIZE_MB."""
    import io
    import src.backend.api as api_mod

    monkeypatch.setattr(api_mod, "MAX_VIDEO_SIZE_MB", 1)
    oversized = io.BytesIO(b"0" * (1536 * 1024))
    response = client.post(
        "/api/v1/jobs/video",
        files={"file": ("huge.mp4", oversized, "video/mp4")},
        data={"max_frames": 50},
    )
    assert response.status_code == 413
    assert api_mod._video_job_active is False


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


def test_api_startup_fails_gracefully_when_weights_missing(monkeypatch, tmp_path):
    """Verify failed model initialization sets inferencer=None and reports HTTP 503 degraded status."""
    import src.backend.api as api_mod
    import src.models.model_loader as loader_mod

    orig_inferencer = api_mod.inferencer
    missing_ckpt = tmp_path / "missing_best_model.pt"
    monkeypatch.setattr(api_mod, "MODEL_CHECKPOINT_PATH", missing_ckpt)
    monkeypatch.setattr(loader_mod, "MODEL_WEIGHTS_URL", "")

    try:
        startup_event()
        assert api_mod.inferencer is None

        health_resp = client.get("/api/v1/health")
        assert health_resp.status_code == 503
        health_data = health_resp.json()
        assert health_data["status"] == "degraded"
        assert health_data["model"]["weights_loaded"] is False

        img_resp = client.post("/api/v1/jobs/image", data={"sample_path": "unused"})
        assert img_resp.status_code == 503
    finally:
        api_mod.inferencer = orig_inferencer


def test_api_samples_bundled_fallback_without_host_dataset(monkeypatch, tmp_path):
    """Verify /api/v1/samples serves the 6 bundled authentic images even when host dataset manifests are absent."""
    import src.backend.api as api_mod

    monkeypatch.setattr(api_mod, "PROCESSED_MANIFEST_PATH", tmp_path / "missing_processed.csv")
    monkeypatch.setattr(api_mod, "SPLIT_MANIFEST_PATH", tmp_path / "missing_split.csv")

    resp = client.get("/api/v1/samples")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["samples"]) == 6
    sample_path = data["samples"][0]["image_path"]

    infer_resp = client.post("/api/v1/jobs/image", data={"sample_path": sample_path})
    assert infer_resp.status_code == 200
    assert infer_resp.json()["status"] == "success"


def test_video_pipeline_reuses_inferencer_and_single_worker():
    """Verify free-tier video guard restricts workers to 1 and reuses existing inferencer without duplicate load."""
    import src.backend.api as api_mod
    from src.navigation.video_pipeline import VideoNavigationPipeline

    assert api_mod.thread_pool._max_workers == 1
    assert api_mod.inferencer is not None
    assert hasattr(api_mod.inferencer, "_predict_lock")
    pipeline = VideoNavigationPipeline(inferencer=api_mod.inferencer)
    assert pipeline.inferencer is api_mod.inferencer


def test_api_image_requests_do_not_bleed_temporal_state():
    """Verify independent still-image calls do not inherit prior waypoints or heading smoothing."""
    samples = client.get("/api/v1/samples").json()["samples"]
    assert len(samples) >= 3

    sample_a = samples[0]["image_path"]
    sample_b = samples[1]["image_path"]
    sample_c = samples[2]["image_path"]

    # Sequence 1: A -> B
    resp_a = client.post("/api/v1/jobs/image", data={"sample_path": sample_a})
    assert resp_a.status_code == 200
    resp_b_after_a = client.post("/api/v1/jobs/image", data={"sample_path": sample_b})
    assert resp_b_after_a.status_code == 200

    # Sequence 2: C -> B
    resp_c = client.post("/api/v1/jobs/image", data={"sample_path": sample_c})
    assert resp_c.status_code == 200
    resp_b_after_c = client.post("/api/v1/jobs/image", data={"sample_path": sample_b})
    assert resp_b_after_c.status_code == 200

    nav_1 = resp_b_after_a.json()["navigation"]
    nav_2 = resp_b_after_c.json()["navigation"]
    assert nav_1["steering_heading_degrees"] == nav_2["steering_heading_degrees"]
    assert nav_1["waypoints"] == nav_2["waypoints"]
    assert nav_1["state"] == nav_2["state"]


def test_shared_inferencer_concurrent_calls_threadsafe():
    """Verify shared inferencer handles concurrent calls via internal _predict_lock cleanly."""
    from concurrent.futures import ThreadPoolExecutor
    import cv2
    import src.backend.api as api_mod

    samples = client.get("/api/v1/samples").json()["samples"]
    img_bgr = cv2.imread(samples[0]["image_path"])
    assert img_bgr is not None and api_mod.inferencer is not None

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(api_mod.inferencer.predict, img_bgr, (288, 384))
        f2 = pool.submit(api_mod.inferencer.predict, img_bgr, (288, 384))
        mask1, conf1 = f1.result(timeout=30)
        mask2, conf2 = f2.result(timeout=30)

    assert (mask1 == mask2).all()
    assert conf1.shape == conf2.shape
