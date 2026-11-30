"""Integration test for asynchronous video processing with genuine recorded outdoor video.

No synthetic or generated video frames are permitted. If no genuine recorded
outdoor video fixture is available via GENUINE_TEST_VIDEO_PATH, the test is
explicitly skipped.
"""

import os
import time
from pathlib import Path

import pytest
import requests


def _get_genuine_video_path() -> Path:
    raw = os.environ.get("GENUINE_TEST_VIDEO_PATH", "").strip()
    if not raw:
        pytest.skip(
            "Skipped: GENUINE_TEST_VIDEO_PATH is not set. "
            "Synthetic video generation is prohibited; provide a genuine recorded outdoor video to run."
        )
    p = Path(raw)
    if not p.is_file():
        pytest.skip(f"Skipped: GENUINE_TEST_VIDEO_PATH does not exist at {p}.")
    return p


def test_video_job_lifecycle():
    vid_path = _get_genuine_video_path()

    print(f"Submitting genuine recorded video file: {vid_path.name} ({vid_path.stat().st_size} bytes)...")
    with open(vid_path, "rb") as f:
        res = requests.post(
            "http://127.0.0.1:8000/api/v1/jobs/video",
            files={"file": (vid_path.name, f, "video/mp4")},
            data={"max_frames": 30},
        )
    assert res.status_code == 200, f"Submission failed: {res.text}"
    job_id = res.json()["job_id"]
    print(f"Job created: {job_id}")

    completed = False
    for i in range(60):
        time.sleep(1)
        status_res = requests.get(f"http://127.0.0.1:8000/api/v1/jobs/{job_id}")
        assert status_res.status_code == 200
        data = status_res.json()
        print(
            f"[{i:02d}s] Status: {data['status']} | Progress: {data['progress_percent']}% | "
            f"Frames: {data['processed_frames']}/{data['total_frames']} | FPS: {data['current_fps']}"
        )

        if data["status"] == "completed":
            completed = True
            vid_get = requests.get(f"http://127.0.0.1:8000{data['video_url']}")
            assert vid_get.status_code == 200, f"Cannot download video: {vid_get.status_code}"
            assert len(vid_get.content) > 1000, "Downloaded video is too small"

            log_get = requests.get(f"http://127.0.0.1:8000{data['log_url']}")
            assert log_get.status_code == 200, f"Cannot download log: {log_get.status_code}"
            assert "frame_index,timestamp_sec" in log_get.text, "CSV header missing"
            break
        elif data["status"] == "failed":
            raise RuntimeError(f"Video job failed: {data.get('error_message')}")

    assert completed, "Video job did not complete within timeout"


if __name__ == "__main__":
    test_video_job_lifecycle()
