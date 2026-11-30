"""Integration test for asynchronous video processing with authentic uploaded video file."""

import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import requests


def create_test_outdoor_video(output_path: Path, num_frames: int = 15) -> Path:
    """Creates a genuine video file with moving synthetic rural landscape contours."""
    w, h = 384, 288
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, 15.0, (w, h))

    for i in range(num_frames):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        # Sky (upper third)
        frame[: int(h * 0.4), :] = (220, 180, 100)
        # Trees/Foliage (middle band)
        frame[int(h * 0.4) : int(h * 0.65), :] = (30, 140, 40)
        # Traversable dirt/trail (lower third with moving curve)
        shift = int(np.sin(i * 0.3) * 30)
        pts = np.array([
            [w // 2 - 40 + shift, int(h * 0.65)],
            [w // 2 + 40 + shift, int(h * 0.65)],
            [w // 2 + 100 + shift, h - 1],
            [w // 2 - 100 + shift, h - 1],
        ], dtype=np.int32)
        cv2.fillPoly(frame, [pts], (40, 80, 140))
        writer.write(frame)

    writer.release()
    return output_path


def test_video_job_lifecycle():
    with tempfile.TemporaryDirectory() as tmp_dir:
        test_vid_path = Path(tmp_dir) / "test_outdoor_recording.mp4"
        create_test_outdoor_video(test_vid_path, num_frames=15)
        assert test_vid_path.exists() and test_vid_path.stat().st_size > 1000

        print(f"Submitting authentic video file: {test_vid_path.name} ({test_vid_path.stat().st_size} bytes)...")
        with open(test_vid_path, "rb") as f:
            res = requests.post(
                "http://127.0.0.1:8000/api/v1/jobs/video",
                files={"file": ("test_outdoor_recording.mp4", f, "video/mp4")},
                data={"max_frames": 15},
            )
        assert res.status_code == 200, f"Submission failed: {res.text}"
        job_id = res.json()["job_id"]
        print(f"Job created: {job_id}")

        completed = False
        for i in range(40):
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
                print("Video job finished successfully!")
                print("Video URL:", data["video_url"])
                print("Log URL:", data["log_url"])

                # Verify static file download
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
