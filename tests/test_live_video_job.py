"""Direct integration test for asynchronous video processing job."""

import time
import requests


def test_video_job_lifecycle():
    print("Submitting video job (max_frames=15)...")
    res = requests.post(
        "http://127.0.0.1:8000/api/v1/jobs/video",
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
        print(f"[{i:02d}s] Status: {data['status']} | Progress: {data['progress_percent']}% | Frames: {data['processed_frames']}/{data['total_frames']} | FPS: {data['current_fps']}")

        if data["status"] == "completed":
            completed = True
            print("Video job finished successfully!")
            print("Video URL:", data["video_url"])
            print("Log URL:", data["log_url"])
            print("Summary:", data["result_summary"])

            # Verify static file download
            vid_get = requests.get(f"http://127.0.0.1:8000{data['video_url']}")
            assert vid_get.status_code == 200, f"Cannot download video: {vid_get.status_code}"
            assert len(vid_get.content) > 10000, "Downloaded video is too small"

            log_get = requests.get(f"http://127.0.0.1:8000{data['log_url']}")
            assert log_get.status_code == 200, f"Cannot download log: {log_get.status_code}"
            assert "frame_index,timestamp_sec" in log_get.text, "CSV header missing"
            break
        elif data["status"] == "failed":
            raise RuntimeError(f"Video job failed: {data.get('error_message')}")

    assert completed, "Video job did not complete within timeout"


if __name__ == "__main__":
    test_video_job_lifecycle()
