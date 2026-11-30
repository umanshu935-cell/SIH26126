# SIH26126 – Next Task: Production Deployment

## Deployment Prerequisites

1. **Host Model Checkpoint Externally**
   - Upload `outputs/models/best_model.pt` (37.21 MB, SHA256 `854945a03665bed154a11edbf737c8a8d46c0bdbe658a871465bb3b0cd9bde8b`) to HTTPS object storage (S3, GCS, R2, or Hugging Face Hub).
   - Never commit `.pt` weights to GitHub.

2. **Deploy Backend Container (`Dockerfile` / `render.yaml`)**
   - Build and run using `Dockerfile` (Python 3.12-slim + `requirements.txt`).
   - Set required environment variables:
     - `PROJECT_ROOT=/app`
     - `MODEL_WEIGHTS_URL=https://.../best_model.pt`
     - `MODEL_EXPECTED_SHA256=854945a03665bed154a11edbf737c8a8d46c0bdbe658a871465bb3b0cd9bde8b`
     - `TRAVERSABILITY_PROB_THRESHOLD=0.60`
     - `CORS_ORIGINS=https://your-vercel-domain.vercel.app`

3. **Deploy Frontend to Vercel**
   - Set `NEXT_PUBLIC_API_URL` to the deployed backend HTTPS URL in Vercel Environment Variables (required in production; no localhost fallback exists).
   - Deploy `frontend/` via `vercel deploy --prod`.

---

## Post-Deployment / Future Verification

1. **Genuine Recorded Outdoor Video Verification**
   - Supply a genuine recorded outdoor `.mp4` via `GENUINE_TEST_VIDEO_PATH` to execute `tests/test_live_video_job.py` and Tab 2 in `tests/test_browser_ui.py`.

2. **Optional Extended GPU Fine-Tuning**
   - Current checkpoint was trained 3 epochs on the full 4,779-image train split (`val_miou=35.86%`, `val_binary_iou=86.94%`, `test_miou=28.37%`, `test_binary_iou=64.56%`). Further multi-epoch GPU training or higher-capacity backbones can be explored if higher 25-class mIoU is desired, selecting strictly on `val` and never tuning on `test`.
