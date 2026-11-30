# SIH26126 – Next Task: Production Deployment & Extended GPU Training

## Deployment Prerequisites

1. **Host Model Checkpoint Externally**
   - Upload `outputs/models/best_model.pt` (37.21 MB, SHA256 `f530a7a0e0eb3186b8dfc0914ae185ca721231329e5f622bce4e537812b26081`) to HTTPS object storage (S3, GCS, R2, or Hugging Face Hub).
   - Never commit `.pt` weights to GitHub.

2. **Deploy Backend Container (`Dockerfile` / `render.yaml`)**
   - Build and run using `Dockerfile` (Python 3.12-slim + `requirements.txt`).
   - Set required environment variables:
     - `PROJECT_ROOT=/app`
     - `MODEL_WEIGHTS_URL=https://.../best_model.pt`
     - `MODEL_EXPECTED_SHA256=f530a7a0e0eb3186b8dfc0914ae185ca721231329e5f622bce4e537812b26081`
     - `CORS_ORIGINS=https://your-vercel-domain.vercel.app`

3. **Deploy Frontend to Vercel**
   - Set `NEXT_PUBLIC_API_URL` to the deployed backend HTTPS URL in Vercel Environment Variables (required in production; no localhost fallback exists).
   - Deploy `frontend/` via `vercel deploy --prod`.

---

## Post-Deployment / Future Improvements

1. **Extended GPU Training (Full 4,779-Image Train Split)**
   - Train `LRASPP MobileNetV3-Large` on a CUDA GPU for 20–50 epochs using all 4,779 training images (with class-weighted loss to improve recall on `dirt`, `asphalt`, `concrete`).
   - Select the best checkpoint strictly on the 733-image `val` split (`park-8`, `trail-5`); never tune on `test`.
   - Re-run `python -m src.models.evaluate_test_runner` and update `MODEL_EXPECTED_SHA256` in `src/config.py`.

2. **Genuine Recorded Outdoor Video Verification**
   - Supply a genuine recorded outdoor `.mp4` via `GENUINE_TEST_VIDEO_PATH` to execute `tests/test_live_video_job.py` and Tab 2 in `tests/test_browser_ui.py`.
