# SIH26126 – Next Task: Vercel Deployment

## Prerequisites (All Must Be Verified Before Deployment)

### ✅ Code Quality Checklist
- [x] 23/23 unit and integration tests pass
- [x] SHA256 model checkpoint integrity verification implemented
- [x] No hardcoded machine-specific paths in backend
- [x] Video endpoint requires genuine uploaded file
- [x] Benchmark metrics display N/A when data unavailable
- [x] README benchmark tables are accurate and separated
- [x] RUGD dataset licensing accurately cites Wigness et al., IROS 2019
- [x] Frontend shows actual CPU cores from API; no hardcoded hardware strings
- [x] pytest config (`pytest.ini`, `conftest.py`) ensures correct module discovery

### ⬜ Deployment Prerequisites (Remaining)

1. **Frontend build check**
   ```powershell
   cd C:\SIH26126\frontend
   npm run build
   npm run lint
   ```
   Report any TypeScript compilation or lint errors before deploying.

2. **Backend production environment variables**
   Set the following on the production backend host:
   ```
   PROJECT_ROOT=/app                          # Absolute path on server
   MODEL_CHECKPOINT_PATH=/app/outputs/models/best_model.pt
   MODEL_EXPECTED_SHA256=f530a7a0e0eb3186b8dfc0914ae185ca721231329e5f622bce4e537812b26081
   CORS_ORIGINS=https://your-vercel-app.vercel.app
   JOBS_DIR=/app/outputs/jobs
   UPLOADS_DIR=/app/uploads
   OUTPUTS_DIR=/app/outputs
   ```

3. **Model weights hosting**
   The 37 MB checkpoint `best_model.pt` is excluded from GitHub (`.gitignore`).
   Options for production:
   - Upload to Google Drive / S3 / Hugging Face Hub
   - Use `src/models/model_loader.py` secure download function at startup
   - Set `MODEL_CHECKPOINT_PATH` and `MODEL_EXPECTED_SHA256` via env vars

4. **Backend hosting**
   FastAPI backend requires a persistent Python 3.12 host with background job support.
   Recommended platforms (in order):
   - **Render.com** (free tier supports background workers)
   - **Railway.app** (easy env var management)
   - **Google Cloud Run** (auto-scaling, container-based)
   - **AWS EC2** (full control)

   Start command:
   ```bash
   uvicorn src.backend.api:app --host 0.0.0.0 --port $PORT
   ```

5. **Frontend environment variable for Vercel**
   ```
   NEXT_PUBLIC_API_URL=https://your-backend.render.com
   ```
   Set this in the Vercel dashboard under Project → Settings → Environment Variables.

6. **Vercel deployment**
   ```powershell
   cd C:\SIH26126\frontend
   npx vercel login
   npx vercel deploy --prod
   ```

---

## Deployment Architecture

```
User Browser
    │
    ▼
Vercel Edge Network (CDN)
    │
Next.js 16 Frontend (Static + SSR on Vercel)
    │  API calls (NEXT_PUBLIC_API_URL)
    ▼
FastAPI Backend (Python 3.12 — Render / Railway / Cloud Run)
    │
    ├── RUGD dataset not present in production
    │   └── Upload-only mode (users provide their own images/videos)
    │
    ├── Model checkpoint loaded from env-configured path / secure download
    │   └── SHA256 verified before accepting any requests
    │
    └── SQLite job store (persistent across restarts)
```

---

## Honest Limitations for Production

| Limitation | Disclosed? | Action |
|---|---|---|
| Navigation is 2D image-space only | ✅ | In UI + docs |
| No physical vehicle control | ✅ | In UI + docs |
| 10.45% mIoU (3-epoch baseline) | ✅ | In README + benchmark tab |
| No RUGD samples in production (dataset not redistributed) | ✅ | In API response + UI |
| Genuine video required for video analysis | ✅ | In UI |
| Binary traversability AI comparison pending full re-evaluation | ⬜ | Run evaluator with `binary_traversability` output on full test split |

---

## Remaining Improvements (Post-Deployment)

1. **Extended training**: Run training for 20–50 epochs on all 4,779 images. Expected mIoU: 35–55%.
2. **Full test evaluation**: Evaluate on complete 1,924-image test split (currently limited to 100 samples).
3. **Model hosting**: Upload `best_model.pt` to Hugging Face Hub / S3 for production auto-download.
4. **Real outdoor video test**: Record or obtain a genuine outdoor walking/driving video for end-to-end demo.
5. **Playwright CI test**: Enable full browser UI integration test in CI pipeline.
