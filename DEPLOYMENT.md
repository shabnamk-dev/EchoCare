# EchoCare Production Deployment Guide (MongoDB Atlas + Render)

This guide covers deploying EchoCare publicly over HTTPS using **MongoDB Atlas** and **Render** (`render.yaml`).

---

## 1. MongoDB Atlas Setup

1. Create a free **M0 Cluster** in [MongoDB Atlas](https://www.mongodb.com/cloud/atlas).
2. Under **Database Access**, create a database user with `readWriteAnyDatabase` or `readWrite` permissions on `echocare_db`. Store the username and password securely (never commit credentials or `.env`).
3. Under **Network Access**, add Render's outbound IPs or `0.0.0.0/0` (required for Render free-tier dynamic outbound IPs) along with strong password authentication.
4. Click **Connect -> Drivers -> Python** and copy your SRV connection string:
   ```text
   mongodb+srv://<username>:<password>@<cluster>.mongodb.net/?retryWrites=true&w=majority
   ```

---

## 2. Production Dependency & Model Configurations

EchoCare keeps production runtime dependencies (`requirements.txt`) separate from training/test dependencies (`requirements-training.txt`), and supports two production deployment configurations:

### Option A: Lean SVM-Only Production (Default `requirements.txt`)
- **Dependencies:** Installs `requirements.txt` (`FastAPI`, `Uvicorn`, `PyMongo`, `librosa`, `soundfile`, `av`, `scikit-learn`, `scipy`, `joblib`) **without PyTorch or Matplotlib**.
- **Trained Artifacts:** `backend/trained_models/svm_emotion_pipeline.joblib` (~7.60 MiB) is bundled in the repository and loads at startup.
- **CNN Behavior:** Even when `backend/trained_models/cnn_emotion_model.pt` (~1.63 MiB) is present in the repository, `EmoSenseEngine` detects that PyTorch is not installed, logs a clear warning, marks CNN as unavailable, and runs cleanly in **SVM-only mode**. `/health`, `/api/models/status`, and `/api/analyze` continue working normally without crashing.
- **Why choose Option A:** Lowest slug size and lowest memory footprint (~270 MB RSS measured locally during startup + SVM inference), making it the safer fit for Render's 512 MB free-tier container.

### Option B: Full SVM + CNN Production
- **Dependencies:** Requires installing the CPU-only PyTorch wheel in addition to `requirements.txt` (do **not** install CUDA PyTorch builds on Render):
  - Point `pip` to the official CPU wheel index (`--extra-index-url https://download.pytorch.org/whl/cpu`) and install `torch==2.15.0+cpu` alongside `requirements.txt` (either by adding those two lines to `requirements.txt` or updating the Render `buildCommand` to `pip install --upgrade pip && pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt torch==2.15.0+cpu`).
  - Keep `matplotlib`, `pytest`, and `httpx` separate in `requirements-training.txt` so production containers do not install test/plotting tooling.
- **Trained Artifacts:** Both `svm_emotion_pipeline.joblib` and `cnn_emotion_model.pt` load independently, enabling full dual-model comparison in MoodMirror.
- **Memory Caveat (Render 512 MB Free Tier):** CPU PyTorch occupies ~518 MB on disk and adds significant runtime RSS on top of `librosa`/`numba` + `av` + `scikit-learn`. **Do not assume both models will fit comfortably within Render's 512 MB free-tier RAM limit under concurrent requests or long audio clips**—if you choose Option B, verify peak memory directly on a live Render instance (or upgrade to a paid instance with >= 1–2 GB RAM).

> **Note:** If neither model artifact is present at runtime, `/health` and `/api/models/status` honestly report `any_ready: false` and `/api/analyze` returns HTTP `503` without fabricating predictions.

---

## 3. Deploy to Render via Blueprint (`render.yaml`)

1. Push your EchoCare repository to GitHub/GitLab (verify `.env`, `.venv/`, `backend/uploads/*`, `reports/cache/`, and raw `dataset/` `.wav` files are excluded by `.gitignore`).
2. In the [Render Dashboard](https://dashboard.render.com/), choose **New -> Blueprint** and select your repository.
3. Render detects `render.yaml` and creates two services:
   - **`echocare-backend`** (Python Web Service, `plan: free`)
     - Build Command: `pip install --upgrade pip && pip install -r requirements.txt` (Option A default)
     - Start Command: `uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port $PORT --workers 1`
     - Health Check: `/health`
   - **`echocare-frontend`** (Static Site, `runtime: static`)
     - Build Command: `bash frontend/build.sh`
     - Publish Directory: `frontend`

4. Set the required environment variables after the first service URLs are assigned:
   - On **`echocare-backend`**:
     - `MONGODB_URL`: Your MongoDB Atlas SRV URI
     - `DATABASE_NAME`: `echocare_db`
     - `ENVIRONMENT`: `production`
     - `ALLOWED_ORIGINS`: Your exact deployed frontend HTTPS origin (no wildcard), e.g. `https://echocare-frontend.onrender.com`
   - On **`echocare-frontend`**:
     - `ECHOCARE_API_URL`: Your exact deployed backend HTTPS URL, e.g. `https://echocare-backend.onrender.com`
5. Trigger a manual redeploy of **`echocare-frontend`** after setting `ECHOCARE_API_URL` so `frontend/build.sh` injects it into `<meta name="echocare-api-url">` in `frontend/index.html`.

---

## 4. Audio Storage Persistence on Render Free Tier

Render free web services use an **ephemeral local filesystem** and **do not support persistent disks**:
- Any files saved in `backend/uploads/` are wiped when the container restarts, redeploys, or spins down after inactivity.
- Analysis metadata, `emotion_results`, `emotion_segments`, and `journal` notes are stored safely in **MongoDB Atlas** and remain available across restarts, whereas audio playback (`GET /api/history/{id}/audio`) for pre-restart clips will return HTTP `404` once ephemeral files are cleared.
- **Recommended production persistence strategy for durable audio playback**: integrate an S3-compatible **external object storage** service (such as **Cloudflare R2**, **AWS S3**, **Backblaze B2**, or **Supabase Storage**) to store uploaded audio objects outside the Render container and stream/serve via pre-signed URLs.

---

## 5. Free-Tier Runtime & Hosting Constraints

- **512 MB RAM / Single Worker**: `render.yaml` runs `--workers 1` with `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MPLCONFIGDIR=/tmp/matplotlib`, and `NUMBA_CACHE_DIR=/tmp/numba_cache`. Keep audio clips within `MAX_AUDIO_DURATION_SEC` and avoid running multi-worker Uvicorn processes on the 512 MB free tier.
- **Cold Starts**: Render free web services spin down after ~15 minutes of inactivity; the first request after sleep may take 30–60 seconds to wake.

---

## 6. Post-Deployment Verification

1. Open `https://<your-backend>.onrender.com/health` and verify `"status": "healthy"`, `"database": "connected"`, and expected `"models"` availability (`svm_ready: true`; `cnn_ready` true under Option B or false under Option A).
2. Open `https://<your-frontend>.onrender.com` on both desktop and mobile browsers (360px / 390px / iPhone / Android).
3. Verify the footer shows `API: connected (https://<your-backend>.onrender.com)`.
4. Upload or record a test clip and verify MoodMirror charts, history retrieval, playback, and deletion.
