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

## 2. Trained Model Artifacts

Before deploying the backend for live emotion predictions:
- Train the models locally on RAVDESS and CREMA-D (`python -m app.ml.train_pipeline`).
- Note that **Render free web services do not support persistent disks**. Ensure `backend/trained_models/svm_emotion_pipeline.joblib`, `svm_metadata.json`, `cnn_emotion_model.pt`, and `cnn_metadata.json` are either:
  - Committed to the Git repository (within Git size limits) so they are bundled directly in the Render deployment image, **or**
  - Downloaded during the Render build/startup step from external object storage (such as Cloudflare R2, AWS S3, Backblaze B2, or Hugging Face Hub) into `backend/trained_models/`.
- If trained models are absent at runtime, `/health` and `/api/models/status` honestly report `any_ready: false` and `/api/analyze` returns HTTP `503` without fabricating predictions.

---

## 3. Deploy to Render via Blueprint (`render.yaml`)

1. Push your EchoCare repository to GitHub/GitLab (verify `.env`, `backend/uploads/*`, and `dataset/` are excluded by `.gitignore`).
2. In the [Render Dashboard](https://dashboard.render.com/), choose **New -> Blueprint** and select your repository.
3. Render detects `render.yaml` and creates two services:
   - **`echocare-backend`** (Python Web Service, `plan: free`)
     - Build Command: `pip install --upgrade pip && pip install -r requirements.txt` (lean SVM-only production runtime without PyTorch or plotting bloat)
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

- **512 MB RAM / Single Worker**: `render.yaml` runs `--workers 1` with `OMP_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1`, and production `requirements.txt` omits PyTorch (`torch` is separated into `requirements-training.txt` until the CNN phase is deployed). Even so, `librosa`/`numba` + `av` + `scikit-learn` have a significant memory footprint—keep audio clips within `MAX_AUDIO_DURATION_SEC` and avoid running multi-worker Uvicorn processes on the 512 MB free tier.
- **Cold Starts**: Render free web services spin down after ~15 minutes of inactivity; the first request after sleep may take 30–60 seconds to wake.

---

## 6. Post-Deployment Verification

1. Open `https://<your-backend>.onrender.com/health` and verify `"status": "healthy"` and `"database": "connected"`.
2. Open `https://<your-frontend>.onrender.com` on both desktop and mobile browsers (360px / 390px / iPhone / Android).
3. Verify the footer shows `API: connected (https://<your-backend>.onrender.com)`.
4. Upload or record a test clip and verify MoodMirror charts, history retrieval, playback, and deletion.
