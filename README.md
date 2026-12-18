# EchoCare — AI-Powered Speech Emotion Recognition & Vocal Wellbeing Platform

EchoCare analyzes uploaded or browser-recorded speech, predicts vocal emotional expressions using two independent machine learning models (**EmoSense SVM** and **EmoSense CNN**), visualizes chronological transitions through **MoodMirror**, and offers gentle, non-clinical wellbeing reflections.

> **Ethical & Non-Clinical Notice:** EchoCare estimates *vocal emotional expressions* from acoustic speech patterns. It does not claim definitive knowledge of how someone feels internally, and it is never a medical or psychological diagnostic tool.

---

## Architecture & Modules

- **EmoSense (`backend/app/ml/`)**:
  - **SVM Classifier (`svm_model.py`, `features.py`)**: Extracts a fixed **170-dimensional** acoustic feature vector per clip/segment (40 MFCCs mean & std, 40 delta MFCCs mean & std, 5 YIN pitch $F_0$ statistics, zero-crossing rate mean & std, and RMS energy mean/std/max) from mono `22,050 Hz` audio. Uses **speaker-grouped Platt calibration** (`CalibratedClassifierCV` with `method="sigmoid"`, `ensemble=False`, and `StratifiedGroupKFold(n_splits=5)` grouped by `speaker_id`) wrapping `Pipeline([("scaler", StandardScaler()), ("svm", SVC(kernel="rbf", class_weight="balanced"))])` so scaling and calibration are fit strictly inside speaker-disjoint folds.
  - **PyTorch CNN (`cnn_model.py`, `cnn_dataset.py`)**: Converts mono `22,050 Hz` audio into per-sample z-score standardized `(1, 64, 130)` `float32` Log-Mel spectrograms (3.0s window, 64 Mel bins, `n_fft=2048`, `hop_length=512`) cached sequentially to disk under `reports/cache/cnn_spectrograms/` and streamed via `CachedSpectrogramDataset`. Trains a 4-block 2D CNN (`Conv2d` + `BatchNorm2d` + `MaxPool2d` + `Dropout2d` -> `AdaptiveAvgPool2d` -> 2-layer MLP; `422,470` parameters) with `AdamW`, `ReduceLROnPlateau`, and training-label inverse-frequency weighted `CrossEntropyLoss`.
  - **Optional CNN Runtime Fallback (`emosense.py`)**: If `torch` is not installed in a lean SVM-only deployment (e.g., `requirements.txt` without PyTorch), `EmoSenseEngine` logs a warning, marks CNN as unavailable, and continues serving SVM predictions cleanly on `/health`, `/api/models/status`, and `/api/analyze`.
  - **Supported Target Emotions (6)**: `Angry`, `Disgust`, `Fear`, `Happy`, `Neutral`, `Sad`.
- **MoodMirror (`backend/app/ml/moodmirror.py`)**:
  - Slices recordings chronologically into overlapping 2.5s windows (1.25s hop; single window for short clips).
  - Runs SVM and CNN **independently** on every segment without silently merging model outputs.
  - Computes per-model emotion distributions, chronological transitions, agreement metrics, and non-clinical reflections.
- **FastAPI Backend (`backend/app/main.py`, `routes/`)**:
  - Validates file formats (`.wav`, `.mp3`, `.ogg`, `.flac`, `.m4a`, `.webm`), file size (`MAX_UPLOAD_SIZE_MB=20`), audio duration (`MIN_AUDIO_DURATION_SEC=0.5`, `MAX_AUDIO_DURATION_SEC=180.0`), and signal energy (`MIN_AUDIO_RMS_ENERGY=0.0001`, `MIN_AUDIO_PEAK_AMPLITUDE=0.001`) to reject completely silent, near-silent, or non-finite audio consistently during both training and inference.
  - Stores uploaded audio under UUID filenames (never trusting client filenames).
  - Persists metadata, results, segment timelines, and personal journal reflections in MongoDB (`recordings`, `emotion_results`, `emotion_segments`, `journal`).
- **Responsive Frontend (`frontend/`)**:
  - Mobile-first HTML5, CSS3, Vanilla JS, and Chart.js interface designed for 360px, 390px, 768px, and desktop viewports.
  - Includes browser `MediaRecorder` capture (converted to WAV where supported), audio upload, playback, charts, history filtering, and permanent deletion controls.

---

## Dataset, Splits & Held-Out Evaluation

Models were trained and evaluated on genuine labeled speech from **RAVDESS** and **CREMA-D**:

- **Discovered recordings:** **8,498** usable clips (**1,056** RAVDESS speech + **7,442** CREMA-D) across **115** speakers; **384** unsupported RAVDESS recordings (`02` Calm and `08` Surprised) were excluded.
- **CNN spectrogram cache filtering:** **8,497** valid Log-Mel spectrograms were cached after **1** completely silent CREMA-D recording (`1076_MTI_SAD_XX.wav`) was rejected by silence validation.
- **Speaker-independent outer split (`GroupShuffleSplit` on `speaker_id`, zero speaker overlap):**
  - **Train:** `79` speakers (`5,787` SVM / `5,786` CNN samples)
  - **Validation:** `18` speakers (`1,317` samples — used for SVM `C` selection and CNN early stopping)
  - **Test (Held-Out):** `18` speakers (`1,394` samples — identical test speakers for both models)

### Held-Out Test Metrics (`N = 1,394`, 18 Unseen Speakers)

| Model | Test Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **EmoSense SVM** (`best_C=1.0`, speaker-grouped Platt calibration) | **45.05%** | 0.4444 | 0.4503 | **0.4429** | 0.4440 |
| **EmoSense CNN** (`best_epoch=22`, Log-Mel spectrograms) | **47.27%** | 0.5052 | 0.4778 | **0.4617** | 0.4616 |

> **Evaluation Caveat & Limitations:** These metrics reflect cross-speaker performance on this specific held-out RAVDESS + CREMA-D benchmark (compared against a `16.67%` 6-class random baseline) and are **not** guaranteed real-world accuracy across arbitrary microphones, languages, or background noise. Both models perform best on `Angry` (F1 `0.6641` SVM / `0.6382` CNN) and `Sad` (`0.4879` SVM / `0.5102` CNN), while `Disgust` (CNN recall `25.10%`, SVM recall `29.71%`) and `Fear` (CNN recall `27.62%`, SVM recall `30.13%`) remain more challenging across unseen speakers.

---

## Folder Structure

```text
EchoCare/
├── backend/
│   ├── app/
│   │   ├── config.py
│   │   ├── main.py
│   │   ├── databases/
│   │   │   ├── connection.py
│   │   │   └── repository.py
│   │   ├── ml/
│   │   │   ├── audio_utils.py
│   │   │   ├── cnn_dataset.py
│   │   │   ├── cnn_model.py
│   │   │   ├── constants.py
│   │   │   ├── dataset_loader.py
│   │   │   ├── emosense.py
│   │   │   ├── features.py
│   │   │   ├── moodmirror.py
│   │   │   ├── svm_model.py
│   │   │   └── train_pipeline.py
│   │   ├── routes/
│   │   │   ├── analysis.py
│   │   │   ├── history.py
│   │   │   └── journal.py
│   │   ├── schemas/
│   │   │   └── analysis.py
│   │   └── services/
│   │       └── storage_service.py
│   ├── tests/
│   │   ├── test_api_and_mongodb.py
│   │   ├── test_cnn_pipeline.py
│   │   └── test_ml_pipeline.py
│   ├── trained_models/
│   │   ├── svm_emotion_pipeline.joblib
│   │   ├── svm_metadata.json
│   │   ├── cnn_emotion_model.pt
│   │   └── cnn_metadata.json
│   └── uploads/
├── dataset/
│   ├── ravdess/
│   └── crema_d/
├── frontend/
│   ├── build.sh
│   ├── index.html
│   ├── css/styles.css
│   └── js/
│       ├── api.js
│       ├── app.js
│       ├── audioRecorder.js
│       ├── charts.js
│       ├── config.js
│       └── views.js
├── reports/
│   ├── dataset_scan_summary.json
│   ├── svm_evaluation_report.json
│   ├── svm_confusion_matrix.png
│   ├── cnn_classification_report.json
│   ├── cnn_evaluation_report.json
│   ├── cnn_training_history.json
│   ├── cnn_confusion_matrix.png
│   └── cnn_training_curves.png
├── .env.example
├── .gitignore
├── DEPLOYMENT.md
├── README.md
├── render.yaml
├── requirements-training.txt
└── requirements.txt
```

---

## Local Setup

### 1. Prerequisites
- Python **3.11** (tested on 3.11.9)
- MongoDB Community Server running locally (or a MongoDB Atlas connection string)

### 2. Environment & Dependencies
```powershell
# Activate the existing virtual environment
.\.venv\Scripts\Activate.ps1

# Production runtime only (FastAPI + MongoDB + EmoSense SVM inference, no PyTorch)
pip install -r requirements.txt

# Full development, CNN inference/training (PyTorch CPU), plotting, and test dependencies
pip install -r requirements-training.txt

# Copy .env template and set MONGODB_URL, DATABASE_NAME, and optional silence thresholds
Copy-Item .env.example .env
```

Relevant silence validation environment variables (defaults shown in [`.env.example`](.env.example)):
- `MIN_AUDIO_RMS_ENERGY=0.0001`
- `MIN_AUDIO_PEAK_AMPLITUDE=0.001`

### 3. Running Locally
Start the FastAPI backend:
```powershell
.\.venv\Scripts\uvicorn.exe app.main:app --app-dir backend --reload --host 127.0.0.1 --port 8000
```
Serve the frontend statically (e.g., port 5500):
```powershell
.\.venv\Scripts\python.exe -m http.server 5500 --directory frontend
```
Open `http://127.0.0.1:5500` in your browser. Swagger API docs are at `http://127.0.0.1:8000/docs`.

---

## Dataset Placement & Model Training (EmoSense)

Pre-trained SVM and CNN weights are included in `backend/trained_models/`. To retrain from raw datasets (requires `requirements-training.txt`):

1. Download **RAVDESS** (`Audio_Speech_Actors_01-24.zip`) and extract `.wav` files into `dataset/ravdess/`.
   - Supported RAVDESS emotion codes (speech channel `01` only): `01` (Neutral), `03` (Happy), `04` (Sad), `05` (Angry), `06` (Fear), `07` (Disgust). Unsupported codes (`02` Calm, `08` Surprised) and song channel files are automatically rejected.
2. Download **CREMA-D** (`AudioWAV/*.wav`) from a non-LFS audio archive (e.g., Hugging Face or Kaggle, verifying files are real RIFF `.wav` audio rather than Git LFS pointer stubs) and place `.wav` files into `dataset/crema_d/`.
   - Supported CREMA-D emotion codes: `ANG`, `DIS`, `FEA`, `HAP`, `NEU`, `SAD`.
3. Run the speaker-independent training pipeline (from project root):
   ```powershell
   $env:PYTHONPATH="backend"

   # Train SVM (default)
   .\.venv\Scripts\python.exe -m app.ml.train_pipeline --datasets ravdess crema_d --models svm

   # Train CNN using disk-cached Log-Mel spectrograms (CPU-safe defaults: batch_size=16, epochs=40, patience=10)
   .\.venv\Scripts\python.exe -m app.ml.train_pipeline --datasets ravdess crema_d --models cnn --epochs 40 --batch-size 16 --patience 10
   ```
4. Generated artifacts:
   - **SVM:** `backend/trained_models/svm_emotion_pipeline.joblib`, `backend/trained_models/svm_metadata.json`, `reports/svm_evaluation_report.json`, `reports/svm_confusion_matrix.png`
   - **CNN:** `backend/trained_models/cnn_emotion_model.pt`, `backend/trained_models/cnn_metadata.json`, `reports/cnn_classification_report.json`, `reports/cnn_evaluation_report.json`, `reports/cnn_training_history.json`, `reports/cnn_confusion_matrix.png`, `reports/cnn_training_curves.png`
   - **Dataset Summary:** `reports/dataset_scan_summary.json` (plus git-ignored disk caches under `reports/cache/`)

---

## API Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/` | API status and readiness overview |
| `GET` | `/health` | MongoDB connectivity and SVM/CNN availability check |
| `GET` | `/api/models/status` | Detailed model availability and evaluation metadata |
| `POST` | `/api/analyze` | Validate audio, run MoodMirror + EmoSense, persist to MongoDB |
| `GET` | `/api/history` | List past analyses |
| `GET` | `/api/history/{id}` | Retrieve full recording metadata, segments, and reflections |
| `GET` | `/api/history/{id}/audio` | Stream stored audio for playback |
| `DELETE` | `/api/history/{id}` | Permanently delete audio file and all MongoDB records |
| `GET` | `/api/journal` | List personal wellbeing reflections |
| `POST` | `/api/journal` | Save a personal wellbeing reflection |
| `DELETE` | `/api/journal/{id}` | Delete a journal reflection |

---

## Testing

Install `requirements-training.txt` and run the automated test suite:
```powershell
.\.venv\Scripts\python.exe -m pytest backend/tests -v
```

---

## Production Deployment (MongoDB Atlas + Render)

See [DEPLOYMENT.md](DEPLOYMENT.md) for MongoDB Atlas setup, Render Blueprint (`render.yaml`) configuration, and **Option A (Lean SVM-only)** vs. **Option B (Full SVM + CNN)** deployment details.
