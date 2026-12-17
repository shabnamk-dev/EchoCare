# EchoCare — AI-Powered Speech Emotion Recognition & Vocal Wellbeing Platform

EchoCare analyzes uploaded or browser-recorded speech, predicts vocal emotional expressions using two independent machine learning models (**EmoSense SVM** and **EmoSense CNN**), visualizes chronological transitions through **MoodMirror**, and offers gentle, non-clinical wellbeing reflections.

> **Ethical & Non-Clinical Notice:** EchoCare estimates *vocal emotional expressions* from acoustic properties. It does not claim definitive knowledge of how someone feels internally, and it is never a medical or psychological diagnostic tool.

---

## Architecture & Modules

- **EmoSense (`backend/app/ml/`)**:
  - **SVM Classifier (`svm_model.py`, `features.py`)**: Extracts 170 acoustic features (40 MFCCs + 40 delta MFCCs mean/std, YIN pitch statistics, zero-crossing rate, and RMS energy), scales via `StandardScaler`, trains an RBF `SVC(probability=True, class_weight="balanced")`, and exports a `joblib` pipeline.
  - **PyTorch CNN (`cnn_model.py`)**: Converts audio into standardized `(1, 64, 130)` Log-Mel spectrograms (3.0s at 22,050 Hz) and trains a 4-block 2D Convolutional Neural Network with `BatchNorm2d`, `AdaptiveAvgPool2d`, and class-weighted `CrossEntropyLoss`.
  - **Supported Target Emotions (6)**: `Angry`, `Disgust`, `Fear`, `Happy`, `Neutral`, `Sad`.
- **MoodMirror (`backend/app/ml/moodmirror.py`)**:
  - Slices recordings chronologically into overlapping 2.5s windows (1.25s hop).
  - Runs SVM and CNN **independently** on every segment without silently merging model outputs.
  - Computes per-model distributions, chronological transitions, agreement metrics, and non-clinical reflections.
- **FastAPI Backend (`backend/app/main.py`, `routes/`)**:
  - Validates file formats (`.wav`, `.mp3`, `.ogg`, `.flac`, `.m4a`, `.webm`), file size, and audio duration.
  - Stores uploaded audio under UUID filenames (never trusting client filenames).
  - Persists metadata, results, segment timelines, and personal journal reflections in MongoDB (`recordings`, `emotion_results`, `emotion_segments`, `journal`).
- **Responsive Frontend (`frontend/`)**:
  - Mobile-first HTML5, CSS3, Vanilla JS, and Chart.js interface designed for 360px, 390px, 768px, and desktop viewports.
  - Includes browser `MediaRecorder` capture (converted to WAV where supported), audio upload, playback, charts, history filtering, and permanent deletion controls.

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
│   ├── trained_models/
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
├── .env.example
├── .gitignore
├── render.yaml
├── requirements.txt
└── README.md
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

# Install production runtime dependencies (SVM inference + API)
pip install -r requirements.txt

# Or install full training, CNN (PyTorch CPU), and test dependencies
pip install -r requirements-training.txt

# Copy .env template and set MONGODB_URL / DATABASE_NAME
Copy-Item .env.example .env
```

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

Trained model weights are not fabricated or pre-seeded without real data. To train EmoSense:

1. Download **RAVDESS** (`Audio_Speech_Actors_01-24.zip`) and extract `.wav` files (or `Actor_XX/` folders) into:
   ```text
   dataset/ravdess/
   ```
2. Download **CREMA-D** (`AudioWAV/*.wav`) and place `.wav` files into:
   ```text
   dataset/crema_d/
   ```
   - Supported RAVDESS emotion codes: `01` (Neutral), `03` (Happy), `04` (Sad), `05` (Angry), `06` (Fear), `07` (Disgust). Unsupported codes (`02` Calm, `08` Surprised) are automatically rejected.
   - Supported CREMA-D emotion codes: `ANG`, `DIS`, `FEA`, `HAP`, `NEU`, `SAD`.

3. Run the speaker-independent training pipeline (from project root):
   ```powershell
   $env:PYTHONPATH="backend"
   .\.venv\Scripts\python.exe -m app.ml.train_pipeline --epochs 35 --batch-size 32
   ```

4. Generated artifacts:
   - `backend/trained_models/svm_emotion_pipeline.joblib` & `svm_metadata.json`
   - `backend/trained_models/cnn_emotion_model.pt` & `cnn_metadata.json`
   - `reports/dataset_scan_summary.json`
   - `reports/svm_evaluation_report.json` & `reports/svm_confusion_matrix.png`
   - `reports/cnn_evaluation_report.json` & `reports/cnn_confusion_matrix.png` & `reports/cnn_training_history.png`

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

Run the automated test suite:
```powershell
.\.venv\Scripts\python.exe -m pytest backend/tests -v
```

---

## Production Deployment (MongoDB Atlas + Render)

See [DEPLOYMENT.md](DEPLOYMENT.md) for step-by-step instructions to deploy the backend, static frontend, and MongoDB Atlas cluster using `render.yaml`.
