"""Centralized configuration for the EchoCare backend."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

# Resolve project root: backend/app/config.py -> EchoCare/
ROOT_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT_DIR / "backend"

load_dotenv(ROOT_DIR / ".env")


def _resolve_path(env_key: str, default_rel: str) -> Path:
    raw = os.getenv(env_key, default_rel).strip()
    candidate = Path(raw)
    return candidate if candidate.is_absolute() else (ROOT_DIR / candidate).resolve()


def _parse_origins(raw: str) -> list[str]:
    if not raw.strip():
        return []
    return [origin.strip().rstrip("/") for origin in raw.split(",") if origin.strip()]


class Settings:
    """Application settings loaded from environment variables."""

    APP_NAME: str = "EchoCare API"
    APP_VERSION: str = "1.0.0"
    ENVIRONMENT: str = os.getenv("ENVIRONMENT", "development").strip().lower()

    MONGODB_URL: str = os.getenv("MONGODB_URL", "mongodb://127.0.0.1:27017/")
    DATABASE_NAME: str = os.getenv("DATABASE_NAME", "echocare_db")

    ALLOWED_ORIGINS: list[str] = _parse_origins(
        os.getenv(
            "ALLOWED_ORIGINS",
            "http://127.0.0.1:5500,http://localhost:5500,http://127.0.0.1:8000,http://localhost:8000",
        )
    )

    UPLOAD_DIR: Path = _resolve_path("UPLOAD_DIR", "backend/uploads")
    MAX_UPLOAD_SIZE_MB: float = float(os.getenv("MAX_UPLOAD_SIZE_MB", "20"))
    MAX_UPLOAD_SIZE_BYTES: int = int(MAX_UPLOAD_SIZE_MB * 1024 * 1024)
    MIN_AUDIO_DURATION_SEC: float = float(os.getenv("MIN_AUDIO_DURATION_SEC", "0.5"))
    MAX_AUDIO_DURATION_SEC: float = float(os.getenv("MAX_AUDIO_DURATION_SEC", "180.0"))
    MIN_AUDIO_RMS_ENERGY: float = float(os.getenv("MIN_AUDIO_RMS_ENERGY", "0.0001"))
    MIN_AUDIO_PEAK_AMPLITUDE: float = float(os.getenv("MIN_AUDIO_PEAK_AMPLITUDE", "0.001"))

    SVM_MODEL_PATH: Path = _resolve_path(
        "SVM_MODEL_PATH", "backend/trained_models/svm_emotion_pipeline.joblib"
    )
    SVM_METADATA_PATH: Path = _resolve_path(
        "SVM_METADATA_PATH", "backend/trained_models/svm_metadata.json"
    )
    CNN_MODEL_PATH: Path = _resolve_path(
        "CNN_MODEL_PATH", "backend/trained_models/cnn_emotion_model.pt"
    )
    CNN_METADATA_PATH: Path = _resolve_path(
        "CNN_METADATA_PATH", "backend/trained_models/cnn_metadata.json"
    )

    REPORTS_DIR: Path = (ROOT_DIR / "reports").resolve()
    DATASET_DIR: Path = (ROOT_DIR / "dataset").resolve()


settings = Settings()
settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
