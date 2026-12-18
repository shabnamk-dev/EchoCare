"""Analysis and model status routes for EchoCare."""

from __future__ import annotations

from functools import lru_cache
import logging
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from app.config import settings
from app.databases.repository import EchoCareRepository
from app.ml.audio_utils import AudioValidationError, load_and_validate_audio
from app.ml.constants import TARGET_SAMPLE_RATE
from app.ml.emosense import EmoSenseEngine
from app.ml.moodmirror import run_moodmirror_analysis
from app.ml.svm_model import ModelNotTrainedError
from app.schemas.analysis import AnalysisDetailResponse
from app.services.storage_service import (
    StorageValidationError,
    sanitize_display_name,
    save_validated_upload,
)

router = APIRouter(prefix="/api", tags=["Analysis"])
logger = logging.getLogger("echocare.analysis")


@lru_cache(maxsize=1)
def get_emosense_engine() -> EmoSenseEngine:
    """Provide singleton EmoSenseEngine instance."""
    return EmoSenseEngine()


def get_repository() -> EchoCareRepository:
    """Provide repository instance."""
    return EchoCareRepository()


@router.get("/models/status")
def get_models_status(
    engine: Annotated[EmoSenseEngine, Depends(get_emosense_engine)],
) -> dict:
    """Return honest readiness and evaluation metadata for SVM and CNN models."""
    return engine.get_status()


@router.post("/analyze", response_model=AnalysisDetailResponse)
async def analyze_audio(
    engine: Annotated[EmoSenseEngine, Depends(get_emosense_engine)],
    repo: Annotated[EchoCareRepository, Depends(get_repository)],
    file: UploadFile = File(..., description="Audio recording (.wav, .mp3, .ogg, .flac, .m4a, .webm)"),
    title: str | None = Form(default=None, max_length=120),
    source_type: str = Form(default="upload"),
    notes: str | None = Form(default=None, max_length=1000),
) -> dict:
    """
    Validate uploaded or recorded audio, run MoodMirror + EmoSense SVM & CNN analysis,
    persist results to MongoDB, and return chronological emotion predictions.
    """
    saved_path = None
    safe_source = "recording" if source_type == "recording" else "upload"

    try:
        recording_id, stored_filename, saved_path, size_bytes = await save_validated_upload(
            upload_file=file,
            upload_dir=settings.UPLOAD_DIR,
            max_size_bytes=settings.MAX_UPLOAD_SIZE_BYTES,
        )

        samples, sr, _duration = load_and_validate_audio(
            file_path=saved_path,
            target_sr=TARGET_SAMPLE_RATE,
            min_duration_sec=settings.MIN_AUDIO_DURATION_SEC,
            max_duration_sec=settings.MAX_AUDIO_DURATION_SEC,
            min_rms_energy=settings.MIN_AUDIO_RMS_ENERGY,
            min_peak_amplitude=settings.MIN_AUDIO_PEAK_AMPLITUDE,
        )

        analysis_payload = run_moodmirror_analysis(
            samples=samples,
            sample_rate=sr,
            engine=engine,
        )

        display_title = (
            sanitize_display_name(title, fallback="")
            or sanitize_display_name(file.filename, fallback="Voice Recording")
        )
        mime_type = file.content_type or "audio/wav"

        saved_record = repo.save_analysis(
            recording_id=recording_id,
            display_title=display_title,
            stored_filename=stored_filename,
            file_size_bytes=size_bytes,
            mime_type=mime_type,
            source_type=safe_source,
            notes=notes.strip() if notes else None,
            analysis_payload=analysis_payload,
        )
        return saved_record

    except (StorageValidationError, AudioValidationError) as exc:
        logger.warning("Audio validation failed (source=%s): %s", safe_source, exc)
        if saved_path is not None and saved_path.exists():
            saved_path.unlink(missing_ok=True)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    except ModelNotTrainedError as exc:
        logger.warning("Inference blocked because model is not trained: %s", exc)
        if saved_path is not None and saved_path.exists():
            saved_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        logger.exception("Unexpected audio analysis failure")
        if saved_path is not None and saved_path.exists():
            saved_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Unable to complete audio analysis: {exc}",
        ) from exc
