"""History retrieval, audio playback, and safe cascade deletion routes."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import FileResponse

from app.config import settings
from app.databases.repository import EchoCareRepository
from app.routes.analysis import get_repository
from app.schemas.analysis import (
    AnalysisDetailResponse,
    DeleteResponse,
    HistoryListResponse,
)
from app.services.storage_service import StorageValidationError, resolve_safe_audio_path

router = APIRouter(prefix="/api/history", tags=["History"])


@router.get("", response_model=HistoryListResponse)
def list_analysis_history(
    repo: Annotated[EchoCareRepository, Depends(get_repository)],
    limit: int = Query(default=50, ge=1, le=200),
    skip: int = Query(default=0, ge=0),
) -> dict:
    """Return past analyses ordered newest first."""
    items, total = repo.list_history(limit=limit, skip=skip)
    return {"total": total, "items": items}


@router.get("/{recording_id}", response_model=AnalysisDetailResponse)
def get_analysis_by_id(
    recording_id: str,
    repo: Annotated[EchoCareRepository, Depends(get_repository)],
) -> dict:
    """Retrieve complete analysis details, segments, and reflection for a recording."""
    detail = repo.get_analysis_detail(recording_id)
    if not detail:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Analysis '{recording_id}' was not found.",
        )
    return detail


@router.get("/{recording_id}/audio")
def stream_recording_audio(
    recording_id: str,
    repo: Annotated[EchoCareRepository, Depends(get_repository)],
) -> FileResponse:
    """Serve stored audio safely for playback on analysis detail views."""
    rec = repo.get_recording(recording_id)
    if not rec:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Recording '{recording_id}' was not found.",
        )

    stored_filename = rec.get("stored_filename")
    if not stored_filename:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Audio file reference is missing for this recording.",
        )

    try:
        audio_path = resolve_safe_audio_path(settings.UPLOAD_DIR, stored_filename)
    except StorageValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    if not audio_path.exists() or not audio_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Audio file is no longer present on storage.",
        )

    return FileResponse(
        path=str(audio_path),
        media_type=rec.get("mime_type", "audio/wav"),
        filename=f"{rec.get('title', 'recording')}{audio_path.suffix}",
    )


@router.delete("/{recording_id}", response_model=DeleteResponse)
def delete_analysis_by_id(
    recording_id: str,
    repo: Annotated[EchoCareRepository, Depends(get_repository)],
) -> dict:
    """Delete recording audio file and all associated MongoDB analysis records."""
    deleted = repo.delete_recording(recording_id, upload_dir=settings.UPLOAD_DIR)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Analysis '{recording_id}' was not found.",
        )
    return {
        "status": "deleted",
        "deleted_id": recording_id,
        "message": "Recording audio and all associated emotion analysis records have been deleted.",
    }
