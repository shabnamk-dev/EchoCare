"""Personal non-clinical wellbeing journal endpoints."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.databases.repository import EchoCareRepository
from app.routes.analysis import get_repository
from app.schemas.analysis import (
    DeleteResponse,
    JournalEntryCreate,
    JournalEntryResponse,
)

router = APIRouter(prefix="/api/journal", tags=["Journal"])


@router.get("", response_model=list[JournalEntryResponse])
def list_journal(
    repo: Annotated[EchoCareRepository, Depends(get_repository)],
    limit: int = Query(default=30, ge=1, le=100),
) -> list[dict]:
    """List saved personal wellbeing journal reflections."""
    return repo.list_journal_entries(limit=limit)


@router.post("", response_model=JournalEntryResponse, status_code=status.HTTP_201_CREATED)
def create_journal(
    payload: JournalEntryCreate,
    repo: Annotated[EchoCareRepository, Depends(get_repository)],
) -> dict:
    """Create a new personal wellbeing reflection note."""
    return repo.create_journal_entry(
        title=payload.title,
        reflection_text=payload.reflection_text,
        recording_id=payload.recording_id,
        mood_tag=payload.mood_tag,
    )


@router.delete("/{entry_id}", response_model=DeleteResponse)
def delete_journal(
    entry_id: str,
    repo: Annotated[EchoCareRepository, Depends(get_repository)],
) -> dict:
    """Delete a journal reflection entry."""
    deleted = repo.delete_journal_entry(entry_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Journal entry '{entry_id}' was not found.",
        )
    return {
        "status": "deleted",
        "deleted_id": entry_id,
        "message": "Journal reflection deleted.",
    }
