"""Pydantic schemas for EchoCare API requests and responses."""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


class JournalEntryCreate(BaseModel):
    """Request body for creating a personal wellbeing reflection note."""

    title: str = Field(..., min_length=1, max_length=120)
    reflection_text: str = Field(..., min_length=1, max_length=2500)
    recording_id: str | None = Field(default=None, max_length=64)
    mood_tag: str | None = Field(default=None, max_length=40)


class JournalEntryResponse(BaseModel):
    """Saved journal entry representation."""

    entry_id: str
    title: str
    reflection_text: str
    recording_id: str | None = None
    mood_tag: str | None = None
    created_at: str


class DeleteResponse(BaseModel):
    """Standard deletion response."""

    status: str
    deleted_id: str
    message: str


class HistoryItemSummary(BaseModel):
    """Summary item returned in GET /api/history."""

    recording_id: str
    title: str
    source_type: str
    duration_sec: float
    file_size_bytes: int
    notes: str
    created_at: str
    segment_count: int
    svm_dominant: str | None = None
    svm_confidence: float | None = None
    cnn_dominant: str | None = None
    cnn_confidence: float | None = None
    segment_agreement_rate: float | None = None


class HistoryListResponse(BaseModel):
    """Paginated history listing response."""

    total: int
    items: list[HistoryItemSummary]


class AnalysisDetailResponse(BaseModel):
    """Full analysis payload returned by POST /api/analyze and GET /api/history/{id}."""

    recording: dict[str, Any]
    analysis: dict[str, Any]
