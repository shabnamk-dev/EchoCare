"""MongoDB repository for recordings, emotion_results, emotion_segments, and journal."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from pymongo.database import Database

from app.databases.connection import get_database


class EchoCareRepository:
    """Data access layer wrapping EchoCare MongoDB collections."""

    def __init__(self, database: Database | None = None) -> None:
        self._db = database

    @property
    def db(self) -> Database:
        return self._db if self._db is not None else get_database()

    def save_analysis(
        self,
        *,
        recording_id: str,
        display_title: str,
        stored_filename: str,
        file_size_bytes: int,
        mime_type: str,
        source_type: str,
        notes: str | None,
        analysis_payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Persist recording metadata, summary result, and chronological segments."""
        now_iso = datetime.now(timezone.utc).isoformat()

        recording_doc = {
            "_id": recording_id,
            "recording_id": recording_id,
            "title": display_title,
            "stored_filename": stored_filename,
            "file_size_bytes": int(file_size_bytes),
            "mime_type": mime_type,
            "source_type": source_type,
            "duration_sec": float(analysis_payload["duration_sec"]),
            "sample_rate": int(analysis_payload["sample_rate"]),
            "notes": notes or "",
            "created_at": now_iso,
        }

        result_doc = {
            "_id": recording_id,
            "recording_id": recording_id,
            "duration_sec": float(analysis_payload["duration_sec"]),
            "sample_rate": int(analysis_payload["sample_rate"]),
            "window_sec": float(analysis_payload["window_sec"]),
            "hop_sec": float(analysis_payload["hop_sec"]),
            "segment_count": int(analysis_payload["segment_count"]),
            "svm_summary": analysis_payload["svm_summary"],
            "cnn_summary": analysis_payload["cnn_summary"],
            "model_comparison": analysis_payload["model_comparison"],
            "wellbeing_reflection": analysis_payload["wellbeing_reflection"],
            "created_at": now_iso,
        }

        segment_docs = [
            {
                "recording_id": recording_id,
                "segment_index": int(seg["segment_index"]),
                "start_time": float(seg["start_time"]),
                "end_time": float(seg["end_time"]),
                "duration": float(seg["duration"]),
                "rms_energy": float(seg["rms_energy"]),
                "svm": seg["svm"],
                "cnn": seg["cnn"],
                "created_at": now_iso,
            }
            for seg in analysis_payload["segments"]
        ]

        self.db["recordings"].insert_one(recording_doc)
        self.db["emotion_results"].insert_one(result_doc)
        if segment_docs:
            self.db["emotion_segments"].insert_many(segment_docs)

        return self.get_analysis_detail(recording_id) or {}

    def list_history(self, limit: int = 50, skip: int = 0) -> tuple[list[dict[str, Any]], int]:
        """List saved recordings joined with their summary emotion predictions."""
        total = self.db["recordings"].count_documents({})
        recordings = list(
            self.db["recordings"]
            .find({}, {"_id": 0})
            .sort("created_at", -1)
            .skip(skip)
            .limit(limit)
        )
        if not recordings:
            return [], total

        rec_ids = [r["recording_id"] for r in recordings]
        results_cursor = self.db["emotion_results"].find(
            {"recording_id": {"$in": rec_ids}},
            {"_id": 0},
        )
        results_by_id = {doc["recording_id"]: doc for doc in results_cursor}

        items: list[dict[str, Any]] = []
        for rec in recordings:
            res = results_by_id.get(rec["recording_id"], {})
            items.append(
                {
                    "recording_id": rec["recording_id"],
                    "title": rec.get("title", "Untitled Recording"),
                    "source_type": rec.get("source_type", "upload"),
                    "duration_sec": rec.get("duration_sec", 0.0),
                    "file_size_bytes": rec.get("file_size_bytes", 0),
                    "notes": rec.get("notes", ""),
                    "created_at": rec.get("created_at"),
                    "segment_count": res.get("segment_count", 0),
                    "svm_dominant": (res.get("svm_summary") or {}).get("dominant_emotion"),
                    "svm_confidence": (res.get("svm_summary") or {}).get("average_confidence"),
                    "cnn_dominant": (res.get("cnn_summary") or {}).get("dominant_emotion"),
                    "cnn_confidence": (res.get("cnn_summary") or {}).get("average_confidence"),
                    "segment_agreement_rate": (res.get("model_comparison") or {}).get(
                        "segment_agreement_rate"
                    ),
                }
            )
        return items, total

    def get_recording(self, recording_id: str) -> dict[str, Any] | None:
        """Fetch raw recording metadata document."""
        return self.db["recordings"].find_one({"recording_id": recording_id}, {"_id": 0})

    def get_analysis_detail(self, recording_id: str) -> dict[str, Any] | None:
        """Fetch full recording metadata, emotion results, and chronological segments."""
        rec = self.get_recording(recording_id)
        if not rec:
            return None

        res = self.db["emotion_results"].find_one({"recording_id": recording_id}, {"_id": 0})
        segments = list(
            self.db["emotion_segments"]
            .find({"recording_id": recording_id}, {"_id": 0})
            .sort("segment_index", 1)
        )

        return {
            "recording": {
                "recording_id": rec["recording_id"],
                "title": rec.get("title", "Untitled Recording"),
                "source_type": rec.get("source_type", "upload"),
                "duration_sec": rec.get("duration_sec", 0.0),
                "sample_rate": rec.get("sample_rate", 22050),
                "file_size_bytes": rec.get("file_size_bytes", 0),
                "mime_type": rec.get("mime_type", "audio/wav"),
                "notes": rec.get("notes", ""),
                "created_at": rec.get("created_at"),
                "audio_url": f"/api/history/{rec['recording_id']}/audio",
            },
            "analysis": {
                "duration_sec": (res or {}).get("duration_sec", rec.get("duration_sec", 0.0)),
                "sample_rate": (res or {}).get("sample_rate", rec.get("sample_rate", 22050)),
                "window_sec": (res or {}).get("window_sec", 2.5),
                "hop_sec": (res or {}).get("hop_sec", 1.25),
                "segment_count": (res or {}).get("segment_count", len(segments)),
                "svm_summary": (res or {}).get("svm_summary"),
                "cnn_summary": (res or {}).get("cnn_summary"),
                "model_comparison": (res or {}).get("model_comparison"),
                "wellbeing_reflection": (res or {}).get("wellbeing_reflection"),
                "segments": segments,
            },
        }

    def delete_recording(self, recording_id: str, upload_dir: Path) -> bool:
        """Delete recording audio file safely and cascade delete all MongoDB analysis records."""
        rec = self.get_recording(recording_id)
        if not rec:
            return False

        stored_filename = rec.get("stored_filename")
        if stored_filename:
            base = upload_dir.resolve()
            candidate = (base / stored_filename).resolve()
            if candidate.is_relative_to(base) and candidate.exists() and candidate.is_file():
                candidate.unlink()

        self.db["emotion_segments"].delete_many({"recording_id": recording_id})
        self.db["emotion_results"].delete_many({"recording_id": recording_id})
        self.db["recordings"].delete_one({"recording_id": recording_id})
        # Unlink any journal notes pointing to this deleted recording without discarding user notes
        self.db["journal"].update_many(
            {"recording_id": recording_id},
            {"$set": {"recording_id": None}},
        )
        return True

    def create_journal_entry(
        self,
        *,
        title: str,
        reflection_text: str,
        recording_id: str | None = None,
        mood_tag: str | None = None,
    ) -> dict[str, Any]:
        """Store a personal non-clinical wellbeing journal reflection."""
        entry_id = str(uuid4())
        now_iso = datetime.now(timezone.utc).isoformat()
        doc = {
            "_id": entry_id,
            "entry_id": entry_id,
            "title": title.strip(),
            "reflection_text": reflection_text.strip(),
            "recording_id": recording_id,
            "mood_tag": mood_tag.strip() if mood_tag else None,
            "created_at": now_iso,
        }
        self.db["journal"].insert_one(doc)
        doc.pop("_id", None)
        return doc

    def list_journal_entries(self, limit: int = 30) -> list[dict[str, Any]]:
        """List recent journal reflections."""
        return list(
            self.db["journal"]
            .find({}, {"_id": 0})
            .sort("created_at", -1)
            .limit(limit)
        )

    def delete_journal_entry(self, entry_id: str) -> bool:
        """Delete a journal reflection by ID."""
        res = self.db["journal"].delete_one({"entry_id": entry_id})
        return res.deleted_count > 0
