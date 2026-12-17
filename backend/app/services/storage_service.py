"""Secure audio upload handling and path-safe file storage."""

from __future__ import annotations

import re
from pathlib import Path
from uuid import uuid4

from fastapi import UploadFile

from app.ml.constants import ALLOWED_AUDIO_EXTENSIONS


class StorageValidationError(ValueError):
    """Raised when an uploaded file fails security, extension, or size checks."""


def sanitize_display_name(raw_name: str | None, fallback: str = "Voice Recording") -> str:
    """Strip directory paths and control characters for safe display titles."""
    if not raw_name:
        return fallback
    basename = Path(raw_name).name
    stem = Path(basename).stem
    cleaned = re.sub(r"[^\w\s\-\.\(\)]", "", stem).strip()
    return cleaned[:100] if cleaned else fallback


def resolve_safe_audio_path(upload_dir: Path, stored_filename: str) -> Path:
    """Resolve a stored audio filename strictly inside upload_dir."""
    base = upload_dir.resolve()
    candidate = (base / stored_filename).resolve()
    if not candidate.is_relative_to(base):
        raise StorageValidationError("Invalid audio storage path.")
    return candidate


async def save_validated_upload(
    upload_file: UploadFile,
    upload_dir: Path,
    max_size_bytes: int,
) -> tuple[str, str, Path, int]:
    """
    Validate extension and byte limit while streaming UploadFile to a UUID filename.
    Never trusts client-supplied filenames on disk.

    Returns:
        (recording_id, stored_filename, saved_path, size_bytes)
    """
    original_name = upload_file.filename or "recording.wav"
    ext = Path(original_name).suffix.lower()

    if ext not in ALLOWED_AUDIO_EXTENSIONS:
        raise StorageValidationError(
            f"Unsupported audio format '{ext or 'unknown'}'. Allowed formats: "
            f"{', '.join(sorted(ALLOWED_AUDIO_EXTENSIONS))}"
        )

    recording_id = str(uuid4())
    stored_filename = f"{recording_id}{ext}"
    upload_dir.mkdir(parents=True, exist_ok=True)
    target_path = resolve_safe_audio_path(upload_dir, stored_filename)

    total_bytes = 0
    chunk_size = 256 * 1024

    try:
        with target_path.open("wb") as out_f:
            while True:
                chunk = await upload_file.read(chunk_size)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_size_bytes:
                    raise StorageValidationError(
                        f"Audio file exceeds maximum allowed size of {max_size_bytes // (1024 * 1024)} MB."
                    )
                out_f.write(chunk)
    except Exception:
        if target_path.exists():
            target_path.unlink(missing_ok=True)
        raise

    if total_bytes == 0:
        target_path.unlink(missing_ok=True)
        raise StorageValidationError("Uploaded audio file is empty.")

    return recording_id, stored_filename, target_path, total_bytes
