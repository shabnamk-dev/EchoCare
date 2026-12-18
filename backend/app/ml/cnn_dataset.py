"""Disk-cached Log-Mel spectrogram store and lazy-loading PyTorch Dataset for EmoSense CNN."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from app.ml.audio_utils import (
    AudioValidationError,
    DEFAULT_MIN_PEAK_AMPLITUDE,
    DEFAULT_MIN_RMS_ENERGY,
    extract_log_mel_spectrogram,
    load_and_validate_audio,
)
from app.ml.constants import (
    CNN_HOP_LENGTH,
    CNN_N_FFT,
    CNN_TARGET_DURATION_SEC,
    CNN_TARGET_FRAMES,
    EMOTION_TO_INDEX,
    N_MELS,
    TARGET_SAMPLE_RATE,
)
from app.ml.dataset_loader import AudioSampleRecord

logger = logging.getLogger("echocare.cnn_cache")

PREPROCESSING_VERSION = "log_mel_v1"
EXPECTED_SPECTROGRAM_SHAPE = (1, N_MELS, CNN_TARGET_FRAMES)


class SpectrogramCacheError(RuntimeError):
    """Raised when a cached spectrogram entry is missing, unreadable, or corrupted."""


def get_spectrogram_cache_config() -> dict[str, Any]:
    """Return canonical preprocessing metadata used to validate cache compatibility."""
    return {
        "preprocessing_version": PREPROCESSING_VERSION,
        "target_sample_rate": TARGET_SAMPLE_RATE,
        "target_duration_sec": CNN_TARGET_DURATION_SEC,
        "n_mels": N_MELS,
        "n_fft": CNN_N_FFT,
        "hop_length": CNN_HOP_LENGTH,
        "target_frames": CNN_TARGET_FRAMES,
        "shape": list(EXPECTED_SPECTROGRAM_SHAPE),
        "dtype": "float32",
        "normalization": "per_sample_zscore",
    }


def estimate_cnn_cache_storage(
    num_samples: int,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """
    Estimate disk storage requirements for caching (1, 64, 130) float32 .npy spectrograms
    and compare against available free space on the target drive.
    """
    npy_header_overhead = 128
    raw_tensor_bytes = int(np.prod(EXPECTED_SPECTROGRAM_SHAPE) * np.dtype(np.float32).itemsize)
    bytes_per_file = raw_tensor_bytes + npy_header_overhead
    cluster_size = 4096
    aligned_per_file = ((bytes_per_file + cluster_size - 1) // cluster_size) * cluster_size

    raw_total_mb = round((num_samples * bytes_per_file) / (1024 * 1024), 2)
    disk_total_mb = round((num_samples * aligned_per_file) / (1024 * 1024), 2)
    manifest_overhead_mb = round(max(0.1, (num_samples * 320) / (1024 * 1024)), 2)

    check_path = cache_dir if (cache_dir and cache_dir.exists()) else Path.cwd()
    free_gb = round(shutil.disk_usage(check_path).free / (1024 ** 3), 2)

    return {
        "num_samples": num_samples,
        "spectrogram_shape": list(EXPECTED_SPECTROGRAM_SHAPE),
        "dtype": "float32",
        "raw_bytes_per_sample": raw_tensor_bytes,
        "estimated_raw_mb": raw_total_mb,
        "estimated_disk_mb_with_clusters": round(disk_total_mb + manifest_overhead_mb, 2),
        "available_free_gb": free_gb,
        "fits_comfortably": (disk_total_mb + manifest_overhead_mb) < (free_gb * 1024 * 0.5),
    }


@dataclass(frozen=True)
class SpectrogramCacheEntry:
    """Lightweight metadata pointer to a single cached Log-Mel spectrogram on disk."""

    sample_id: str
    cache_file: Path
    emotion: str
    label_index: int
    speaker_id: str
    dataset: str
    file_signature: str


def _compute_sample_id(file_path: Path, dataset_root: Path) -> str:
    try:
        return str(file_path.resolve().relative_to(dataset_root.resolve())).replace("\\", "/")
    except ValueError:
        return str(file_path.resolve()).replace("\\", "/")


def _compute_file_signature(
    file_path: Path,
    min_rms_energy: float,
    min_peak_amplitude: float,
) -> str:
    st = file_path.stat()
    return f"{st.st_size}:{int(st.st_mtime_ns)}:rms={min_rms_energy}:pk={min_peak_amplitude}"


def _cache_filename_for_sample(sample_id: str) -> str:
    digest = hashlib.sha1(sample_id.encode("utf-8")).hexdigest()[:24]
    return f"{digest}.npy"


def _is_valid_cached_npy(npy_path: Path) -> bool:
    """Check quickly that a cached .npy exists, is readable, and matches expected shape & dtype."""
    if not npy_path.exists() or not npy_path.is_file() or npy_path.stat().st_size < 128:
        return False
    try:
        arr = np.load(npy_path, mmap_mode="r", allow_pickle=False)
        if tuple(arr.shape) != EXPECTED_SPECTROGRAM_SHAPE or arr.dtype != np.float32:
            return False
        # Verify full array is readable and finite
        return bool(np.all(np.isfinite(arr)))
    except Exception:
        return False


def _save_npy_atomic(target_path: Path, array: np.ndarray) -> None:
    """Write float32 spectrogram safely via temporary file replacement."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(".tmp.npy")
    np.save(tmp_path, np.ascontiguousarray(array, dtype=np.float32), allow_pickle=False)
    os.replace(tmp_path, target_path)


def prepare_cnn_spectrogram_cache(
    records: Sequence[AudioSampleRecord],
    dataset_root: Path,
    cache_dir: Path,
    min_rms_energy: float = DEFAULT_MIN_RMS_ENERGY,
    min_peak_amplitude: float = DEFAULT_MIN_PEAK_AMPLITUDE,
    use_cache: bool = True,
    split_name: str = "dataset",
    rss_reader: Any | None = None,
) -> tuple[list[SpectrogramCacheEntry], dict[str, Any]]:
    """
    Sequentially extract and cache (1, 64, 130) float32 Log-Mel spectrograms to disk.
    Reuses valid entries matching file signature + preprocessing metadata, regenerates
    stale/missing/corrupted cache entries, and avoids duplicate sample IDs.
    """
    specs_dir = cache_dir / "specs"
    manifest_path = cache_dir / "manifest.json"
    expected_config = get_spectrogram_cache_config()

    cache_dir.mkdir(parents=True, exist_ok=True)
    specs_dir.mkdir(parents=True, exist_ok=True)

    existing_entries: dict[str, dict[str, Any]] = {}
    config_valid = False
    invalidated_reason: str | None = None

    if use_cache and manifest_path.exists():
        try:
            manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest_data.get("cache_config") == expected_config:
                existing_entries = dict(manifest_data.get("entries", {}))
                config_valid = True
            else:
                invalidated_reason = "preprocessing_config_mismatch"
                logger.info(
                    "CNN spectrogram cache metadata changed; regenerating entries under %s.",
                    cache_dir,
                )
        except Exception as exc:
            invalidated_reason = f"manifest_corrupted: {exc}"
            logger.warning("Could not parse CNN cache manifest (%s); rebuilding.", exc)

    entries_out: list[SpectrogramCacheEntry] = []
    manifest_entries_updated: dict[str, dict[str, Any]] = dict(existing_entries) if config_valid else {}
    seen_sample_ids: set[str] = set()

    cache_hits = 0
    newly_generated = 0
    regenerated_stale_or_corrupt = 0
    duplicates_skipped = 0
    corrupted_audio: list[dict[str, str]] = []

    total = len(records)
    for idx, rec in enumerate(records, start=1):
        sample_id = _compute_sample_id(rec.file_path, dataset_root)
        if sample_id in seen_sample_ids:
            duplicates_skipped += 1
            continue
        seen_sample_ids.add(sample_id)

        sig = _compute_file_signature(rec.file_path, min_rms_energy, min_peak_amplitude)
        rel_npy_name = _cache_filename_for_sample(sample_id)
        npy_path = specs_dir / rel_npy_name

        prior_meta = existing_entries.get(sample_id) if config_valid else None
        is_hit = (
            use_cache
            and prior_meta is not None
            and prior_meta.get("file_signature") == sig
            and prior_meta.get("emotion") == rec.emotion
            and prior_meta.get("speaker_id") == rec.speaker_id
            and _is_valid_cached_npy(npy_path)
        )

        if is_hit:
            cache_hits += 1
        else:
            if prior_meta is not None or npy_path.exists():
                regenerated_stale_or_corrupt += 1
            try:
                samples, sr, _ = load_and_validate_audio(
                    rec.file_path,
                    target_sr=TARGET_SAMPLE_RATE,
                    min_duration_sec=0.25,
                    max_duration_sec=30.0,
                    min_rms_energy=min_rms_energy,
                    min_peak_amplitude=min_peak_amplitude,
                )
                spec = extract_log_mel_spectrogram(samples, sample_rate=sr)
                del samples  # Release raw audio array immediately
                _save_npy_atomic(npy_path, spec)
                del spec
                newly_generated += 1
            except (AudioValidationError, Exception) as exc:
                logger.warning("Skipping unreadable audio for CNN '%s': %s", rec.file_path.name, exc)
                corrupted_audio.append({"file": str(rec.file_path), "reason": str(exc)})
                continue

        label_index = EMOTION_TO_INDEX[rec.emotion]
        entry = SpectrogramCacheEntry(
            sample_id=sample_id,
            cache_file=npy_path,
            emotion=rec.emotion,
            label_index=label_index,
            speaker_id=rec.speaker_id,
            dataset=rec.dataset,
            file_signature=sig,
        )
        entries_out.append(entry)
        manifest_entries_updated[sample_id] = {
            "cache_rel_path": f"specs/{rel_npy_name}",
            "emotion": rec.emotion,
            "label_index": label_index,
            "speaker_id": rec.speaker_id,
            "dataset": rec.dataset,
            "file_signature": sig,
        }

        if idx % 250 == 0 or idx == total:
            rss_str = f", rss_mb={rss_reader()}" if rss_reader else ""
            logger.info(
                "[CNN cache:%s] %d/%d (hits=%d, generated=%d, regenerated=%d%s)",
                split_name,
                idx,
                total,
                cache_hits,
                newly_generated,
                regenerated_stale_or_corrupt,
                rss_str,
            )

    manifest_payload = {
        "cache_config": expected_config,
        "entry_count": len(manifest_entries_updated),
        "entries": manifest_entries_updated,
    }
    tmp_manifest = manifest_path.with_suffix(".tmp.json")
    tmp_manifest.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
    os.replace(tmp_manifest, manifest_path)

    stats = {
        "split": split_name,
        "usable_entries": len(entries_out),
        "cache_hits": cache_hits,
        "newly_generated": newly_generated,
        "regenerated_stale_or_corrupt": regenerated_stale_or_corrupt,
        "duplicates_skipped": duplicates_skipped,
        "corrupted_audio_skipped": len(corrupted_audio),
        "invalidated_reason": invalidated_reason,
        "manifest_path": str(manifest_path),
    }
    return entries_out, stats


class CachedSpectrogramDataset(Dataset):
    """
    Memory-efficient PyTorch Dataset that loads individual float32 .npy
    Log-Mel spectrograms on demand instead of holding the full dataset in RAM.
    """

    def __init__(self, entries: Sequence[SpectrogramCacheEntry]) -> None:
        deduped: list[SpectrogramCacheEntry] = []
        seen: set[str] = set()
        for item in entries:
            if item.sample_id in seen:
                continue
            seen.add(item.sample_id)
            deduped.append(item)

        self.entries: list[SpectrogramCacheEntry] = deduped
        self.labels: np.ndarray = np.array([e.emotion for e in self.entries])
        self.label_indices: np.ndarray = np.array(
            [e.label_index for e in self.entries], dtype=np.int64
        )
        self.speakers: np.ndarray = np.array([e.speaker_id for e in self.entries])

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        entry = self.entries[index]
        path = entry.cache_file

        if not path.exists() or not path.is_file():
            raise SpectrogramCacheError(
                f"Missing cached spectrogram file for '{entry.sample_id}': {path}"
            )

        try:
            arr = np.load(path, allow_pickle=False)
        except Exception as exc:
            raise SpectrogramCacheError(
                f"Corrupted or unreadable spectrogram cache file '{path}': {exc}"
            ) from exc

        if tuple(arr.shape) != EXPECTED_SPECTROGRAM_SHAPE:
            raise SpectrogramCacheError(
                f"Unexpected spectrogram shape {tuple(arr.shape)} in '{path}', expected {EXPECTED_SPECTROGRAM_SHAPE}"
            )

        if arr.dtype != np.float32:
            arr = arr.astype(np.float32)

        if not np.all(np.isfinite(arr)):
            raise SpectrogramCacheError(
                f"Cached spectrogram '{path}' contains non-finite values."
            )

        if not arr.flags["C_CONTIGUOUS"]:
            arr = np.ascontiguousarray(arr, dtype=np.float32)

        tensor = torch.from_numpy(arr)
        label_tensor = torch.tensor(entry.label_index, dtype=torch.long)
        return tensor, label_tensor


def build_cnn_dataloader(
    dataset: Dataset,
    batch_size: int = 16,
    shuffle: bool = False,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> DataLoader:
    """Create a CPU-safe DataLoader configured for Windows and 8 GB RAM constraints."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
