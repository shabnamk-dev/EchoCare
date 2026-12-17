"""Dataset discovery, label mapping, and speaker-independent splitting for RAVDESS and CREMA-D."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from app.ml.constants import CREMAD_EMOTION_MAP, RAVDESS_EMOTION_MAP, TARGET_EMOTIONS


@dataclass(frozen=True)
class AudioSampleRecord:
    """Metadata for a single labeled audio clip from RAVDESS or CREMA-D."""

    file_path: Path
    dataset: str
    speaker_id: str
    raw_emotion_code: str
    emotion: str


@dataclass
class DatasetScanResult:
    """Summary of discovered, accepted, and rejected audio records."""

    records: list[AudioSampleRecord]
    rejected_files: list[dict[str, str]]
    dataset_counts: dict[str, int]
    emotion_counts: dict[str, int]
    imbalance_report: dict[str, Any]


def _is_git_lfs_pointer(file_path: Path) -> bool:
    """Detect Git LFS pointer stubs so they are never treated as audio files."""
    try:
        if file_path.stat().st_size > 1024:
            return False
        head = file_path.read_bytes()[:64]
        return head.startswith(b"version https://git-lfs.github.com/spec/")
    except OSError:
        return True


def parse_ravdess_filename(file_path: Path) -> AudioSampleRecord | tuple[str, str]:
    """
    Parse a RAVDESS speech filename:
    Modality-VocalChannel-Emotion-Intensity-Statement-Repetition-Actor.wav
    Only vocal_channel '01' (speech) is accepted; song ('02') and unsupported emotions are rejected.
    """
    parts = file_path.stem.split("-")
    if len(parts) != 7:
        return ("malformed", f"Expected 7 hyphen-separated fields, got {len(parts)}")

    modality, vocal_channel, emotion_code, _intensity, _stmt, _rep, actor_id = parts

    if modality != "03":
        return (modality, f"Unsupported RAVDESS modality '{modality}' (expected '03' audio-only speech)")

    # Strictly accept speech ('01') and exclude song ('02')
    if vocal_channel != "01":
        return (vocal_channel, f"Excluded non-speech RAVDESS vocal channel '{vocal_channel}'")

    if emotion_code not in RAVDESS_EMOTION_MAP:
        return (
            emotion_code,
            f"Unsupported RAVDESS emotion code '{emotion_code}' (only 01,03,04,05,06,07 map to target 6 classes)",
        )

    return AudioSampleRecord(
        file_path=file_path,
        dataset="ravdess",
        speaker_id=f"ravdess_{actor_id}",
        raw_emotion_code=emotion_code,
        emotion=RAVDESS_EMOTION_MAP[emotion_code],
    )


def parse_cremad_filename(file_path: Path) -> AudioSampleRecord | tuple[str, str]:
    """
    Parse a CREMA-D filename: ActorID_Sentence_Emotion_Level.wav
    Returns AudioSampleRecord if valid & supported, else (raw_code_or_reason, rejection_reason).
    """
    parts = file_path.stem.split("_")
    if len(parts) < 4:
        return ("malformed", f"Expected at least 4 underscore-separated fields, got {len(parts)}")

    actor_id = parts[0]
    emotion_code = parts[2].upper()

    if emotion_code not in CREMAD_EMOTION_MAP:
        return (
            emotion_code,
            f"Unsupported CREMA-D emotion code '{emotion_code}'",
        )

    return AudioSampleRecord(
        file_path=file_path,
        dataset="crema_d",
        speaker_id=f"cremad_{actor_id}",
        raw_emotion_code=emotion_code,
        emotion=CREMAD_EMOTION_MAP[emotion_code],
    )


def summarize_class_imbalance(emotion_counts: dict[str, int]) -> dict[str, Any]:
    """Analyze class distribution and imbalance ratio across the 6 target emotions."""
    present_counts = [c for c in emotion_counts.values() if c > 0]
    missing_classes = [label for label, count in emotion_counts.items() if count == 0]
    if not present_counts:
        return {
            "total": 0,
            "min_count": 0,
            "max_count": 0,
            "imbalance_ratio": None,
            "is_imbalanced": False,
            "missing_classes": TARGET_EMOTIONS,
        }

    min_c = min(present_counts)
    max_c = max(present_counts)
    ratio = round(max_c / max(1, min_c), 3)
    return {
        "total": sum(emotion_counts.values()),
        "min_count": min_c,
        "max_count": max_c,
        "imbalance_ratio": ratio,
        "is_imbalanced": ratio > 1.25 or bool(missing_classes),
        "missing_classes": missing_classes,
    }


def discover_datasets(
    dataset_root: Path,
    datasets: Sequence[str] = ("ravdess", "crema_d"),
) -> DatasetScanResult:
    """
    Scan dataset_root/ravdess and dataset_root/crema_d for valid .wav files,
    map supported emotion labels, and explicitly reject Git LFS pointers and unsupported labels.
    """
    records: list[AudioSampleRecord] = []
    rejected_files: list[dict[str, str]] = []
    dataset_counts: dict[str, int] = {ds: 0 for ds in datasets}
    emotion_counts: dict[str, int] = {label: 0 for label in TARGET_EMOTIONS}

    for ds_name in datasets:
        ds_dir = dataset_root / ds_name
        if not ds_dir.exists():
            continue

        parser = parse_ravdess_filename if ds_name == "ravdess" else parse_cremad_filename
        wav_files = sorted(ds_dir.rglob("*.wav"))

        for wav_path in wav_files:
            if wav_path.stat().st_size == 0:
                rejected_files.append(
                    {"file": str(wav_path), "dataset": ds_name, "code": "empty", "reason": "Empty 0-byte file"}
                )
                continue

            if _is_git_lfs_pointer(wav_path):
                rejected_files.append(
                    {
                        "file": str(wav_path),
                        "dataset": ds_name,
                        "code": "lfs_pointer",
                        "reason": "File is a Git LFS pointer stub, not actual audio data",
                    }
                )
                continue

            parsed = parser(wav_path)
            if isinstance(parsed, AudioSampleRecord):
                records.append(parsed)
                dataset_counts[ds_name] = dataset_counts.get(ds_name, 0) + 1
                emotion_counts[parsed.emotion] = emotion_counts.get(parsed.emotion, 0) + 1
            else:
                raw_code, reason = parsed
                rejected_files.append(
                    {
                        "file": str(wav_path),
                        "dataset": ds_name,
                        "code": raw_code,
                        "reason": reason,
                    }
                )

    imbalance_report = summarize_class_imbalance(emotion_counts)
    return DatasetScanResult(
        records=records,
        rejected_files=rejected_files,
        dataset_counts=dataset_counts,
        emotion_counts=emotion_counts,
        imbalance_report=imbalance_report,
    )


def describe_split(records: Sequence[AudioSampleRecord]) -> dict[str, Any]:
    """Summarize sample counts, speaker IDs, datasets, and emotions in a split."""
    speakers = sorted({r.speaker_id for r in records})
    by_dataset = dict(Counter(r.dataset for r in records))
    by_emotion = {label: 0 for label in TARGET_EMOTIONS}
    for r in records:
        by_emotion[r.emotion] = by_emotion.get(r.emotion, 0) + 1
    return {
        "sample_count": len(records),
        "speaker_count": len(speakers),
        "speakers": speakers,
        "dataset_counts": by_dataset,
        "emotion_counts": by_emotion,
    }


def create_speaker_independent_splits(
    records: Sequence[AudioSampleRecord],
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42,
) -> tuple[list[AudioSampleRecord], list[AudioSampleRecord], list[AudioSampleRecord]]:
    """
    Partition records into speaker-independent train, validation, and test splits.
    Guarantees zero speaker overlap across any pair of splits.
    """
    if len(records) < 10:
        raise ValueError(
            f"Insufficient samples ({len(records)}) to create speaker-independent train/val/test splits."
        )

    speakers = np.array([r.speaker_id for r in records])
    unique_speakers = np.unique(speakers)
    if len(unique_speakers) < 3:
        raise ValueError(
            f"At least 3 unique speakers are required for train/val/test splits (found {len(unique_speakers)})."
        )

    indices = np.arange(len(records))
    y_dummy = np.array([r.emotion for r in records])

    # Split 1: separate test speakers
    gss_test = GroupShuffleSplit(n_splits=1, test_size=test_ratio, random_state=random_state)
    train_val_idx, test_idx = next(gss_test.split(indices, y_dummy, groups=speakers))

    # Split 2: separate validation speakers from remaining speakers
    remaining_val_ratio = val_ratio / max(1e-6, (1.0 - test_ratio))
    remaining_speakers = speakers[train_val_idx]
    gss_val = GroupShuffleSplit(
        n_splits=1, test_size=remaining_val_ratio, random_state=random_state + 1
    )
    rel_train_idx, rel_val_idx = next(
        gss_val.split(train_val_idx, y_dummy[train_val_idx], groups=remaining_speakers)
    )

    train_idx = train_val_idx[rel_train_idx]
    val_idx = train_val_idx[rel_val_idx]

    train_records = [records[int(i)] for i in train_idx]
    val_records = [records[int(i)] for i in val_idx]
    test_records = [records[int(i)] for i in test_idx]

    # Strict speaker-leakage assertion
    train_spk = {r.speaker_id for r in train_records}
    val_spk = {r.speaker_id for r in val_records}
    test_spk = {r.speaker_id for r in test_records}

    assert train_spk.isdisjoint(val_spk), "Speaker leakage detected between train and val!"
    assert train_spk.isdisjoint(test_spk), "Speaker leakage detected between train and test!"
    assert val_spk.isdisjoint(test_spk), "Speaker leakage detected between val and test!"

    return train_records, val_records, test_records
