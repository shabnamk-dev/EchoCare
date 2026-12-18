"""Tests for disk-cached CNN Log-Mel spectrogram pipeline, lazy Dataset, and DataLoader."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.ml.audio_utils import extract_log_mel_spectrogram  # noqa: E402
from app.ml.cnn_dataset import (  # noqa: E402
    CachedSpectrogramDataset,
    EXPECTED_SPECTROGRAM_SHAPE,
    SpectrogramCacheError,
    build_cnn_dataloader,
    estimate_cnn_cache_storage,
    prepare_cnn_spectrogram_cache,
)
from app.ml.cnn_model import train_cnn_from_datasets  # noqa: E402
from app.ml.constants import (  # noqa: E402
    EMOTION_TO_INDEX,
    TARGET_EMOTIONS,
    TARGET_SAMPLE_RATE,
)
from app.ml.dataset_loader import (  # noqa: E402
    create_speaker_independent_splits,
    discover_datasets,
)


def _write_speech_wav(path: Path, freq_hz: float, duration_sec: float = 2.0) -> None:
    sr = TARGET_SAMPLE_RATE
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    wave = (0.25 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wave, sr)


def _build_synthetic_ravdess_tree(root: Path, n_actors: int = 8) -> Path:
    rav_dir = root / "ravdess"
    emotion_codes = ["01", "03", "04", "05", "06", "07"]
    for actor in range(1, n_actors + 1):
        actor_str = f"{actor:02d}"
        for idx, code in enumerate(emotion_codes):
            _write_speech_wav(
                rav_dir / f"Actor_{actor_str}" / f"03-01-{code}-01-01-01-{actor_str}.wav",
                freq_hz=180.0 + idx * 35.0 + actor * 5.0,
                duration_sec=1.6,
            )
    return root


def test_spectrogram_generation_dimensions_and_storage_estimate() -> None:
    sr = TARGET_SAMPLE_RATE
    t = np.linspace(0.0, 2.2, int(sr * 2.2), endpoint=False, dtype=np.float32)
    samples = (0.2 * np.sin(2.0 * np.pi * 240.0 * t)).astype(np.float32)

    spec = extract_log_mel_spectrogram(samples, sample_rate=sr)
    assert spec.shape == EXPECTED_SPECTROGRAM_SHAPE == (1, 64, 130)
    assert spec.dtype == np.float32
    assert np.all(np.isfinite(spec))

    est = estimate_cnn_cache_storage(8498)
    assert est["raw_bytes_per_sample"] == 1 * 64 * 130 * 4
    assert 260.0 <= est["estimated_raw_mb"] <= 280.0
    assert est["available_free_gb"] > 0


def test_cnn_cache_reuse_invalidation_dedup_and_corruption_recovery(tmp_path: Path) -> None:
    ds_root = _build_synthetic_ravdess_tree(tmp_path / "dataset", n_actors=4)
    scan = discover_datasets(ds_root, datasets=("ravdess",))
    records = scan.records
    assert len(records) == 24

    cache_dir = tmp_path / "cache" / "cnn_spectrograms"

    # 1. Initial cache generation + duplicate record deduplication
    duplicated_records = records + [records[0], records[1]]
    entries_1, stats_1 = prepare_cnn_spectrogram_cache(
        duplicated_records,
        dataset_root=ds_root,
        cache_dir=cache_dir,
        split_name="train",
    )
    assert stats_1["newly_generated"] == 24
    assert stats_1["cache_hits"] == 0
    assert stats_1["duplicates_skipped"] == 2
    assert len(entries_1) == 24

    # 2. Second run reuses 100% of valid cached spectrograms
    entries_2, stats_2 = prepare_cnn_spectrogram_cache(
        records,
        dataset_root=ds_root,
        cache_dir=cache_dir,
        split_name="train",
    )
    assert stats_2["cache_hits"] == 24
    assert stats_2["newly_generated"] == 0
    assert len(entries_2) == 24

    # 3. Missing & corrupted cache files are detected safely on Dataset read AND healed on cache prep
    missing_path = entries_2[0].cache_file
    missing_path.unlink()
    corrupt_path = entries_2[1].cache_file
    corrupt_path.write_bytes(b"corrupted-not-npy")
    wrong_shape_path = entries_2[2].cache_file
    np.save(wrong_shape_path, np.zeros((1, 32, 50), dtype=np.float32))

    dataset = CachedSpectrogramDataset(entries_2)
    with pytest.raises(SpectrogramCacheError, match="Missing"):
        _ = dataset[0]
    with pytest.raises(SpectrogramCacheError, match="Corrupted"):
        _ = dataset[1]
    with pytest.raises(SpectrogramCacheError, match="Unexpected spectrogram shape"):
        _ = dataset[2]

    # Cache preparation detects and regenerates the missing/corrupt entries cleanly
    entries_healed, stats_healed = prepare_cnn_spectrogram_cache(
        records,
        dataset_root=ds_root,
        cache_dir=cache_dir,
        split_name="train",
    )
    assert stats_healed["cache_hits"] == 21
    assert stats_healed["newly_generated"] == 3
    assert stats_healed["regenerated_stale_or_corrupt"] == 3
    healed_ds = CachedSpectrogramDataset(entries_healed)
    t0, y0 = healed_ds[0]
    assert tuple(t0.shape) == (1, 64, 130)
    assert t0.dtype == torch.float32
    assert int(y0.item()) == EMOTION_TO_INDEX[entries_healed[0].emotion]

    # 4. Cache invalidation when preprocessing metadata version/config changes
    manifest_path = cache_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["cache_config"]["preprocessing_version"] = "outdated_v0"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    entries_rebuilt, stats_rebuilt = prepare_cnn_spectrogram_cache(
        records,
        dataset_root=ds_root,
        cache_dir=cache_dir,
        split_name="train",
    )
    assert stats_rebuilt["invalidated_reason"] == "preprocessing_config_mismatch"
    assert stats_rebuilt["newly_generated"] == 24
    assert stats_rebuilt["cache_hits"] == 0
    assert len(entries_rebuilt) == 24


def test_lazy_dataset_speaker_splits_label_consistency_and_small_batch_training(
    tmp_path: Path,
) -> None:
    ds_root = _build_synthetic_ravdess_tree(tmp_path / "dataset", n_actors=10)
    scan = discover_datasets(ds_root, datasets=("ravdess",))
    train_rec, val_rec, test_rec = create_speaker_independent_splits(scan.records)

    cache_dir = tmp_path / "cache" / "cnn_spectrograms"
    tr_entries, _ = prepare_cnn_spectrogram_cache(train_rec, ds_root, cache_dir, split_name="train")
    va_entries, _ = prepare_cnn_spectrogram_cache(val_rec, ds_root, cache_dir, split_name="validation")
    te_entries, _ = prepare_cnn_spectrogram_cache(test_rec, ds_root, cache_dir, split_name="test")

    tr_ds = CachedSpectrogramDataset(tr_entries)
    va_ds = CachedSpectrogramDataset(va_entries)
    te_ds = CachedSpectrogramDataset(te_entries)

    # Verify zero speaker overlap across cached splits
    assert set(tr_ds.speakers).isdisjoint(set(va_ds.speakers))
    assert set(tr_ds.speakers).isdisjoint(set(te_ds.speakers))
    assert set(va_ds.speakers).isdisjoint(set(te_ds.speakers))

    # Verify consistent label mapping across all entries
    for entry in tr_entries + va_entries + te_entries:
        assert entry.emotion in TARGET_EMOTIONS
        assert entry.label_index == EMOTION_TO_INDEX[entry.emotion]

    # Verify Windows CPU DataLoader settings and batch shapes
    loader = build_cnn_dataloader(tr_ds, batch_size=4, shuffle=True, num_workers=0, pin_memory=False)
    assert loader.num_workers == 0
    assert loader.pin_memory is False

    xb, yb = next(iter(loader))
    assert xb.ndim == 4 and tuple(xb.shape[1:]) == (1, 64, 130)
    assert xb.dtype == torch.float32
    assert yb.dtype == torch.int64

    # Smoke test 1-epoch CNN training via lazy Dataset without np.stack in RAM
    cnn_model_path = tmp_path / "models" / "cnn_smoke.pt"
    cnn_meta_path = tmp_path / "models" / "cnn_smoke_meta.json"
    reports_dir = tmp_path / "reports"

    report = train_cnn_from_datasets(
        train_dataset=tr_ds,
        val_dataset=va_ds,
        test_dataset=te_ds,
        y_train_idx=tr_ds.label_indices,
        y_val_labels=va_ds.labels,
        y_test_labels=te_ds.labels,
        model_output_path=cnn_model_path,
        metadata_output_path=cnn_meta_path,
        reports_dir=reports_dir,
        epochs=2,
        batch_size=4,
        num_workers=0,
        pin_memory=False,
        checkpoint_path=tmp_path / "ckpt.pt",
        resume=False,
    )
    assert cnn_model_path.exists()
    assert cnn_meta_path.exists()
    assert (reports_dir / "cnn_confusion_matrix.png").exists()
    assert (reports_dir / "cnn_training_curves.png").exists()
    assert (reports_dir / "cnn_training_history.json").exists()
    assert (reports_dir / "cnn_classification_report.json").exists()
    assert report["total_epochs_run"] == 2
    assert "accuracy" in report["test_metrics"]

    # Verify resume from checkpoint advances smoothly to epoch 3
    report_resumed = train_cnn_from_datasets(
        train_dataset=tr_ds,
        val_dataset=va_ds,
        test_dataset=te_ds,
        y_train_idx=tr_ds.label_indices,
        y_val_labels=va_ds.labels,
        y_test_labels=te_ds.labels,
        model_output_path=cnn_model_path,
        metadata_output_path=cnn_meta_path,
        reports_dir=reports_dir,
        epochs=3,
        batch_size=4,
        num_workers=0,
        pin_memory=False,
        checkpoint_path=tmp_path / "ckpt.pt",
        resume=True,
    )
    assert report_resumed["total_epochs_run"] == 3
