"""Reproducible, memory-conscious EmoSense training pipeline with disk feature caching."""

from __future__ import annotations

import os

# Keep CPU thread usage controlled on resource-constrained machines before importing numerical libs
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import ctypes
from ctypes import wintypes
import json
import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from app.config import settings
from app.ml.audio_utils import (
    AudioValidationError,
    load_and_validate_audio,
)
from app.ml.constants import N_MFCC, TARGET_SAMPLE_RATE
from app.ml.dataset_loader import (
    AudioSampleRecord,
    create_speaker_independent_splits,
    describe_split,
    discover_datasets,
)
from app.ml.features import extract_svm_features
from app.ml.svm_model import train_svm_model

logger = logging.getLogger("echocare.train")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)


def _get_process_rss_mb() -> float:
    """Read current process Resident Set Size (RSS) in MB without external dependencies."""
    if os.name == "nt":
        try:
            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            k32.K32GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                wintypes.DWORD,
            ]
            k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL

            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            if k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
                return round(pmc.WorkingSetSize / (1024 * 1024), 2)
        except Exception:
            pass
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(usage / 1024.0, 2)
    except Exception:
        return -1.0


def _load_svm_feature_cache(cache_path: Path) -> dict[str, dict[str, Any]]:
    """Load cached SVM feature vectors keyed by normalized file path + file signature."""
    if not cache_path.exists():
        return {}
    try:
        data = np.load(cache_path, allow_pickle=False)
        keys = data["keys"].tolist()
        signatures = data["signatures"].tolist()
        features = data["features"]
        cache: dict[str, dict[str, Any]] = {}
        for k, sig, feat in zip(keys, signatures, features):
            cache[str(k)] = {"signature": str(sig), "feature": feat.astype(np.float32)}
        return cache
    except Exception as exc:
        logger.warning("Could not read feature cache (%s): %s. Rebuilding cache.", cache_path, exc)
        return {}


def _save_svm_feature_cache(cache_path: Path, cache: dict[str, dict[str, Any]]) -> None:
    """Persist extracted SVM feature vectors to disk to avoid redundant recalculation."""
    if not cache:
        return
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    keys = np.array(list(cache.keys()), dtype=str)
    signatures = np.array([cache[k]["signature"] for k in keys], dtype=str)
    features = np.stack([cache[k]["feature"] for k in keys]).astype(np.float32)
    np.savez_compressed(cache_path, keys=keys, signatures=signatures, features=features)


def _file_signature(path: Path) -> str:
    st = path.stat()
    return f"{st.st_size}:{int(st.st_mtime_ns)}:sr={TARGET_SAMPLE_RATE}:mfcc={N_MFCC}"


def _prepare_svm_features_sequential(
    records: Sequence[AudioSampleRecord],
    dataset_root: Path,
    cache: dict[str, dict[str, Any]],
    split_name: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, str]], int, int]:
    """
    Sequentially load and extract SVM features for a split using disk cache.
    Never retains raw audio arrays in RAM across files.
    """
    feats: list[np.ndarray] = []
    labels: list[str] = []
    speakers: list[str] = []
    corrupted: list[dict[str, str]] = []
    cache_hits = 0
    extracted_now = 0

    total = len(records)
    for idx, rec in enumerate(records, start=1):
        try:
            rel_key = str(rec.file_path.resolve().relative_to(dataset_root.resolve())).replace("\\", "/")
        except ValueError:
            rel_key = str(rec.file_path.resolve())

        sig = _file_signature(rec.file_path)
        cached_entry = cache.get(rel_key)

        if cached_entry is not None and cached_entry["signature"] == sig:
            feats.append(cached_entry["feature"])
            labels.append(rec.emotion)
            speakers.append(rec.speaker_id)
            cache_hits += 1
        else:
            try:
                samples, sr, _ = load_and_validate_audio(
                    rec.file_path,
                    target_sr=TARGET_SAMPLE_RATE,
                    min_duration_sec=0.25,
                    max_duration_sec=30.0,
                    min_rms_energy=settings.MIN_AUDIO_RMS_ENERGY,
                    min_peak_amplitude=settings.MIN_AUDIO_PEAK_AMPLITUDE,
                )
                feat_vec = extract_svm_features(samples, sample_rate=sr, n_mfcc=N_MFCC)
                del samples  # Release raw audio buffer immediately
                cache[rel_key] = {"signature": sig, "feature": feat_vec}
                feats.append(feat_vec)
                labels.append(rec.emotion)
                speakers.append(rec.speaker_id)
                extracted_now += 1
            except (AudioValidationError, Exception) as exc:
                logger.warning("Skipping unreadable audio '%s': %s", rec.file_path.name, exc)
                corrupted.append({"file": str(rec.file_path), "reason": str(exc)})

        if idx % 200 == 0 or idx == total:
            logger.info(
                "[%s] Processed %d/%d files (cache_hits=%d, newly_extracted=%d, rss_mb=%.1f)",
                split_name,
                idx,
                total,
                cache_hits,
                extracted_now,
                _get_process_rss_mb(),
            )

    if not feats:
        raise RuntimeError(f"No valid audio features extracted for split '{split_name}'.")

    return (
        np.stack(feats).astype(np.float32),
        np.array(labels),
        np.array(speakers),
        corrupted,
        cache_hits,
        extracted_now,
    )


def run_training_pipeline(
    dataset_dir: Path | None = None,
    datasets: Sequence[str] = ("ravdess", "crema_d"),
    models_to_train: Sequence[str] = ("svm",),
    epochs: int = 40,
    batch_size: int = 16,
    patience: int = 10,
    use_cache: bool = True,
    resume_cnn: bool = True,
) -> dict[str, object]:
    """Run dataset validation, speaker-independent splitting, cached feature extraction, and training."""
    root_dataset = dataset_dir or settings.DATASET_DIR
    logger.info("Scanning datasets %s under %s (initial rss_mb=%.1f)", list(datasets), root_dataset, _get_process_rss_mb())
    scan = discover_datasets(root_dataset, datasets=datasets)

    if not scan.records:
        raise FileNotFoundError(
            "No supported RAVDESS or CREMA-D audio files found.\n"
            f"Place RAVDESS speech .wav files under: {root_dataset / 'ravdess'}\n"
            f"Place CREMA-D .wav files under: {root_dataset / 'crema_d'}"
        )

    logger.info(
        "Discovered %d usable samples, rejected %d files. Imbalance report: %s",
        len(scan.records),
        len(scan.rejected_files),
        scan.imbalance_report,
    )

    train_rec, val_rec, test_rec = create_speaker_independent_splits(scan.records)

    split_metadata = {
        "datasets_requested": list(datasets),
        "total_accepted_samples": len(scan.records),
        "total_rejected_files": len(scan.rejected_files),
        "dataset_counts": scan.dataset_counts,
        "emotion_counts": scan.emotion_counts,
        "imbalance_report": scan.imbalance_report,
        "speaker_leakage_verified_disjoint": True,
        "splits": {
            "train": describe_split(train_rec),
            "validation": describe_split(val_rec),
            "test": describe_split(test_rec),
        },
        "train_samples": len(train_rec),
        "val_samples": len(val_rec),
        "test_samples": len(test_rec),
        "train_speakers": len({r.speaker_id for r in train_rec}),
        "val_speakers": len({r.speaker_id for r in val_rec}),
        "test_speakers": len({r.speaker_id for r in test_rec}),
    }

    settings.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = settings.REPORTS_DIR / "cache" / "svm_features_cache.npz"

    want_svm = "svm" in models_to_train
    want_cnn = "cnn" in models_to_train

    results: dict[str, object] = {"split_metadata": split_metadata}
    corrupted_all: list[dict[str, str]] = []

    if want_svm:
        cache = _load_svm_feature_cache(cache_path) if use_cache else {}
        X_svm_train, y_train, spk_train, corr_tr, hits_tr, ext_tr = _prepare_svm_features_sequential(
            train_rec, root_dataset, cache, "train"
        )
        X_svm_val, y_val, _spk_val, corr_va, hits_va, ext_va = _prepare_svm_features_sequential(
            val_rec, root_dataset, cache, "validation"
        )
        X_svm_test, y_test, _spk_test, corr_te, hits_te, ext_te = _prepare_svm_features_sequential(
            test_rec, root_dataset, cache, "test"
        )
        corrupted_all.extend(corr_tr + corr_va + corr_te)

        if use_cache and (ext_tr + ext_va + ext_te) > 0:
            _save_svm_feature_cache(cache_path, cache)
            logger.info("Saved %d total feature vectors to disk cache %s", len(cache), cache_path)

        split_metadata["feature_cache"] = {
            "cache_path": str(cache_path),
            "cache_hits": hits_tr + hits_va + hits_te,
            "newly_extracted": ext_tr + ext_va + ext_te,
            "corrupted_skipped": len(corrupted_all),
        }
        split_metadata["peak_rss_mb_after_extraction"] = _get_process_rss_mb()

        logger.info("Training SVM on %d samples (val=%d, test=%d)...", len(y_train), len(y_val), len(y_test))
        results["svm"] = train_svm_model(
            X_train=X_svm_train,
            y_train=y_train,
            X_val=X_svm_val,
            y_val=y_val,
            X_test=X_svm_test,
            y_test=y_test,
            model_output_path=settings.SVM_MODEL_PATH,
            metadata_output_path=settings.SVM_METADATA_PATH,
            reports_dir=settings.REPORTS_DIR,
            split_metadata=split_metadata,
            train_speakers=spk_train,
        )
        split_metadata["peak_rss_mb_after_svm_fit"] = _get_process_rss_mb()
        logger.info("SVM training finished. Peak RSS=%.1f MB", split_metadata["peak_rss_mb_after_svm_fit"])

    if want_cnn:
        from app.ml.cnn_dataset import (
            CachedSpectrogramDataset,
            estimate_cnn_cache_storage,
            prepare_cnn_spectrogram_cache,
        )
        from app.ml.cnn_model import train_cnn_from_datasets

        cnn_cache_dir = settings.REPORTS_DIR / "cache" / "cnn_spectrograms"
        storage_estimate = estimate_cnn_cache_storage(len(scan.records), cache_dir=cnn_cache_dir)
        logger.info("CNN spectrogram cache storage estimate: %s", storage_estimate)
        split_metadata["cnn_storage_estimate"] = storage_estimate

        tr_entries, tr_stats = prepare_cnn_spectrogram_cache(
            train_rec,
            dataset_root=root_dataset,
            cache_dir=cnn_cache_dir,
            min_rms_energy=settings.MIN_AUDIO_RMS_ENERGY,
            min_peak_amplitude=settings.MIN_AUDIO_PEAK_AMPLITUDE,
            use_cache=use_cache,
            split_name="train",
            rss_reader=_get_process_rss_mb,
        )
        va_entries, va_stats = prepare_cnn_spectrogram_cache(
            val_rec,
            dataset_root=root_dataset,
            cache_dir=cnn_cache_dir,
            min_rms_energy=settings.MIN_AUDIO_RMS_ENERGY,
            min_peak_amplitude=settings.MIN_AUDIO_PEAK_AMPLITUDE,
            use_cache=use_cache,
            split_name="validation",
            rss_reader=_get_process_rss_mb,
        )
        te_entries, te_stats = prepare_cnn_spectrogram_cache(
            test_rec,
            dataset_root=root_dataset,
            cache_dir=cnn_cache_dir,
            min_rms_energy=settings.MIN_AUDIO_RMS_ENERGY,
            min_peak_amplitude=settings.MIN_AUDIO_PEAK_AMPLITUDE,
            use_cache=use_cache,
            split_name="test",
            rss_reader=_get_process_rss_mb,
        )

        train_ds = CachedSpectrogramDataset(tr_entries)
        val_ds = CachedSpectrogramDataset(va_entries)
        test_ds = CachedSpectrogramDataset(te_entries)

        split_metadata["cnn_cache_stats"] = {
            "train": tr_stats,
            "validation": va_stats,
            "test": te_stats,
        }
        split_metadata["peak_rss_mb_after_cnn_cache"] = _get_process_rss_mb()

        results["cnn"] = train_cnn_from_datasets(
            train_dataset=train_ds,
            val_dataset=val_ds,
            test_dataset=test_ds,
            y_train_idx=train_ds.label_indices,
            y_val_labels=val_ds.labels,
            y_test_labels=test_ds.labels,
            model_output_path=settings.CNN_MODEL_PATH,
            metadata_output_path=settings.CNN_METADATA_PATH,
            reports_dir=settings.REPORTS_DIR,
            epochs=epochs,
            batch_size=batch_size,
            num_workers=0,
            pin_memory=False,
            patience=patience,
            split_metadata=split_metadata,
            checkpoint_path=settings.REPORTS_DIR / "cache" / "cnn_training_checkpoint.pt",
            resume=resume_cnn,
            rss_reader=_get_process_rss_mb,
        )
        split_metadata["peak_rss_mb_after_cnn_fit"] = _get_process_rss_mb()

    (settings.REPORTS_DIR / "dataset_scan_summary.json").write_text(
        json.dumps(
            {
                **split_metadata,
                "rejected_sample_examples": scan.rejected_files[:50],
                "corrupted_audio_examples": corrupted_all[:50],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train EmoSense SVM (and optionally CNN) emotion models.")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=settings.DATASET_DIR,
        help="Path containing ravdess/ and crema_d/ folders",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["ravdess", "crema_d"],
        default=["ravdess", "crema_d"],
        help="Which dataset(s) to include",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["svm", "cnn"],
        default=["svm"],
        help="Which model(s) to train (defaults to svm)",
    )
    parser.add_argument("--epochs", type=int, default=40, help="Max training epochs for CNN")
    parser.add_argument("--batch-size", type=int, default=16, help="Mini-batch size for CNN (default 16 for 8 GB RAM)")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience for CNN")
    parser.add_argument("--no-cache", action="store_true", help="Disable feature/spectrogram disk cache")
    parser.add_argument("--no-resume", action="store_true", help="Do not resume CNN from prior checkpoint")
    args = parser.parse_args()

    summary = run_training_pipeline(
        dataset_dir=args.dataset_dir,
        datasets=args.datasets,
        models_to_train=args.models,
        epochs=args.epochs,
        batch_size=args.batch_size,
        patience=args.patience,
        use_cache=not args.no_cache,
        resume_cnn=not args.no_resume,
    )
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
