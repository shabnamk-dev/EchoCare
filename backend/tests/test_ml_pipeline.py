"""Automated tests for EmoSense ML pipeline, audio validation, and MoodMirror."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.ml.audio_utils import (  # noqa: E402
    AudioValidationError,
    extract_log_mel_spectrogram,
    load_and_validate_audio,
    segment_audio_chronological,
)
from app.ml.cnn_model import EmoSenseCNNPredictor, train_cnn_model  # noqa: E402
from app.ml.constants import CNN_TARGET_FRAMES, N_MELS, TARGET_EMOTIONS, TARGET_SAMPLE_RATE  # noqa: E402
from app.ml.dataset_loader import (  # noqa: E402
    create_speaker_independent_splits,
    discover_datasets,
    parse_cremad_filename,
    parse_ravdess_filename,
)
from app.ml.emosense import EmoSenseEngine  # noqa: E402
from app.ml.features import extract_svm_features, get_svm_feature_names  # noqa: E402
from app.ml.moodmirror import run_moodmirror_analysis  # noqa: E402
from app.ml.svm_model import (  # noqa: E402
    EmoSenseSVMPredictor,
    ModelNotTrainedError,
    train_svm_model,
)


def _write_sine_wav(path: Path, freq_hz: float, duration_sec: float = 2.0, sr: int = 22050) -> None:
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    wave = (0.35 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wave, sr)


def test_dataset_label_mapping_and_rejection(tmp_path: Path) -> None:
    rav_dir = tmp_path / "ravdess" / "Actor_01"
    crema_dir = tmp_path / "crema_d"

    # Valid RAVDESS (05=Angry) and unsupported RAVDESS (02=Calm, 08=Surprised)
    _write_sine_wav(rav_dir / "03-01-05-01-01-01-01.wav", 220.0, 1.0)
    _write_sine_wav(rav_dir / "03-01-02-01-01-01-01.wav", 220.0, 1.0)
    _write_sine_wav(rav_dir / "03-01-08-01-01-01-01.wav", 220.0, 1.0)

    # Valid CREMA-D (HAP=Happy) and invalid CREMA-D (XYZ)
    _write_sine_wav(crema_dir / "1001_DFA_HAP_XX.wav", 330.0, 1.0)
    _write_sine_wav(crema_dir / "1001_DFA_XYZ_XX.wav", 330.0, 1.0)

    scan = discover_datasets(tmp_path)
    assert len(scan.records) == 2
    assert scan.dataset_counts["ravdess"] == 1
    assert scan.dataset_counts["crema_d"] == 1
    assert len(scan.rejected_files) == 3

    valid_rav = parse_ravdess_filename(rav_dir / "03-01-05-01-01-01-01.wav")
    assert hasattr(valid_rav, "emotion") and valid_rav.emotion == "Angry"

    valid_crema = parse_cremad_filename(crema_dir / "1001_DFA_HAP_XX.wav")
    assert hasattr(valid_crema, "emotion") and valid_crema.emotion == "Happy"


def test_speaker_independent_splits_prevent_leakage(tmp_path: Path) -> None:
    rav_dir = tmp_path / "ravdess"
    emotion_codes = ["01", "03", "04", "05", "06", "07"]
    for actor in range(1, 13):
        actor_str = f"{actor:02d}"
        for code in emotion_codes:
            _write_sine_wav(
                rav_dir / f"Actor_{actor_str}" / f"03-01-{code}-01-01-01-{actor_str}.wav",
                200.0 + actor * 10,
                1.0,
            )

    scan = discover_datasets(tmp_path)
    train_rec, val_rec, test_rec = create_speaker_independent_splits(scan.records)

    assert len(train_rec) > 0 and len(val_rec) > 0 and len(test_rec) > 0
    train_spk = {r.speaker_id for r in train_rec}
    val_spk = {r.speaker_id for r in val_rec}
    test_spk = {r.speaker_id for r in test_rec}

    assert train_spk.isdisjoint(val_spk)
    assert train_spk.isdisjoint(test_spk)
    assert val_spk.isdisjoint(test_spk)


def test_audio_validation_and_feature_extraction(tmp_path: Path) -> None:
    # Invalid text file disguised as .wav
    bad_wav = tmp_path / "corrupt.wav"
    bad_wav.write_text("not an audio file", encoding="utf-8")
    with pytest.raises(AudioValidationError):
        load_and_validate_audio(bad_wav)

    # Too short audio
    short_wav = tmp_path / "short.wav"
    _write_sine_wav(short_wav, 440.0, duration_sec=0.1, sr=16000)
    with pytest.raises(AudioValidationError):
        load_and_validate_audio(short_wav, min_duration_sec=0.5)

    # Valid 16kHz WAV gets resampled to 22050Hz
    good_wav = tmp_path / "good.wav"
    _write_sine_wav(good_wav, 260.0, duration_sec=3.5, sr=16000)
    samples, sr, duration = load_and_validate_audio(good_wav)
    assert sr == TARGET_SAMPLE_RATE
    assert 3.4 <= duration <= 3.6

    feats = extract_svm_features(samples, sr)
    assert feats.shape == (len(get_svm_feature_names()),)
    assert np.all(np.isfinite(feats))

    spec = extract_log_mel_spectrogram(samples, sr)
    assert spec.shape == (1, N_MELS, CNN_TARGET_FRAMES)
    assert np.all(np.isfinite(spec))


def test_missing_models_raise_clear_error_without_fake_predictions(tmp_path: Path) -> None:
    engine = EmoSenseEngine(
        svm_model_path=tmp_path / "missing_svm.joblib",
        svm_metadata_path=tmp_path / "missing_svm.json",
        cnn_model_path=tmp_path / "missing_cnn.pt",
        cnn_metadata_path=tmp_path / "missing_cnn.json",
    )
    status = engine.get_status()
    assert status["any_ready"] is False
    assert status["svm"]["available"] is False
    assert status["cnn"]["available"] is False

    samples = np.zeros(TARGET_SAMPLE_RATE, dtype=np.float32)
    with pytest.raises(ModelNotTrainedError):
        engine.predict_segment(samples, TARGET_SAMPLE_RATE)


def test_svm_cnn_training_inference_and_moodmirror_timeline(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    # Build synthetic training/val/test feature & spectrogram sets across all 6 target emotions
    n_train, n_val, n_test = 36, 12, 12
    feat_dim = len(get_svm_feature_names())

    def make_split(n: int):
        svm_x, cnn_x, y = [], [], []
        for i in range(n):
            cls_idx = i % len(TARGET_EMOTIONS)
            label = TARGET_EMOTIONS[cls_idx]
            base_feat = np.full(feat_dim, float(cls_idx), dtype=np.float32) + rng.normal(
                0, 0.25, size=feat_dim
            ).astype(np.float32)
            base_spec = np.full(
                (1, N_MELS, CNN_TARGET_FRAMES), float(cls_idx) * 0.4, dtype=np.float32
            ) + rng.normal(0, 0.15, size=(1, N_MELS, CNN_TARGET_FRAMES)).astype(np.float32)
            svm_x.append(base_feat)
            cnn_x.append(base_spec)
            y.append(label)
        return np.stack(svm_x), np.stack(cnn_x), np.array(y)

    X_svm_tr, X_cnn_tr, y_tr = make_split(n_train)
    X_svm_va, X_cnn_va, y_va = make_split(n_val)
    X_svm_te, X_cnn_te, y_te = make_split(n_test)

    svm_path = tmp_path / "svm.joblib"
    svm_meta = tmp_path / "svm_meta.json"
    cnn_path = tmp_path / "cnn.pt"
    cnn_meta = tmp_path / "cnn_meta.json"
    reports_dir = tmp_path / "reports"

    svm_report = train_svm_model(
        X_svm_tr, y_tr, X_svm_va, y_va, X_svm_te, y_te,
        model_output_path=svm_path,
        metadata_output_path=svm_meta,
        reports_dir=reports_dir,
        c_candidates=(1.0,),
    )
    assert svm_path.exists()
    assert (reports_dir / "svm_confusion_matrix.png").exists()
    assert "accuracy" in svm_report["test_metrics"]

    cnn_report = train_cnn_model(
        X_cnn_tr, y_tr, X_cnn_va, y_va, X_cnn_te, y_te,
        model_output_path=cnn_path,
        metadata_output_path=cnn_meta,
        reports_dir=reports_dir,
        epochs=2,
        batch_size=12,
    )
    assert cnn_path.exists()
    assert (reports_dir / "cnn_confusion_matrix.png").exists()
    assert (reports_dir / "cnn_training_history.png").exists()
    assert "f1_macro" in cnn_report["test_metrics"]

    # Verify independent predictors load & infer cleanly
    svm_pred = EmoSenseSVMPredictor(svm_path, svm_meta)
    cnn_pred = EmoSenseCNNPredictor(cnn_path, cnn_meta)
    assert svm_pred.is_available and cnn_pred.is_available

    engine = EmoSenseEngine(
        svm_model_path=svm_path,
        svm_metadata_path=svm_meta,
        cnn_model_path=cnn_path,
        cnn_metadata_path=cnn_meta,
    )

    # Verify MoodMirror chronological segmentation & timeline on a 5.5s signal and a 1.0s short signal
    long_wav = tmp_path / "long_clip.wav"
    _write_sine_wav(long_wav, 280.0, duration_sec=5.5, sr=TARGET_SAMPLE_RATE)
    samples_long, sr_long, _ = load_and_validate_audio(long_wav)
    segs = segment_audio_chronological(samples_long, sr_long)
    assert len(segs) >= 3
    assert all(segs[i].start_time < segs[i + 1].start_time for i in range(len(segs) - 1))

    mm = run_moodmirror_analysis(samples_long, sr_long, engine=engine)
    assert mm["segment_count"] == len(segs)
    assert mm["svm_summary"]["model"] == "SVM"
    assert mm["cnn_summary"]["model"] == "CNN"
    assert mm["model_comparison"]["both_available"] is True
    assert "disclaimer" in mm["wellbeing_reflection"]

    short_samples = samples_long[:TARGET_SAMPLE_RATE]
    mm_short = run_moodmirror_analysis(short_samples, sr_long, engine=engine)
    assert mm_short["segment_count"] == 1
