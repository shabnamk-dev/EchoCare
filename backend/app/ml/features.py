"""Acoustic feature extraction for the EmoSense SVM classifier."""

from __future__ import annotations

import librosa
import numpy as np

from app.ml.audio_utils import normalize_audio
from app.ml.constants import FRAME_LENGTH, HOP_LENGTH, N_MFCC, TARGET_SAMPLE_RATE


def get_svm_feature_names(n_mfcc: int = N_MFCC) -> list[str]:
    """Return ordered feature names matching extract_svm_features output."""
    names: list[str] = []
    for i in range(1, n_mfcc + 1):
        names.append(f"mfcc_{i}_mean")
    for i in range(1, n_mfcc + 1):
        names.append(f"mfcc_{i}_std")
    for i in range(1, n_mfcc + 1):
        names.append(f"delta_mfcc_{i}_mean")
    for i in range(1, n_mfcc + 1):
        names.append(f"delta_mfcc_{i}_std")

    names.extend(
        [
            "pitch_mean",
            "pitch_std",
            "pitch_min",
            "pitch_max",
            "pitch_voiced_ratio",
            "zcr_mean",
            "zcr_std",
            "rms_mean",
            "rms_std",
            "rms_max",
        ]
    )
    return names


def extract_svm_features(
    samples: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
    n_mfcc: int = N_MFCC,
) -> np.ndarray:
    """
    Extract fixed-length acoustic feature vector for a speech segment:
    - MFCC (mean, std)
    - Delta MFCC (mean, std)
    - Pitch F0 statistics via YIN where available (mean, std, min, max, voiced ratio)
    - Zero-crossing rate (mean, std)
    - RMS energy (mean, std, max)

    Total dimension for n_mfcc=40: 40*4 + 5 + 2 + 3 = 170 features.
    """
    audio = normalize_audio(samples)

    # Ensure minimum length for STFT/delta calculations (at least 0.25s)
    min_samples = max(FRAME_LENGTH, int(0.25 * sample_rate))
    if len(audio) < min_samples:
        audio = np.pad(audio, (0, min_samples - len(audio)), mode="constant")

    # 1. MFCC and Delta MFCC statistics
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=n_mfcc,
        n_fft=FRAME_LENGTH,
        hop_length=HOP_LENGTH,
    )
    delta_mfcc = librosa.feature.delta(mfcc, mode="nearest")

    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)
    delta_mean = np.mean(delta_mfcc, axis=1)
    delta_std = np.std(delta_mfcc, axis=1)

    # 2. Pitch (F0) statistics using YIN (handles unvoiced/quiet frames safely)
    if float(np.max(np.abs(audio))) > 1e-5:
        try:
            f0 = librosa.yin(
                audio,
                fmin=50.0,
                fmax=500.0,
                sr=sample_rate,
                frame_length=FRAME_LENGTH,
                hop_length=HOP_LENGTH,
            )
            # YIN clips boundary unvoiced frames near fmin or fmax
            valid_f0 = f0[(np.isfinite(f0)) & (f0 > 55.0) & (f0 < 495.0)]
            if valid_f0.size > 0:
                pitch_mean = float(np.mean(valid_f0))
                pitch_std = float(np.std(valid_f0))
                pitch_min = float(np.min(valid_f0))
                pitch_max = float(np.max(valid_f0))
                pitch_voiced_ratio = float(valid_f0.size / max(1, f0.size))
            else:
                pitch_mean = pitch_std = pitch_min = pitch_max = pitch_voiced_ratio = 0.0
        except Exception:
            pitch_mean = pitch_std = pitch_min = pitch_max = pitch_voiced_ratio = 0.0
    else:
        pitch_mean = pitch_std = pitch_min = pitch_max = pitch_voiced_ratio = 0.0

    # 3. Zero-crossing rate
    zcr = librosa.feature.zero_crossing_rate(
        y=audio,
        frame_length=FRAME_LENGTH,
        hop_length=HOP_LENGTH,
    )[0]
    zcr_mean = float(np.mean(zcr))
    zcr_std = float(np.std(zcr))

    # 4. RMS energy
    rms = librosa.feature.rms(
        y=audio,
        frame_length=FRAME_LENGTH,
        hop_length=HOP_LENGTH,
    )[0]
    rms_mean = float(np.mean(rms))
    rms_std = float(np.std(rms))
    rms_max = float(np.max(rms))

    feature_vector = np.concatenate(
        [
            mfcc_mean,
            mfcc_std,
            delta_mean,
            delta_std,
            np.array(
                [
                    pitch_mean,
                    pitch_std,
                    pitch_min,
                    pitch_max,
                    pitch_voiced_ratio,
                    zcr_mean,
                    zcr_std,
                    rms_mean,
                    rms_std,
                    rms_max,
                ],
                dtype=np.float32,
            ),
        ]
    ).astype(np.float32)

    return np.nan_to_num(feature_vector, nan=0.0, posinf=0.0, neginf=0.0)
