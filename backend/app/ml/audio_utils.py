"""Audio loading, validation, chronological segmentation, and spectrogram utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import librosa
import numpy as np
import soundfile as sf

from app.ml.constants import (
    ALLOWED_AUDIO_EXTENSIONS,
    CNN_HOP_LENGTH,
    CNN_N_FFT,
    CNN_TARGET_DURATION_SEC,
    CNN_TARGET_FRAMES,
    N_MELS,
    SEGMENT_HOP_SEC,
    SEGMENT_WINDOW_SEC,
    TARGET_SAMPLE_RATE,
)


DEFAULT_MIN_RMS_ENERGY: float = 1e-4
DEFAULT_MIN_PEAK_AMPLITUDE: float = 1e-3


class AudioValidationError(ValueError):
    """Raised when an uploaded or input audio file fails validation or decoding."""


@dataclass(frozen=True)
class AudioSegment:
    """Represents a chronological slice of mono audio."""

    segment_index: int
    start_time: float
    end_time: float
    samples: np.ndarray
    sample_rate: int


def _decode_with_pyav(file_path: Path) -> Tuple[np.ndarray, int]:
    """Decode compressed/container audio formats (mp3, webm, m4a, etc.) using PyAV."""
    try:
        import av  # type: ignore
    except ImportError as exc:
        raise AudioValidationError(
            "Compressed audio decoding requires PyAV (av). Please upload a WAV/FLAC/OGG file or install av."
        ) from exc

    chunks: list[np.ndarray] = []
    sample_rate: int | None = None

    try:
        with av.open(str(file_path)) as container:
            audio_streams = [s for s in container.streams if s.type == "audio"]
            if not audio_streams:
                raise AudioValidationError("File does not contain an audio stream.")
            stream = audio_streams[0]
            resampler = av.audio.resampler.AudioResampler(
                format="fltp",
                layout="mono",
                rate=TARGET_SAMPLE_RATE,
            )
            sample_rate = TARGET_SAMPLE_RATE

            for frame in container.decode(stream):
                resampled_frames = resampler.resample(frame)
                if not isinstance(resampled_frames, list):
                    resampled_frames = [resampled_frames]
                for rframe in resampled_frames:
                    arr = rframe.to_ndarray()
                    if arr.ndim == 2:
                        arr = arr.mean(axis=0)
                    chunks.append(arr.astype(np.float32))

            # Flush resampler
            for rframe in resampler.resample(None):
                arr = rframe.to_ndarray()
                if arr.ndim == 2:
                    arr = arr.mean(axis=0)
                chunks.append(arr.astype(np.float32))
    except AudioValidationError:
        raise
    except Exception as exc:
        raise AudioValidationError(f"Unable to decode audio file: {exc}") from exc

    if not chunks or sample_rate is None:
        raise AudioValidationError("Decoded audio stream is empty.")

    audio = np.concatenate(chunks).astype(np.float32)
    return audio, sample_rate


def validate_audio_signal_energy(
    samples: np.ndarray,
    min_rms_energy: float = DEFAULT_MIN_RMS_ENERGY,
    min_peak_amplitude: float = DEFAULT_MIN_PEAK_AMPLITUDE,
) -> tuple[float, float]:
    """
    Validate that audio is finite, non-empty, and not completely silent or near-silent.
    Thresholds are tuned to reject dead/muted recordings while preserving quiet speech.
    """
    if samples.size == 0 or not np.all(np.isfinite(samples)):
        raise AudioValidationError("Audio contains invalid or non-finite sample data.")

    peak = float(np.max(np.abs(samples)))
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))

    if peak <= 1e-6 or rms <= 1e-7:
        raise AudioValidationError(
            "Audio recording is completely silent. Please provide a recording with audible speech."
        )

    if (rms < min_rms_energy and peak < min_peak_amplitude) or rms < (min_rms_energy * 0.25):
        raise AudioValidationError(
            f"Audio recording is near-silent (rms={rms:.6f}, peak={peak:.6f}) and lacks sufficient speech energy."
        )

    return rms, peak


def load_and_validate_audio(
    file_path: Path,
    target_sr: int = TARGET_SAMPLE_RATE,
    min_duration_sec: float = 0.5,
    max_duration_sec: float = 180.0,
    min_rms_energy: float = DEFAULT_MIN_RMS_ENERGY,
    min_peak_amplitude: float = DEFAULT_MIN_PEAK_AMPLITUDE,
    check_silence: bool = True,
) -> Tuple[np.ndarray, int, float]:
    """
    Load an audio file, convert to mono at target_sr, and validate duration & integrity.

    Returns:
        (samples_float32, sample_rate, duration_seconds)
    """
    if not file_path.exists() or not file_path.is_file():
        raise AudioValidationError("Audio file does not exist.")

    ext = file_path.suffix.lower()
    if ext not in ALLOWED_AUDIO_EXTENSIONS:
        raise AudioValidationError(
            f"Unsupported audio extension '{ext}'. Allowed: {', '.join(sorted(ALLOWED_AUDIO_EXTENSIONS))}"
        )

    if file_path.stat().st_size == 0:
        raise AudioValidationError("Uploaded audio file is empty.")

    audio: np.ndarray | None = None
    orig_sr: int | None = None

    # Prefer soundfile for lossless/standard formats (wav, flac, ogg)
    if ext in {".wav", ".flac", ".ogg"}:
        try:
            data, sr = sf.read(str(file_path), dtype="float32", always_2d=False)
            audio = np.asarray(data, dtype=np.float32)
            orig_sr = int(sr)
        except Exception:
            audio = None
            orig_sr = None

    # Fallback to PyAV for webm, mp3, m4a, or unusual encodings
    if audio is None or orig_sr is None:
        audio, orig_sr = _decode_with_pyav(file_path)

    if audio.ndim > 1:
        audio = np.mean(audio, axis=-1, dtype=np.float32)

    audio = np.asarray(audio, dtype=np.float32).flatten()

    if audio.size == 0 or not np.all(np.isfinite(audio)):
        raise AudioValidationError("Audio contains invalid or empty sample data.")

    if orig_sr != target_sr:
        audio = librosa.resample(audio, orig_sr=orig_sr, target_sr=target_sr).astype(np.float32)

    duration_sec = float(len(audio) / target_sr)

    if duration_sec < min_duration_sec:
        raise AudioValidationError(
            f"Audio duration ({duration_sec:.2f}s) is shorter than minimum allowed ({min_duration_sec:.2f}s)."
        )
    if duration_sec > max_duration_sec:
        raise AudioValidationError(
            f"Audio duration ({duration_sec:.2f}s) exceeds maximum allowed ({max_duration_sec:.2f}s)."
        )

    if check_silence:
        validate_audio_signal_energy(
            audio,
            min_rms_energy=min_rms_energy,
            min_peak_amplitude=min_peak_amplitude,
        )

    return audio, target_sr, duration_sec


def normalize_audio(samples: np.ndarray) -> np.ndarray:
    """Peak-normalize audio safely without amplifying pure silence."""
    peak = float(np.max(np.abs(samples))) if samples.size > 0 else 0.0
    if peak > 1e-6:
        return (samples / peak).astype(np.float32)
    return samples.astype(np.float32)


def segment_audio_chronological(
    samples: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
    window_sec: float = SEGMENT_WINDOW_SEC,
    hop_sec: float = SEGMENT_HOP_SEC,
    min_tail_sec: float = 0.5,
) -> list[AudioSegment]:
    """
    Slice audio into chronological overlapping windows for MoodMirror.
    Short recordings (<= window_sec) produce a single segment covering the full audio.
    """
    total_samples = len(samples)
    total_duration = total_samples / float(sample_rate)
    window_samples = max(1, int(round(window_sec * sample_rate)))
    hop_samples = max(1, int(round(hop_sec * sample_rate)))
    min_tail_samples = max(1, int(round(min_tail_sec * sample_rate)))

    if total_samples <= window_samples:
        return [
            AudioSegment(
                segment_index=0,
                start_time=0.0,
                end_time=round(total_duration, 3),
                samples=samples,
                sample_rate=sample_rate,
            )
        ]

    segments: list[AudioSegment] = []
    start = 0
    idx = 0

    while start < total_samples:
        end = min(start + window_samples, total_samples)
        slice_len = end - start

        # Avoid creating a tiny noisy fragment at the end if already covered mostly by prior window
        if idx > 0 and slice_len < min_tail_samples:
            break

        segments.append(
            AudioSegment(
                segment_index=idx,
                start_time=round(start / float(sample_rate), 3),
                end_time=round(end / float(sample_rate), 3),
                samples=samples[start:end],
                sample_rate=sample_rate,
            )
        )
        idx += 1

        if end >= total_samples:
            break
        start += hop_samples

    return segments


def extract_log_mel_spectrogram(
    samples: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
    n_mels: int = N_MELS,
    n_fft: int = CNN_N_FFT,
    hop_length: int = CNN_HOP_LENGTH,
    target_duration_sec: float = CNN_TARGET_DURATION_SEC,
    target_frames: int = CNN_TARGET_FRAMES,
) -> np.ndarray:
    """
    Convert an audio clip/segment into a fixed-size normalized Log-Mel spectrogram
    of shape (1, n_mels, target_frames) suitable for the PyTorch CNN.
    """
    target_samples = int(round(target_duration_sec * sample_rate))
    clipped = normalize_audio(samples)

    if len(clipped) < target_samples:
        pad_width = target_samples - len(clipped)
        clipped = np.pad(clipped, (0, pad_width), mode="constant")
    elif len(clipped) > target_samples:
        # Center-crop for longer windows so speech core is preserved
        offset = (len(clipped) - target_samples) // 2
        clipped = clipped[offset : offset + target_samples]

    mel = librosa.feature.melspectrogram(
        y=clipped,
        sr=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        power=2.0,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max).astype(np.float32)

    # Pad or trim time axis to exact target_frames
    current_frames = log_mel.shape[1]
    if current_frames < target_frames:
        log_mel = np.pad(
            log_mel,
            ((0, 0), (0, target_frames - current_frames)),
            mode="constant",
            constant_values=float(np.min(log_mel)),
        )
    elif current_frames > target_frames:
        log_mel = log_mel[:, :target_frames]

    # Per-sample standardization for consistent CNN input distribution
    mean = float(np.mean(log_mel))
    std = float(np.std(log_mel))
    if std > 1e-6:
        log_mel = (log_mel - mean) / std
    else:
        log_mel = log_mel - mean

    return log_mel[np.newaxis, :, :].astype(np.float32)
