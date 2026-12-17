"""Shared constants, emotion labels, and dataset mappings for EmoSense."""

from __future__ import annotations

# Canonical six target vocal expression categories
TARGET_EMOTIONS: list[str] = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Neutral",
    "Sad",
]

EMOTION_TO_INDEX: dict[str, int] = {label: idx for idx, label in enumerate(TARGET_EMOTIONS)}
INDEX_TO_EMOTION: dict[int, str] = {idx: label for idx, label in enumerate(TARGET_EMOTIONS)}

# RAVDESS filename schema: Modality-VocalChannel-Emotion-Intensity-Statement-Repetition-Actor.wav
# Emotion codes: 01=neutral, 02=calm, 03=happy, 04=sad, 05=angry, 06=fearful, 07=disgust, 08=surprised
# Note: 02 (calm) and 08 (surprised) are explicitly unsupported and MUST be rejected rather than mislabeled.
RAVDESS_EMOTION_MAP: dict[str, str] = {
    "01": "Neutral",
    "03": "Happy",
    "04": "Sad",
    "05": "Angry",
    "06": "Fear",
    "07": "Disgust",
}

# CREMA-D filename schema: ActorID_Sentence_Emotion_Level.wav
# Emotion codes: ANG, DIS, FEA, HAP, NEU, SAD
CREMAD_EMOTION_MAP: dict[str, str] = {
    "ANG": "Angry",
    "DIS": "Disgust",
    "FEA": "Fear",
    "HAP": "Happy",
    "NEU": "Neutral",
    "SAD": "Sad",
}

# Audio processing & feature extraction parameters
TARGET_SAMPLE_RATE: int = 22050
SEGMENT_WINDOW_SEC: float = 2.5
SEGMENT_HOP_SEC: float = 1.25

# SVM acoustic features
N_MFCC: int = 40
FRAME_LENGTH: int = 2048
HOP_LENGTH: int = 512

# CNN Log-Mel spectrogram parameters
CNN_TARGET_DURATION_SEC: float = 3.0
N_MELS: int = 64
CNN_HOP_LENGTH: int = 512
CNN_N_FFT: int = 2048
CNN_TARGET_FRAMES: int = int(
    (TARGET_SAMPLE_RATE * CNN_TARGET_DURATION_SEC) // CNN_HOP_LENGTH
) + 1  # 130 frames for 3.0s at 22050Hz

ALLOWED_AUDIO_EXTENSIONS: set[str] = {
    ".wav",
    ".mp3",
    ".ogg",
    ".flac",
    ".m4a",
    ".webm",
}
