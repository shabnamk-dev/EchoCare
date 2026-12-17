"""EmoSense PyTorch CNN architecture, training, evaluation, and inference."""

from __future__ import annotations

import copy
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from app.ml.audio_utils import extract_log_mel_spectrogram
from app.ml.constants import (
    CNN_HOP_LENGTH,
    CNN_N_FFT,
    CNN_TARGET_DURATION_SEC,
    CNN_TARGET_FRAMES,
    EMOTION_TO_INDEX,
    INDEX_TO_EMOTION,
    N_MELS,
    TARGET_EMOTIONS,
    TARGET_SAMPLE_RATE,
)
from app.ml.svm_model import (
    ModelNotTrainedError,
    compute_classification_metrics,
    save_confusion_matrix_plot,
)


class EmoSenseCNN(nn.Module):
    """2D Convolutional Neural Network operating on normalized Log-Mel spectrograms."""

    def __init__(self, num_classes: int = len(TARGET_EMOTIONS)) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout2d(0.10),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout2d(0.15),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout2d(0.20),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.35),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def _save_training_history_plot(history: list[dict[str, float]], output_path: Path) -> None:
    """Save loss and accuracy curves for CNN training."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    train_acc = [h["train_accuracy"] for h in history]
    val_acc = [h["val_accuracy"] for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=140)
    axes[0].plot(epochs, train_loss, label="Train Loss", color="#1E3F32")
    axes[0].plot(epochs, val_loss, label="Val Loss", color="#B86B4B")
    axes[0].set_title("CNN Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(epochs, train_acc, label="Train Accuracy", color="#1E3F32")
    axes[1].plot(epochs, val_acc, label="Val Accuracy", color="#B86B4B")
    axes[1].set_title("CNN Accuracy Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def train_cnn_model(
    X_train: np.ndarray,
    y_train_labels: np.ndarray,
    X_val: np.ndarray,
    y_val_labels: np.ndarray,
    X_test: np.ndarray,
    y_test_labels: np.ndarray,
    model_output_path: Path,
    metadata_output_path: Path,
    reports_dir: Path,
    epochs: int = 35,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    patience: int = 8,
    split_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Train EmoSenseCNN on Log-Mel spectrograms with speaker-independent validation & test sets.
    Saves best model weights, preprocessing metadata, and evaluation reports.
    """
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    y_train_idx = np.array([EMOTION_TO_INDEX[str(lbl)] for lbl in y_train_labels], dtype=np.int64)
    y_val_idx = np.array([EMOTION_TO_INDEX[str(lbl)] for lbl in y_val_labels], dtype=np.int64)
    y_test_idx = np.array([EMOTION_TO_INDEX[str(lbl)] for lbl in y_test_labels], dtype=np.int64)

    train_ds = TensorDataset(torch.from_numpy(X_train).float(), torch.from_numpy(y_train_idx))
    val_ds = TensorDataset(torch.from_numpy(X_val).float(), torch.from_numpy(y_val_idx))
    test_ds = TensorDataset(torch.from_numpy(X_test).float(), torch.from_numpy(y_test_idx))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    # Inverse-frequency class weights to handle dataset imbalance gracefully
    counts = np.bincount(y_train_idx, minlength=len(TARGET_EMOTIONS)).astype(np.float32)
    counts = np.where(counts == 0, 1.0, counts)
    class_weights = np.sum(counts) / (len(TARGET_EMOTIONS) * counts)
    weight_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)

    model = EmoSenseCNN(num_classes=len(TARGET_EMOTIONS)).to(device)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    best_state = copy.deepcopy(model.state_dict())
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_correct = 0
        train_total = 0

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            train_loss_sum += float(loss.item()) * xb.size(0)
            preds = torch.argmax(logits, dim=1)
            train_correct += int((preds == yb).sum().item())
            train_total += int(xb.size(0))

        model.eval()
        val_loss_sum = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                loss = criterion(logits, yb)
                val_loss_sum += float(loss.item()) * xb.size(0)
                preds = torch.argmax(logits, dim=1)
                val_correct += int((preds == yb).sum().item())
                val_total += int(xb.size(0))

        avg_train_loss = train_loss_sum / max(1, train_total)
        avg_val_loss = val_loss_sum / max(1, val_total)
        train_acc = train_correct / max(1, train_total)
        val_acc = val_correct / max(1, val_total)
        scheduler.step(avg_val_loss)

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_train_loss, 4),
                "val_loss": round(avg_val_loss, 4),
                "train_accuracy": round(train_acc, 4),
                "val_accuracy": round(val_acc, 4),
            }
        )

        if avg_val_loss < best_val_loss - 1e-4:
            best_val_loss = avg_val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()

    def _predict_labels(loader: DataLoader) -> np.ndarray:
        preds_all: list[int] = []
        with torch.no_grad():
            for xb, _ in loader:
                logits = model(xb.to(device))
                preds = torch.argmax(logits, dim=1).cpu().numpy().tolist()
                preds_all.extend(preds)
        return np.array([INDEX_TO_EMOTION[i] for i in preds_all])

    val_pred_labels = _predict_labels(val_loader)
    test_pred_labels = _predict_labels(test_loader)

    val_metrics = compute_classification_metrics(y_val_labels, val_pred_labels)
    test_metrics = compute_classification_metrics(y_test_labels, test_pred_labels)

    spectrogram_config = {
        "target_sample_rate": TARGET_SAMPLE_RATE,
        "target_duration_sec": CNN_TARGET_DURATION_SEC,
        "n_mels": N_MELS,
        "n_fft": CNN_N_FFT,
        "hop_length": CNN_HOP_LENGTH,
        "target_frames": CNN_TARGET_FRAMES,
    }

    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_output_path.parent.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "model_state_dict": best_state,
        "num_classes": len(TARGET_EMOTIONS),
        "target_emotions": TARGET_EMOTIONS,
        "spectrogram_config": spectrogram_config,
    }
    torch.save(checkpoint, model_output_path)

    metadata = {
        "model_name": "EmoSense CNN",
        "model_type": "PyTorch 4-block 2D CNN on Log-Mel Spectrograms",
        "device_trained": str(device),
        "best_epoch": best_epoch,
        "total_epochs_run": len(history),
        "target_emotions": TARGET_EMOTIONS,
        "spectrogram_config": spectrogram_config,
        "speaker_independent": True,
        "split_metadata": split_metadata or {},
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "training_history": history,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    metadata_output_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (reports_dir / "cnn_evaluation_report.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    save_confusion_matrix_plot(
        test_metrics["confusion_matrix"],
        TARGET_EMOTIONS,
        "EmoSense CNN — Speaker-Independent Test Confusion Matrix",
        reports_dir / "cnn_confusion_matrix.png",
    )
    _save_training_history_plot(history, reports_dir / "cnn_training_history.png")

    return metadata


class EmoSenseCNNPredictor:
    """Loads and serves the trained EmoSense PyTorch CNN."""

    def __init__(self, model_path: Path, metadata_path: Path | None = None) -> None:
        self.model_path = model_path
        self.metadata_path = metadata_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model: EmoSenseCNN | None = None
        self.target_emotions: list[str] = list(TARGET_EMOTIONS)
        self.spectrogram_config: dict[str, Any] = {
            "target_sample_rate": TARGET_SAMPLE_RATE,
            "target_duration_sec": CNN_TARGET_DURATION_SEC,
            "n_mels": N_MELS,
            "n_fft": CNN_N_FFT,
            "hop_length": CNN_HOP_LENGTH,
            "target_frames": CNN_TARGET_FRAMES,
        }
        self.metadata: dict[str, Any] = {}
        self.load()

    def load(self) -> None:
        if self.model_path.exists():
            checkpoint = torch.load(self.model_path, map_location=self.device, weights_only=True)
            num_classes = int(checkpoint.get("num_classes", len(TARGET_EMOTIONS)))
            self.target_emotions = list(checkpoint.get("target_emotions", TARGET_EMOTIONS))
            if "spectrogram_config" in checkpoint:
                self.spectrogram_config = checkpoint["spectrogram_config"]

            model = EmoSenseCNN(num_classes=num_classes)
            model.load_state_dict(checkpoint["model_state_dict"])
            model.to(self.device)
            model.eval()
            self._model = model

            if self.metadata_path and self.metadata_path.exists():
                self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        else:
            self._model = None
            self.metadata = {}

    @property
    def is_available(self) -> bool:
        return self._model is not None

    def predict_from_spectrogram(self, spectrogram: np.ndarray) -> dict[str, Any]:
        if self._model is None:
            raise ModelNotTrainedError(
                "EmoSense CNN model is not trained yet. Train the model with RAVDESS/CREMA-D data first."
            )

        tensor = torch.from_numpy(spectrogram).float().unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self._model(tensor)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

        prob_map = {
            label: round(float(p), 4) for label, p in zip(self.target_emotions, probs)
        }
        best_idx = int(np.argmax(probs))
        return {
            "model": "CNN",
            "predicted_emotion": self.target_emotions[best_idx],
            "confidence": round(float(probs[best_idx]), 4),
            "probabilities": prob_map,
        }

    def predict_segment(self, samples: np.ndarray, sample_rate: int) -> dict[str, Any]:
        cfg = self.spectrogram_config
        spec = extract_log_mel_spectrogram(
            samples=samples,
            sample_rate=sample_rate,
            n_mels=int(cfg.get("n_mels", N_MELS)),
            n_fft=int(cfg.get("n_fft", CNN_N_FFT)),
            hop_length=int(cfg.get("hop_length", CNN_HOP_LENGTH)),
            target_duration_sec=float(cfg.get("target_duration_sec", CNN_TARGET_DURATION_SEC)),
            target_frames=int(cfg.get("target_frames", CNN_TARGET_FRAMES)),
        )
        return self.predict_from_spectrogram(spec)
