"""EmoSense PyTorch CNN architecture, training, evaluation, and inference."""

from __future__ import annotations

import copy
import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset, TensorDataset

from app.ml.audio_utils import extract_log_mel_spectrogram
from app.ml.cnn_dataset import build_cnn_dataloader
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

logger = logging.getLogger("echocare.cnn")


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


def _save_training_history_plot(history: list[dict[str, float]], output_paths: list[Path]) -> None:
    """Save loss, accuracy, and macro F1 curves for CNN training."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    train_acc = [h["train_accuracy"] for h in history]
    val_acc = [h["val_accuracy"] for h in history]
    val_f1 = [h.get("val_f1_macro", 0.0) for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=140)
    axes[0].plot(epochs, train_loss, label="Train Loss", color="#1E3F32", linewidth=2)
    axes[0].plot(epochs, val_loss, label="Val Loss", color="#B86B4B", linewidth=2)
    axes[0].set_title("EmoSense CNN Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(epochs, train_acc, label="Train Accuracy", color="#1E3F32", linewidth=2)
    axes[1].plot(epochs, val_acc, label="Val Accuracy", color="#B86B4B", linewidth=2)
    axes[1].plot(epochs, val_f1, label="Val Macro F1", color="#446275", linestyle="--", linewidth=1.8)
    axes[1].set_title("EmoSense CNN Accuracy & Macro F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    for out_path in output_paths:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path)
    plt.close(fig)


def _atomic_torch_save(payload: dict[str, Any], target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(".tmp.pt")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, target_path)


def _run_cnn_training_loop(
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    y_train_idx: np.ndarray,
    y_val_labels: np.ndarray,
    y_test_labels: np.ndarray,
    model_output_path: Path,
    metadata_output_path: Path,
    reports_dir: Path,
    epochs: int = 40,
    batch_size: int = 16,
    num_workers: int = 0,
    pin_memory: bool = False,
    learning_rate: float = 1e-3,
    patience: int = 10,
    split_metadata: dict[str, Any] | None = None,
    checkpoint_path: Path | None = None,
    resume: bool = True,
    rss_reader: Callable[[], float] | None = None,
) -> dict[str, Any]:
    """Core PyTorch CNN training, per-epoch checkpointing/resume, early stopping, evaluation, and artifact saving."""
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cpu")

    spectrogram_config = {
        "target_sample_rate": TARGET_SAMPLE_RATE,
        "target_duration_sec": CNN_TARGET_DURATION_SEC,
        "n_mels": N_MELS,
        "n_fft": CNN_N_FFT,
        "hop_length": CNN_HOP_LENGTH,
        "target_frames": CNN_TARGET_FRAMES,
        "input_shape": [1, N_MELS, CNN_TARGET_FRAMES],
        "input_dtype": "float32",
    }

    # Inverse-frequency class weights computed strictly from training labels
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
    best_val_f1_at_best = 0.0
    best_epoch = 0
    epochs_no_improve = 0
    start_epoch = 1
    prior_elapsed_sec = 0.0
    peak_rss_mb = rss_reader() if rss_reader else -1.0
    history: list[dict[str, Any]] = []

    if resume and checkpoint_path and checkpoint_path.exists():
        try:
            ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            best_state = ckpt["best_state_dict"]
            best_val_loss = float(ckpt["best_val_loss"])
            best_val_f1_at_best = float(ckpt.get("best_val_f1_at_best", 0.0))
            best_epoch = int(ckpt["best_epoch"])
            epochs_no_improve = int(ckpt["epochs_no_improve"])
            history = list(ckpt["history"])
            prior_elapsed_sec = float(ckpt.get("elapsed_sec", 0.0))
            start_epoch = int(ckpt["epoch"]) + 1
            logger.info(
                "Resuming CNN training from checkpoint %s at epoch %d (best_epoch=%d, best_val_loss=%.4f)",
                checkpoint_path,
                start_epoch,
                best_epoch,
                best_val_loss,
            )
        except Exception as exc:
            logger.warning("Could not resume checkpoint (%s): %s. Starting fresh.", checkpoint_path, exc)

    run_start = time.perf_counter()

    for epoch in range(start_epoch, epochs + 1):
        ep_start = time.perf_counter()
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
        val_preds_idx: list[int] = []
        val_targets_idx: list[int] = []

        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                loss = criterion(logits, yb)
                val_loss_sum += float(loss.item()) * xb.size(0)
                preds = torch.argmax(logits, dim=1)
                val_correct += int((preds == yb).sum().item())
                val_total += int(xb.size(0))
                val_preds_idx.extend(preds.cpu().numpy().tolist())
                val_targets_idx.extend(yb.cpu().numpy().tolist())

        avg_train_loss = train_loss_sum / max(1, train_total)
        avg_val_loss = val_loss_sum / max(1, val_total)
        train_acc = train_correct / max(1, train_total)
        val_acc = val_correct / max(1, val_total)
        val_f1_macro = float(
            f1_score(
                val_targets_idx,
                val_preds_idx,
                labels=list(range(len(TARGET_EMOTIONS))),
                average="macro",
                zero_division=0,
            )
        )
        scheduler.step(avg_val_loss)
        current_lr = float(optimizer.param_groups[0]["lr"])
        ep_sec = round(time.perf_counter() - ep_start, 2)
        total_elapsed = round(prior_elapsed_sec + (time.perf_counter() - run_start), 2)
        cur_rss = rss_reader() if rss_reader else -1.0
        if cur_rss > peak_rss_mb:
            peak_rss_mb = cur_rss

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_train_loss, 4),
                "val_loss": round(avg_val_loss, 4),
                "train_accuracy": round(train_acc, 4),
                "val_accuracy": round(val_acc, 4),
                "val_f1_macro": round(val_f1_macro, 4),
                "learning_rate": current_lr,
                "epoch_duration_sec": ep_sec,
                "rss_mb": cur_rss,
            }
        )

        improved = avg_val_loss < best_val_loss - 1e-4
        if improved:
            best_val_loss = avg_val_loss
            best_val_f1_at_best = val_f1_macro
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            epochs_no_improve = 0
            # Persist best production checkpoint immediately so progress is never lost
            _atomic_torch_save(
                {
                    "model_state_dict": best_state,
                    "num_classes": len(TARGET_EMOTIONS),
                    "target_emotions": TARGET_EMOTIONS,
                    "spectrogram_config": spectrogram_config,
                    "best_epoch": best_epoch,
                    "best_val_loss": round(best_val_loss, 4),
                },
                model_output_path,
            )
        else:
            epochs_no_improve += 1

        if checkpoint_path is not None:
            _atomic_torch_save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_state_dict": best_state,
                    "best_val_loss": best_val_loss,
                    "best_val_f1_at_best": best_val_f1_at_best,
                    "best_epoch": best_epoch,
                    "epochs_no_improve": epochs_no_improve,
                    "history": history,
                    "elapsed_sec": total_elapsed,
                },
                checkpoint_path,
            )

        logger.info(
            "Epoch %02d/%02d | train_loss=%.4f val_loss=%.4f | train_acc=%.4f val_acc=%.4f val_f1=%.4f | lr=%.1e | %ss rss=%.1fMB%s",
            epoch,
            epochs,
            avg_train_loss,
            avg_val_loss,
            train_acc,
            val_acc,
            val_f1_macro,
            current_lr,
            ep_sec,
            cur_rss,
            " [BEST]" if improved else "",
        )

        if epochs_no_improve >= patience:
            logger.info(
                "Early stopping triggered at epoch %d (no val_loss improvement for %d epochs; best_epoch=%d).",
                epoch,
                patience,
                best_epoch,
            )
            break

    total_duration_sec = round(prior_elapsed_sec + (time.perf_counter() - run_start), 2)

    # Restore best validation checkpoint and evaluate on held-out test set exactly once
    model.load_state_dict(best_state)
    model.eval()

    def _predict_labels_and_probs(loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
        preds_all: list[int] = []
        probs_all: list[np.ndarray] = []
        with torch.no_grad():
            for xb, _ in loader:
                logits = model(xb.to(device))
                probs = torch.softmax(logits, dim=1).cpu().numpy()
                preds = np.argmax(probs, axis=1).tolist()
                preds_all.extend(preds)
                probs_all.append(probs)
        return (
            np.array([INDEX_TO_EMOTION[i] for i in preds_all]),
            np.concatenate(probs_all, axis=0) if probs_all else np.empty((0, len(TARGET_EMOTIONS))),
        )

    val_pred_labels, val_probs = _predict_labels_and_probs(val_loader)
    test_pred_labels, test_probs = _predict_labels_and_probs(test_loader)

    val_metrics = compute_classification_metrics(
        y_val_labels, val_pred_labels, y_proba=val_probs, class_order=TARGET_EMOTIONS
    )
    test_metrics = compute_classification_metrics(
        y_test_labels, test_pred_labels, y_proba=test_probs, class_order=TARGET_EMOTIONS
    )

    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_output_path.parent.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    _atomic_torch_save(
        {
            "model_state_dict": best_state,
            "num_classes": len(TARGET_EMOTIONS),
            "target_emotions": TARGET_EMOTIONS,
            "spectrogram_config": spectrogram_config,
            "best_epoch": best_epoch,
            "best_val_loss": round(best_val_loss, 4),
        },
        model_output_path,
    )

    param_count = int(sum(p.numel() for p in model.parameters()))
    training_config = {
        "max_epochs": epochs,
        "epochs_run": len(history),
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "optimizer": "AdamW",
        "initial_learning_rate": learning_rate,
        "weight_decay": 1e-4,
        "lr_scheduler": "ReduceLROnPlateau(mode='min', factor=0.5, patience=3)",
        "loss_function": "CrossEntropyLoss(class_weighted_train_only)",
        "class_weights": {TARGET_EMOTIONS[i]: round(float(class_weights[i]), 4) for i in range(len(TARGET_EMOTIONS))},
        "early_stopping_patience": patience,
        "selection_criterion": "min_val_loss",
        "device": str(device),
    }

    metadata = {
        "model_name": "EmoSense CNN",
        "model_architecture": "EmoSenseCNN (4-block 2D Conv+BatchNorm+MaxPool+Dropout2d + AdaptiveAvgPool2d + 2-layer MLP)",
        "model_type": "PyTorch 4-block 2D CNN on Log-Mel Spectrograms",
        "parameter_count": param_count,
        "input_shape": [1, N_MELS, CNN_TARGET_FRAMES],
        "input_dtype": "float32",
        "device_trained": str(device),
        "training_duration_sec": total_duration_sec,
        "peak_rss_mb": peak_rss_mb,
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 4),
        "best_val_f1_macro": round(best_val_f1_at_best, 4),
        "total_epochs_run": len(history),
        "target_emotions": TARGET_EMOTIONS,
        "emotion_class_mapping": {
            "emotion_to_index": EMOTION_TO_INDEX,
            "index_to_emotion": {str(k): v for k, v in INDEX_TO_EMOTION.items()},
        },
        "spectrogram_config": spectrogram_config,
        "training_config": training_config,
        "speaker_independent": True,
        "dataset_info": split_metadata or {},
        "split_metadata": split_metadata or {},
        "validation_metrics": val_metrics,
        "test_accuracy": test_metrics["accuracy"],
        "test_macro_precision": test_metrics["precision_macro"],
        "test_macro_recall": test_metrics["recall_macro"],
        "test_macro_f1": test_metrics["f1_macro"],
        "test_metrics": test_metrics,
        "training_history": history,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    metadata_output_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (reports_dir / "cnn_training_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    (reports_dir / "cnn_classification_report.json").write_text(
        json.dumps(
            {
                "model_name": "EmoSense CNN",
                "best_epoch": best_epoch,
                "best_val_loss": round(best_val_loss, 4),
                "best_val_f1_macro": round(best_val_f1_at_best, 4),
                "validation_metrics": val_metrics,
                "test_metrics": test_metrics,
                "trained_at_utc": metadata["trained_at_utc"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (reports_dir / "cnn_evaluation_report.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    save_confusion_matrix_plot(
        test_metrics["confusion_matrix"],
        TARGET_EMOTIONS,
        "EmoSense CNN — Speaker-Independent Test Confusion Matrix",
        reports_dir / "cnn_confusion_matrix.png",
    )
    _save_training_history_plot(
        history,
        [
            reports_dir / "cnn_training_curves.png",
            reports_dir / "cnn_training_history.png",
        ],
    )

    return metadata


def train_cnn_from_datasets(
    train_dataset: Dataset,
    val_dataset: Dataset,
    test_dataset: Dataset,
    y_train_idx: np.ndarray,
    y_val_labels: np.ndarray,
    y_test_labels: np.ndarray,
    model_output_path: Path,
    metadata_output_path: Path,
    reports_dir: Path,
    epochs: int = 40,
    batch_size: int = 16,
    num_workers: int = 0,
    pin_memory: bool = False,
    learning_rate: float = 1e-3,
    patience: int = 10,
    split_metadata: dict[str, Any] | None = None,
    checkpoint_path: Path | None = None,
    resume: bool = True,
    rss_reader: Callable[[], float] | None = None,
) -> dict[str, Any]:
    """Train EmoSenseCNN directly from lazy-loading Datasets without loading all spectrograms in RAM."""
    train_loader = build_cnn_dataloader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = build_cnn_dataloader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = build_cnn_dataloader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return _run_cnn_training_loop(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        y_train_idx=y_train_idx,
        y_val_labels=y_val_labels,
        y_test_labels=y_test_labels,
        model_output_path=model_output_path,
        metadata_output_path=metadata_output_path,
        reports_dir=reports_dir,
        epochs=epochs,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        learning_rate=learning_rate,
        patience=patience,
        split_metadata=split_metadata,
        checkpoint_path=checkpoint_path,
        resume=resume,
        rss_reader=rss_reader,
    )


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
    Train EmoSenseCNN from in-memory arrays (used by small synthetic unit tests).
    For full dataset training, prefer train_cnn_from_datasets with CachedSpectrogramDataset.
    """
    y_train_idx = np.array([EMOTION_TO_INDEX[str(lbl)] for lbl in y_train_labels], dtype=np.int64)
    y_val_idx = np.array([EMOTION_TO_INDEX[str(lbl)] for lbl in y_val_labels], dtype=np.int64)
    y_test_idx = np.array([EMOTION_TO_INDEX[str(lbl)] for lbl in y_test_labels], dtype=np.int64)

    train_ds = TensorDataset(torch.from_numpy(X_train).float(), torch.from_numpy(y_train_idx))
    val_ds = TensorDataset(torch.from_numpy(X_val).float(), torch.from_numpy(y_val_idx))
    test_ds = TensorDataset(torch.from_numpy(X_test).float(), torch.from_numpy(y_test_idx))

    return train_cnn_from_datasets(
        train_dataset=train_ds,
        val_dataset=val_ds,
        test_dataset=test_ds,
        y_train_idx=y_train_idx,
        y_val_labels=y_val_labels,
        y_test_labels=y_test_labels,
        model_output_path=model_output_path,
        metadata_output_path=metadata_output_path,
        reports_dir=reports_dir,
        epochs=epochs,
        batch_size=batch_size,
        num_workers=0,
        pin_memory=False,
        learning_rate=learning_rate,
        patience=patience,
        split_metadata=split_metadata,
        checkpoint_path=None,
        resume=False,
    )


class EmoSenseCNNPredictor:
    """Loads and serves the trained EmoSense PyTorch CNN."""

    def __init__(self, model_path: Path, metadata_path: Path | None = None) -> None:
        self.model_path = model_path
        self.metadata_path = metadata_path
        self.device = torch.device("cpu")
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
