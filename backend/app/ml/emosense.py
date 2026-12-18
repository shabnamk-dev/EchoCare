"""EmoSense inference coordinator managing independent SVM and CNN predictors."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from app.config import settings
from app.ml.constants import TARGET_EMOTIONS
from app.ml.svm_model import EmoSenseSVMPredictor, ModelNotTrainedError

logger = logging.getLogger("echocare.emosense")


class _UnavailableCNNPlaceholder:
    """Lightweight placeholder when CNN weights or optional PyTorch dependency are unavailable."""

    is_available: bool = False
    metadata: dict[str, Any] = {}

    def __init__(self, reason: str = "CNN weights were not found.") -> None:
        self.reason = reason

    def load(self) -> None:
        return None

    def predict_segment(self, _samples: np.ndarray, _sample_rate: int) -> dict[str, Any]:
        raise ModelNotTrainedError(
            f"EmoSense CNN model is unavailable: {self.reason}"
        )


class EmoSenseEngine:
    """Coordinates independent SVM and CNN vocal emotion prediction models."""

    def __init__(
        self,
        svm_model_path: Path | None = None,
        svm_metadata_path: Path | None = None,
        cnn_model_path: Path | None = None,
        cnn_metadata_path: Path | None = None,
    ) -> None:
        self._cnn_model_path = cnn_model_path or settings.CNN_MODEL_PATH
        self._cnn_metadata_path = cnn_metadata_path or settings.CNN_METADATA_PATH
        self.svm = EmoSenseSVMPredictor(
            model_path=svm_model_path or settings.SVM_MODEL_PATH,
            metadata_path=svm_metadata_path or settings.SVM_METADATA_PATH,
        )
        self.cnn: Any = self._load_cnn_if_present()

    def _load_cnn_if_present(self) -> Any:
        if not self._cnn_model_path.exists():
            return _UnavailableCNNPlaceholder(
                reason="CNN weights were not found; train the CNN model with RAVDESS/CREMA-D data to enable it."
            )

        # PyTorch is an optional dependency in lean SVM-only deployments.
        # Only catch ModuleNotFoundError specifically for torch; genuine bugs or corrupt weights still raise.
        try:
            import torch  # noqa: F401
        except ModuleNotFoundError as exc:
            missing_pkg = (exc.name or "").split(".")[0]
            if missing_pkg != "torch" and "torch" not in str(exc):
                raise
            logger.warning(
                "CNN checkpoint found at %s, but PyTorch is unavailable (%s). "
                "Skipping CNN loading and running in SVM-only mode.",
                self._cnn_model_path,
                exc,
            )
            return _UnavailableCNNPlaceholder(
                reason="PyTorch is not installed in this environment; CNN skipped (SVM-only mode)."
            )

        from app.ml.cnn_model import EmoSenseCNNPredictor

        return EmoSenseCNNPredictor(
            model_path=self._cnn_model_path,
            metadata_path=self._cnn_metadata_path,
        )

    def reload(self) -> None:
        """Reload model artifacts from disk."""
        self.svm.load()
        self.cnn = self._load_cnn_if_present()

    def get_status(self) -> dict[str, Any]:
        """Return honest availability and evaluation metadata for both models."""
        svm_ready = self.svm.is_available
        cnn_ready = self.cnn.is_available
        cnn_reason = getattr(self.cnn, "reason", None) if not cnn_ready else None

        if svm_ready and cnn_ready:
            message = "Both EmoSense SVM and CNN models are loaded and ready."
        elif svm_ready and not cnn_ready:
            message = f"Only EmoSense SVM is loaded. {cnn_reason}"
        elif cnn_ready and not svm_ready:
            message = (
                "Only EmoSense CNN is loaded. SVM weights were not found; "
                "train the missing model with RAVDESS/CREMA-D data to enable full comparison."
            )
        else:
            message = (
                "No trained EmoSense models found in backend/trained_models/. "
                "Place RAVDESS and/or CREMA-D datasets under dataset/ and run the training pipeline "
                "before analyzing recordings."
            )

        cnn_info: dict[str, Any] = {
            "available": cnn_ready,
            "model_name": "EmoSense CNN",
            "trained_at_utc": self.cnn.metadata.get("trained_at_utc"),
            "test_metrics": self.cnn.metadata.get("test_metrics"),
        }
        if cnn_reason:
            cnn_info["reason"] = cnn_reason

        return {
            "any_ready": svm_ready or cnn_ready,
            "both_ready": svm_ready and cnn_ready,
            "target_emotions": TARGET_EMOTIONS,
            "message": message,
            "svm": {
                "available": svm_ready,
                "model_name": "EmoSense SVM",
                "trained_at_utc": self.svm.metadata.get("trained_at_utc"),
                "test_metrics": self.svm.metadata.get("test_metrics"),
            },
            "cnn": cnn_info,
        }

    def predict_segment(self, samples: np.ndarray, sample_rate: int) -> dict[str, Any]:
        """Run independent SVM and CNN inference on a single audio segment."""
        if not self.svm.is_available and not self.cnn.is_available:
            raise ModelNotTrainedError(
                "Trained EmoSense SVM and CNN models are not available. "
                "EchoCare cannot generate emotion predictions without trained model artifacts."
            )

        svm_prediction = (
            self.svm.predict_segment(samples, sample_rate) if self.svm.is_available else None
        )
        cnn_prediction = (
            self.cnn.predict_segment(samples, sample_rate) if self.cnn.is_available else None
        )

        return {
            "svm": svm_prediction,
            "cnn": cnn_prediction,
        }
