"""EmoSense SVM training, calibration, evaluation, serialization, and inference."""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    log_loss,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from app.ml.constants import TARGET_EMOTIONS
from app.ml.features import extract_svm_features, get_svm_feature_names


class ModelNotTrainedError(RuntimeError):
    """Raised when inference is requested before a trained model artifact exists."""


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
    class_order: list[str] | None = None,
    labels: list[str] = TARGET_EMOTIONS,
) -> dict[str, Any]:
    """Compute accuracy, precision, recall, F1-score, log-loss, per-class report, and confusion matrix."""
    acc = float(accuracy_score(y_true, y_pred))
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    per_class = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )

    metrics: dict[str, Any] = {
        "accuracy": round(acc, 4),
        "precision_macro": round(float(prec_macro), 4),
        "recall_macro": round(float(rec_macro), 4),
        "f1_macro": round(float(f1_macro), 4),
        "precision_weighted": round(float(prec_weighted), 4),
        "recall_weighted": round(float(rec_weighted), 4),
        "f1_weighted": round(float(f1_weighted), 4),
        "confusion_matrix": cm.tolist(),
        "labels": labels,
        "per_class": per_class,
    }

    if y_proba is not None and class_order is not None:
        try:
            metrics["calibrated_log_loss"] = round(
                float(log_loss(y_true, y_proba, labels=class_order)), 4
            )
        except Exception:
            metrics["calibrated_log_loss"] = None

    return metrics


def save_confusion_matrix_plot(
    cm: np.ndarray | list[list[int]],
    labels: list[str],
    title: str,
    output_path: Path,
) -> None:
    """Render and save a clean confusion matrix PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cm_arr = np.asarray(cm, dtype=int)

    fig, ax = plt.subplots(figsize=(7.5, 6.2), dpi=140)
    im = ax.imshow(cm_arr, interpolation="nearest", cmap=plt.cm.Greens)
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        title=title,
        ylabel="True Emotion",
        xlabel="Predicted Emotion",
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")

    thresh = cm_arr.max() / 2.0 if cm_arr.size > 0 else 0.5
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            ax.text(
                j,
                i,
                format(cm_arr[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm_arr[i, j] > thresh else "#1E3F32",
                fontsize=10,
            )

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def _build_svm_pipeline(c_val: float, min_class_count: int) -> tuple[Pipeline, str]:
    """
    Build StandardScaler + RBF SVC with Platt sigmoid probability calibration
    via CalibratedClassifierCV (avoids uncalibrated decision scores).
    """
    base_svc = SVC(
        kernel="rbf",
        C=float(c_val),
        gamma="scale",
        class_weight="balanced",
        random_state=42,
    )
    cv_folds = min(5, max(2, int(min_class_count)))
    calibrated = CalibratedClassifierCV(
        estimator=base_svc,
        method="sigmoid",
        cv=cv_folds,
        ensemble=False,
    )
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("svm", calibrated),
        ]
    )
    calibration_desc = f"CalibratedClassifierCV(method='sigmoid', cv={cv_folds}, ensemble=False)"
    return pipeline, calibration_desc


def train_svm_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_output_path: Path,
    metadata_output_path: Path,
    reports_dir: Path,
    split_metadata: dict[str, Any] | None = None,
    c_candidates: tuple[float, ...] = (0.5, 1.0, 2.0, 5.0, 10.0),
) -> dict[str, Any]:
    """
    Train an SVM classifier with StandardScaler using speaker-independent validation F1
    to select C, evaluate on the held-out speaker-independent test set, and save pipeline + reports.
    """
    class_counts = Counter(str(lbl) for lbl in y_train)
    min_class_count = min(class_counts.values()) if class_counts else 2

    best_pipeline: Pipeline | None = None
    best_val_f1 = -1.0
    best_c = c_candidates[0]
    calibration_desc = ""
    val_search: list[dict[str, Any]] = []

    for c_val in c_candidates:
        pipeline, cal_desc = _build_svm_pipeline(c_val, min_class_count)
        pipeline.fit(X_train, y_train)

        val_pred = pipeline.predict(X_val)
        val_proba = pipeline.predict_proba(X_val)
        classes_order = [str(c) for c in pipeline.classes_]
        val_metrics = compute_classification_metrics(
            y_val, val_pred, y_proba=val_proba, class_order=classes_order
        )
        val_f1 = val_metrics["f1_macro"]
        val_search.append(
            {
                "C": float(c_val),
                "val_accuracy": val_metrics["accuracy"],
                "val_f1_macro": val_f1,
                "val_calibrated_log_loss": val_metrics.get("calibrated_log_loss"),
            }
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_pipeline = pipeline
            best_c = float(c_val)
            calibration_desc = cal_desc

    assert best_pipeline is not None
    classes_order = [str(c) for c in best_pipeline.classes_]

    val_pred = best_pipeline.predict(X_val)
    val_proba = best_pipeline.predict_proba(X_val)
    val_metrics = compute_classification_metrics(
        y_val, val_pred, y_proba=val_proba, class_order=classes_order
    )

    test_pred = best_pipeline.predict(X_test)
    test_proba = best_pipeline.predict_proba(X_test)
    test_metrics = compute_classification_metrics(
        y_test, test_pred, y_proba=test_proba, class_order=classes_order
    )

    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_output_path.parent.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_pipeline, model_output_path)

    feature_names = get_svm_feature_names()
    metadata = {
        "model_name": "EmoSense SVM",
        "model_type": f"StandardScaler + SVC(kernel='rbf', class_weight='balanced') + {calibration_desc}",
        "probability_calibration": calibration_desc,
        "best_C": best_c,
        "validation_search": val_search,
        "target_emotions": TARGET_EMOTIONS,
        "class_order": classes_order,
        "feature_dimension": int(X_train.shape[1]),
        "feature_names": feature_names,
        "speaker_independent": True,
        "split_metadata": split_metadata or {},
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    metadata_output_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (reports_dir / "svm_evaluation_report.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    save_confusion_matrix_plot(
        test_metrics["confusion_matrix"],
        TARGET_EMOTIONS,
        "EmoSense SVM — Speaker-Independent Test Confusion Matrix",
        reports_dir / "svm_confusion_matrix.png",
    )

    return metadata


class EmoSenseSVMPredictor:
    """Loads and serves the trained EmoSense SVM pipeline."""

    def __init__(self, model_path: Path, metadata_path: Path | None = None) -> None:
        self.model_path = model_path
        self.metadata_path = metadata_path
        self._pipeline: Pipeline | None = None
        self.metadata: dict[str, Any] = {}
        self.load()

    def load(self) -> None:
        if self.model_path.exists():
            self._pipeline = joblib.load(self.model_path)
            if self.metadata_path and self.metadata_path.exists():
                self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        else:
            self._pipeline = None
            self.metadata = {}

    @property
    def is_available(self) -> bool:
        return self._pipeline is not None

    def predict_from_features(self, feature_vector: np.ndarray) -> dict[str, Any]:
        if self._pipeline is None:
            raise ModelNotTrainedError(
                "EmoSense SVM model is not trained yet. Train the model with RAVDESS/CREMA-D data first."
            )

        X = np.asarray(feature_vector, dtype=np.float32).reshape(1, -1)
        probs = self._pipeline.predict_proba(X)[0]
        classes = [str(c) for c in self._pipeline.classes_]
        prob_map = {cls: round(float(p), 4) for cls, p in zip(classes, probs)}

        ordered_probs = {label: prob_map.get(label, 0.0) for label in TARGET_EMOTIONS}
        best_idx = int(np.argmax(probs))
        predicted_emotion = classes[best_idx]
        confidence = round(float(probs[best_idx]), 4)

        return {
            "model": "SVM",
            "predicted_emotion": predicted_emotion,
            "confidence": confidence,
            "probabilities": ordered_probs,
            "probability_source": self.metadata.get("probability_calibration", "calibrated_svm"),
        }

    def predict_segment(self, samples: np.ndarray, sample_rate: int) -> dict[str, Any]:
        features = extract_svm_features(samples, sample_rate=sample_rate)
        return self.predict_from_features(features)
