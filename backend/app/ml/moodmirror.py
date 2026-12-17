"""MoodMirror chronological timeline analysis, comparison, and wellbeing reflections."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

from app.ml.audio_utils import segment_audio_chronological
from app.ml.constants import (
    SEGMENT_HOP_SEC,
    SEGMENT_WINDOW_SEC,
    TARGET_EMOTIONS,
    TARGET_SAMPLE_RATE,
)
from app.ml.emosense import EmoSenseEngine


def _summarize_model_segments(
    segments: list[dict[str, Any]],
    model_key: str,
) -> dict[str, Any] | None:
    """Compute independent distribution, dominant expression, and transitions for one model."""
    preds = [seg[model_key] for seg in segments if seg.get(model_key) is not None]
    if not preds:
        return None

    emotion_counts = Counter(p["predicted_emotion"] for p in preds)
    total = len(preds)
    distribution_pct = {
        label: round((emotion_counts.get(label, 0) / total) * 100.0, 2)
        for label in TARGET_EMOTIONS
    }

    avg_probs = {
        label: round(
            sum(float(p["probabilities"].get(label, 0.0)) for p in preds) / total,
            4,
        )
        for label in TARGET_EMOTIONS
    }

    # Dominant emotion by frequency, breaking ties via highest mean probability
    dominant_emotion = max(
        TARGET_EMOTIONS,
        key=lambda lbl: (emotion_counts.get(lbl, 0), avg_probs.get(lbl, 0.0)),
    )
    avg_confidence = round(sum(float(p["confidence"]) for p in preds) / total, 4)

    transitions: list[dict[str, Any]] = []
    prev_emotion: str | None = None
    for seg in segments:
        pred = seg.get(model_key)
        if pred is None:
            continue
        curr_emotion = pred["predicted_emotion"]
        if prev_emotion is not None and curr_emotion != prev_emotion:
            transitions.append(
                {
                    "segment_index": seg["segment_index"],
                    "at_time": seg["start_time"],
                    "from_emotion": prev_emotion,
                    "to_emotion": curr_emotion,
                    "confidence": pred["confidence"],
                }
            )
        prev_emotion = curr_emotion

    return {
        "model": "SVM" if model_key == "svm" else "CNN",
        "dominant_emotion": dominant_emotion,
        "average_confidence": avg_confidence,
        "segment_counts": {label: emotion_counts.get(label, 0) for label in TARGET_EMOTIONS},
        "distribution_percent": distribution_pct,
        "average_probabilities": avg_probs,
        "transitions": transitions,
        "transition_count": len(transitions),
    }


def _build_model_comparison(
    segments: list[dict[str, Any]],
    svm_summary: dict[str, Any] | None,
    cnn_summary: dict[str, Any] | None,
) -> dict[str, Any]:
    """Compare independent SVM and CNN outputs without merging them."""
    if svm_summary is None or cnn_summary is None:
        available = "SVM" if svm_summary is not None else ("CNN" if cnn_summary is not None else "None")
        return {
            "both_available": False,
            "available_models": [available] if available != "None" else [],
            "matching_segments": 0,
            "total_segments": len(segments),
            "segment_agreement_rate": None,
            "dominant_agreement": None,
            "notes": f"Comparison requires both models; currently only {available} produced predictions.",
        }

    matching = sum(
        1
        for seg in segments
        if seg.get("svm") and seg.get("cnn")
        and seg["svm"]["predicted_emotion"] == seg["cnn"]["predicted_emotion"]
    )
    total = len(segments)
    rate = round(matching / max(1, total), 4)
    dom_agree = svm_summary["dominant_emotion"] == cnn_summary["dominant_emotion"]

    if dom_agree:
        note = (
            f"Both models identified '{svm_summary['dominant_emotion']}' as the most frequent "
            f"vocal expression, agreeing on {matching} of {total} segments ({rate * 100:.1f}%)."
        )
    else:
        note = (
            f"SVM leaned toward '{svm_summary['dominant_emotion']}' while CNN leaned toward "
            f"'{cnn_summary['dominant_emotion']}', agreeing on {matching} of {total} segments ({rate * 100:.1f}%)."
        )

    return {
        "both_available": True,
        "available_models": ["SVM", "CNN"],
        "matching_segments": matching,
        "total_segments": total,
        "segment_agreement_rate": rate,
        "dominant_agreement": dom_agree,
        "notes": note,
    }


def generate_wellbeing_reflection(
    svm_summary: dict[str, Any] | None,
    cnn_summary: dict[str, Any] | None,
    duration_sec: float,
) -> dict[str, Any]:
    """
    Generate gentle, non-clinical wellbeing reflections grounded strictly in
    predicted vocal expression patterns. Never diagnoses or claims certainty.
    """
    primary = cnn_summary or svm_summary
    if primary is None:
        return {
            "disclaimer": (
                "EchoCare analyzes acoustic patterns to estimate vocal emotional expressions. "
                "It does not know how you truly feel and is not a clinical or diagnostic tool."
            ),
            "observation": "No trained model predictions were available for this recording.",
            "suggestions": [],
        }

    dominant = primary["dominant_emotion"]
    model_name = primary["model"]
    transitions = primary["transition_count"]

    reflections_by_emotion: dict[str, dict[str, Any]] = {
        "Angry": {
            "headline": "High-energy or tense vocal expression noticed",
            "observation": (
                f"In this {duration_sec:.1f}s recording, the {model_name} model most frequently "
                "predicted vocal expressions associated with Anger (often characterized by higher vocal intensity or sharper pitch)."
            ),
            "suggestions": [
                "Take three slow, unhurried breaths with a slightly longer exhale to let vocal and physical tension settle.",
                "If something is weighing on you, jotting a few uncensored lines in a private note can help create breathing room.",
                "A brief pause away from screens or a glass of water can offer a gentle reset.",
            ],
        },
        "Fear": {
            "headline": "Restless or heightened vocal tone noticed",
            "observation": (
                f"Across this {duration_sec:.1f}s clip, the {model_name} model most frequently "
                "predicted vocal patterns associated with Fear or heightened alertness."
            ),
            "suggestions": [
                "Try a simple grounding check-in: notice five things you can see and four steady surfaces around you.",
                "Slow down your next few breaths—inhale for four counts, exhale gently for six.",
                "If you feel comfortable, consider sharing what is on your mind with a trusted friend or family member.",
            ],
        },
        "Sad": {
            "headline": "Softer or lower-energy vocal expression noticed",
            "observation": (
                f"Throughout this {duration_sec:.1f}s recording, the {model_name} model most frequently "
                "predicted vocal expressions associated with Sadness."
            ),
            "suggestions": [
                "Be gentle with yourself today—low-energy moments are a natural part of daily rhythms.",
                "Consider a small, comforting routine such as warm tea, soft daylight, or a short unhurried walk.",
                "Writing a brief reflection about what feels heavy right now may help bring clarity.",
            ],
        },
        "Disgust": {
            "headline": "Strong aversive or strained vocal expression noticed",
            "observation": (
                f"In this {duration_sec:.1f}s recording, the {model_name} model most frequently "
                "predicted vocal patterns associated with Disgust or strong discomfort."
            ),
            "suggestions": [
                "Step back for a moment and unclench your jaw and shoulders if you notice any tightness.",
                "Identify one small boundary or change of environment that could make your next hour feel calmer.",
            ],
        },
        "Happy": {
            "headline": "Upbeat and expressive vocal tone noticed",
            "observation": (
                f"In this {duration_sec:.1f}s clip, the {model_name} model most frequently "
                "predicted vocal expressions associated with Happiness."
            ),
            "suggestions": [
                "Take a moment to appreciate what contributed to this positive energy today.",
                "Recording a short note about what went well can be encouraging to revisit on quieter days.",
            ],
        },
        "Neutral": {
            "headline": "Steady and measured vocal tone noticed",
            "observation": (
                f"Across this {duration_sec:.1f}s recording, the {model_name} model most frequently "
                "predicted a Neutral, even vocal expression."
            ),
            "suggestions": [
                "A steady baseline is a great time for a quick check-in: how is your energy feeling beneath the surface?",
                "Keep supporting your rhythm with regular hydration, rest, and short movement breaks.",
            ],
        },
    }

    template = reflections_by_emotion.get(dominant, reflections_by_emotion["Neutral"])
    shift_note = (
        f"MoodMirror also detected {transitions} vocal expression shift(s) across the timeline, "
        "which can reflect natural changes in pacing, emphasis, or thought."
        if transitions > 0
        else "Predicted vocal expressions stayed consistent across the analyzed segments."
    )

    return {
        "disclaimer": (
            "Non-clinical reflection: EchoCare estimates vocal emotional expressions from acoustic features. "
            "Predictions may not reflect your inner feelings and are never a medical or psychological diagnosis."
        ),
        "headline": template["headline"],
        "observation": f"{template['observation']} {shift_note}",
        "suggestions": template["suggestions"],
        "referenced_model": model_name,
    }


def run_moodmirror_analysis(
    samples: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
    engine: EmoSenseEngine | None = None,
    window_sec: float = SEGMENT_WINDOW_SEC,
    hop_sec: float = SEGMENT_HOP_SEC,
) -> dict[str, Any]:
    """
    Slice audio chronologically, run EmoSense SVM & CNN per segment independently,
    and build MoodMirror timeline, distributions, transitions, and wellbeing reflection.
    """
    active_engine = engine or EmoSenseEngine()
    duration_sec = round(float(len(samples) / float(sample_rate)), 3)

    audio_segments = segment_audio_chronological(
        samples=samples,
        sample_rate=sample_rate,
        window_sec=window_sec,
        hop_sec=hop_sec,
    )

    segment_results: list[dict[str, Any]] = []
    for seg in audio_segments:
        preds = active_engine.predict_segment(seg.samples, seg.sample_rate)
        rms_level = round(float(np.sqrt(np.mean(np.square(seg.samples)))), 5) if seg.samples.size else 0.0
        segment_results.append(
            {
                "segment_index": seg.segment_index,
                "start_time": seg.start_time,
                "end_time": seg.end_time,
                "duration": round(seg.end_time - seg.start_time, 3),
                "rms_energy": rms_level,
                "svm": preds["svm"],
                "cnn": preds["cnn"],
            }
        )

    svm_summary = _summarize_model_segments(segment_results, "svm")
    cnn_summary = _summarize_model_segments(segment_results, "cnn")
    comparison = _build_model_comparison(segment_results, svm_summary, cnn_summary)
    reflection = generate_wellbeing_reflection(svm_summary, cnn_summary, duration_sec)

    return {
        "duration_sec": duration_sec,
        "sample_rate": sample_rate,
        "window_sec": window_sec,
        "hop_sec": hop_sec,
        "segment_count": len(segment_results),
        "segments": segment_results,
        "svm_summary": svm_summary,
        "cnn_summary": cnn_summary,
        "model_comparison": comparison,
        "wellbeing_reflection": reflection,
    }
