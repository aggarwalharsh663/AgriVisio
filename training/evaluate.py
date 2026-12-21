"""Model evaluation, latency benchmarking, and generalization reporting for AgriVisio."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

CLASSES = ["good", "broken", "chalky", "discolored"]


def evaluate_model(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    artifact_path: Path | None = None,
    coverage: dict[str, list[str]] | None = None,
    dataset_source: str = "unknown",
) -> dict[str, Any]:
    """Compute held-out classification metrics, confusion matrix, and inference latency."""
    X_arr = np.asarray(X_test, dtype=np.float32)
    y_true = np.asarray([str(y) for y in y_test], dtype=object)
    if len(X_arr) == 0:
        raise ValueError("Cannot evaluate on empty test set.")

    # Measure inference latency (warmup + timed runs)
    _ = model.predict_proba(X_arr[: min(8, len(X_arr))])
    t0 = time.perf_counter()
    probs = model.predict_proba(X_arr)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    classes = [str(c) for c in model.classes_]
    pred_indices = np.argmax(probs, axis=1)
    y_pred = np.asarray([classes[idx] for idx in pred_indices], dtype=object)

    acc = float(accuracy_score(y_true, y_pred))
    report = classification_report(
        y_true,
        y_pred,
        labels=CLASSES,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)

    per_class = {
        cls: {
            "precision": round(float(report[cls]["precision"]), 4),
            "recall": round(float(report[cls]["recall"]), 4),
            "f1_score": round(float(report[cls]["f1-score"]), 4),
            "support": int(report[cls]["support"]),
        }
        for cls in CLASSES
    }

    size_bytes = artifact_path.stat().st_size if (artifact_path and artifact_path.is_file()) else 0

    cov = coverage or {}
    generalization = {}
    for axis in ("varieties", "lighting", "cameras", "sessions"):
        values = cov.get(axis, [])
        if dataset_source == "simulator" and axis == "lighting":
            generalization[axis] = {
                "status": "SIMULATED_ONLY",
                "values": values,
            }
        elif len(values) >= 2:
            generalization[axis] = {
                "status": "VERIFIED_MULTI_CONDITION",
                "values": values,
            }
        else:
            generalization[axis] = {
                "status": "UNVERIFIED (insufficient real-world coverage)",
                "values": values,
            }

    return {
        "test_samples": int(len(y_true)),
        "accuracy": round(acc, 4),
        "macro_f1": round(float(report["macro avg"]["f1-score"]), 4),
        "weighted_f1": round(float(report["weighted avg"]["f1-score"]), 4),
        "per_class": per_class,
        "confusion_matrix": {
            "labels": CLASSES,
            "matrix": cm.tolist(),
        },
        "inference_latency_total_ms": round(elapsed_ms, 3),
        "inference_latency_per_grain_ms": round(elapsed_ms / max(1, len(y_true)), 4),
        "model_size_bytes": int(size_bytes),
        "model_size_mb": round(size_bytes / (1024 * 1024), 3),
        "generalization": generalization,
    }


def save_evaluation_report(metrics: dict[str, Any], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return out_path
