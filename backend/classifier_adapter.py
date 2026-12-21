"""Compatible inference adapter for AgriVisio tabular grain classifiers.

Preserves the exact Scikit-learn estimator interface expected by
`backend/grain_analysis.py` (`predict_proba`, `classes_`, `feature_importances_`,
and `n_jobs`) across CUDA-accelerated XGBoost and CPU Scikit-learn models.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


class TabularGrainClassifierAdapter:
    """Wrap a trained tree-based classifier with AgriVisio's inference contract."""

    def __init__(self, estimator, classes: Sequence[str], framework: str = "xgboost") -> None:
        self.estimator = estimator
        self.classes_ = np.asarray([str(c) for c in classes], dtype=object)
        self.framework = framework
        self.n_jobs = 1

    @property
    def feature_importances_(self) -> np.ndarray:
        if hasattr(self.estimator, "feature_importances_"):
            return np.asarray(self.estimator.feature_importances_, dtype=np.float64)
        raise AttributeError("Underlying estimator does not expose feature_importances_.")

    def predict_proba(self, X) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if hasattr(self.estimator, "n_jobs"):
            try:
                self.estimator.n_jobs = self.n_jobs
            except Exception:
                pass
        return np.asarray(self.estimator.predict_proba(arr), dtype=np.float64)

    def predict(self, X) -> np.ndarray:
        probs = self.predict_proba(X)
        indices = np.argmax(probs, axis=1)
        return self.classes_[indices]
