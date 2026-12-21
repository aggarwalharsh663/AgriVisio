"""P4 Track A model bundle integrity (simulator-trained model)."""
import hashlib
import json
from pathlib import Path

import numpy as np

from backend.grain_analysis import FEATURE_NAMES, _load_model, verify_model_integrity

BACKEND = Path(__file__).resolve().parent.parent / "backend"


def test_manifest_hash_matches_model_file():
    manifest = json.loads((BACKEND / "model_manifest.json").read_text())
    data = (BACKEND / "model.joblib").read_bytes()
    assert hashlib.sha256(data).hexdigest() == manifest["sha256"]
    assert len(data) == manifest["size_bytes"]
    assert manifest["feature_names"] == list(FEATURE_NAMES)
    # Honest scope: simulator only, real generalization unverified.
    gen = manifest["evaluation_metrics"]["generalization"]
    assert gen["lighting"]["status"] == "SIMULATED_ONLY"
    assert "UNVERIFIED" in gen["varieties"]["status"]


def test_bundle_loads_via_load_model():
    verify_model_integrity(BACKEND / "model.joblib",
                           BACKEND / "model_manifest.json")
    bundle = _load_model()
    assert bundle["feature_names"] == list(FEATURE_NAMES)
    assert list(bundle["model"].classes_) == [
        "good", "broken", "chalky", "discolored"]


def test_predict_proba_sane_on_synthetic_rows():
    bundle = _load_model()
    rows = np.array([
        [5.9, 1.9, 3.1, 0.02, 225, 218, 195, 35],    # good-like
        [2.8, 1.8, 1.6, 0.02, 222, 215, 192, 36],    # broken-like
        [5.9, 1.9, 3.1, 0.45, 238, 235, 225, 15],    # chalky-like
        [5.8, 1.9, 3.0, 0.00, 190, 150, 95, 120],    # discolored-like
    ], dtype=np.float32)
    probs = bundle["model"].predict_proba(rows)
    assert probs.shape == (4, 4)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    assert (probs >= 0).all() and (probs <= 1).all()
