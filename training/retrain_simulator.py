"""P4 Track A: retrain grain classifier on current-pipeline simulator features.

Self-contained (does not import training.dataset_validator etc.).
Features come from the exact inference path: segment_grains
(split_touching=True) + _measure_batch_details (batch-relative P3
chalk), dark tray with card ignored and blue tray explicit.
Scene-grouped train/val/test split by seed+tray (no leakage).
Simulator only: metrics here are NOT real-world accuracy.
"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from xgboost import XGBClassifier
import xgboost

from backend.classifier_adapter import TabularGrainClassifierAdapter
from backend.grain_analysis import (
    FEATURE_NAMES,
    _measure_batch_details,
    feature_vector,
    segment_grains,
)
from backend.simulator import LIGHTING, make_scene

LABELS = ["good", "broken", "chalky", "discolored"]
MAX_MATCH_DISTANCE_PX = 30.0
SEED = 1729


def collect_scene(scene, tray):
    image = cv2.imread(scene["photo_path"])
    if image is None:
        raise OSError(scene["photo_path"])
    truth = json.loads(Path(scene["ground_truth_path"]).read_text())["grains"]
    contours, diag = segment_grains(
        image,
        ignore_calibration_card=(tray == "dark"),
        split_touching=True,
        mm_per_pixel=scene["mm_per_pixel"],
        return_diagnostics=True,
        tray_mode=tray,
    )
    details, _basis = _measure_batch_details(
        contours, image, scene["mm_per_pixel"],
        is_blue_tray=diag["is_blue_tray"],
    )
    if not details or not truth:
        return [], [], [], len(truth)
    detected = np.asarray([d[0]["center"] for d in details], dtype=float)
    true_c = np.asarray([g["center"] for g in truth], dtype=float)
    dists = np.linalg.norm(detected[:, None] - true_c[None], axis=2)
    pairs = sorted(
        (float(dists[i, j]), i, j)
        for i in range(len(details)) for j in range(len(truth))
    )
    used_d, used_t, feats, labels, meas = set(), set(), [], [], []
    for dist, i, j in pairs:
        if dist > MAX_MATCH_DISTANCE_PX:
            break
        if i in used_d or j in used_t:
            continue
        used_d.add(i); used_t.add(j)
        measurement, saturation, _ = details[i]
        feats.append(feature_vector(measurement, saturation))
        labels.append(truth[j]["label"])
        meas.append({**measurement, "saturation": saturation,
                     "is_blue_tray": bool(diag["is_blue_tray"])})
    return feats, labels, meas, len(truth)


def collect():
    rows, labels, groups, meas = [], [], [], []
    total_truth = 0
    plan = []
    for seed in range(1000, 1040):
        for lighting in LIGHTING:
            plan.append((seed, lighting, "dark"))
    for seed in range(2000, 2020):
        for lighting in ("ring_light", "daylight"):
            plan.append((seed, lighting, "blue"))
    with tempfile.TemporaryDirectory(prefix="agrivisio-p4-") as td:
        for seed, lighting, tray in plan:
            scene = make_scene(
                seed=seed, n_grains=80, lighting=lighting,
                out_dir=str(Path(td) / f"{tray}-{seed}-{lighting}"),
                tray=tray, allow_touching=True, lighting_jitter=True,
            )
            feats, labs, ms, n_truth = collect_scene(scene, tray)
            total_truth += n_truth
            rows.extend(feats); labels.extend(labs); meas.extend(ms)
            groups.extend([f"{tray}-{seed}"] * len(labs))
            print(f"{tray} seed={seed} {lighting}: matched {len(labs)}/{n_truth}")
    return (np.asarray(rows, dtype=np.float32), np.asarray(labels),
            np.asarray(groups), meas, total_truth)


def rules_label(m, scene_median_len):
    """P3 rules-only primary label (mirrors _analyze_image precedence)."""
    mean_r, mean_g, mean_b = m["mean_rgb"]
    mean_intensity = float(np.mean(m["mean_rgb"]))
    if m["is_blue_tray"]:
        discolored = mean_intensity < 155.0 or (mean_r > mean_b + 40)
    else:
        discolored = (
            mean_intensity < 155.0
            or (mean_r > mean_b + 50 and mean_g < 190)
            or (m["saturation"] > 58.0 and mean_r > mean_b + 38)
        )
    if discolored:
        return "discolored"
    if m["chalk_fraction"] >= 0.20:
        return "chalky"
    if m["length_mm"] < max(2.50, scene_median_len * 0.75):
        return "broken"
    return "good"


def make_model():
    return XGBClassifier(
        n_estimators=500, max_depth=6, learning_rate=0.05,
        subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
        tree_method="hist", device="cpu", n_jobs=4,
        random_state=SEED, objective="multi:softprob",
        num_class=len(LABELS), eval_metric="mlogloss",
    )


def metrics(y_true, y_pred):
    report = classification_report(
        y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
        "per_class": {
            lab: {
                "precision": float(report[lab]["precision"]),
                "recall": float(report[lab]["recall"]),
                "f1_score": float(report[lab]["f1-score"]),
                "support": int(report[lab]["support"]),
            } for lab in LABELS
        },
        "confusion_matrix": {
            "labels": LABELS,
            "matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
        },
    }


def main():
    X, y, groups, meas, total_truth = collect()
    print(f"matched {len(y)}/{total_truth} grains; classes:",
          {lab: int((y == lab).sum()) for lab in LABELS})
    uniq = np.array(sorted(set(groups)))
    rng = np.random.default_rng(SEED)
    rng.shuffle(uniq)
    n = len(uniq)
    test_g = set(uniq[: int(n * 0.2)])
    val_g = set(uniq[int(n * 0.2): int(n * 0.4)])
    train_g = set(uniq[int(n * 0.4):])
    idx = {name: np.array([g in s for g in groups])
           for name, s in [("train", train_g), ("val", val_g), ("test", test_g)]}
    for name, mask in idx.items():
        print(name, int(mask.sum()), "grains,",
              len(set(groups[mask])), "scene groups")
    y_idx = np.array([LABELS.index(v) for v in y])

    model = make_model()
    model.fit(X[idx["train"]], y_idx[idx["train"]])
    val_pred = [LABELS[i] for i in model.predict(X[idx["val"]])]
    test_pred = [LABELS[i] for i in model.predict(X[idx["test"]])]
    val_m = metrics(y[idx["val"]], val_pred)
    test_m = metrics(y[idx["test"]], test_pred)
    print("VAL", json.dumps(val_m, indent=1))
    print("TEST", json.dumps(test_m, indent=1))

    # Rules-only comparison on same held-out test grains. Scene median
    # length approximated by test-set median (rules in app use batch
    # median; close enough for comparison, noted in results).
    test_meas = [m for m, keep in zip(meas, idx["test"]) if keep]
    median_len = float(np.median([m["length_mm"] for m in test_meas]))
    rules_pred = [rules_label(m, median_len) for m in test_meas]
    rules_m = metrics(y[idx["test"]], rules_pred)
    print("RULES TEST", json.dumps(rules_m, indent=1))

    # Final refit on train+val; test metrics above are from train-only.
    final = make_model()
    keep = idx["train"] | idx["val"]
    final.fit(X[keep], y_idx[keep])
    adapter = TabularGrainClassifierAdapter(final, LABELS, framework="xgboost")
    bundle = {
        "model": adapter,
        "feature_names": list(FEATURE_NAMES),
        "labels": LABELS,
        "framework": "xgboost",
        "framework_version": xgboost.__version__,
        "chalk_feature": "P3 batch-relative chalk_fraction",
        "training_data": "simulator only (P4 Track A)",
    }
    model_path = PROJECT_ROOT / "backend" / "model.joblib"
    joblib.dump(bundle, model_path)
    sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
    now = datetime.now(timezone.utc)
    fingerprint = hashlib.sha256(
        X.tobytes() + y.tobytes() + groups.tobytes()).hexdigest()[:16]
    manifest = {
        "artifact_name": "model.joblib",
        "model_file": "model.joblib",
        "model_version": f"2.1.0-{now:%Y%m%d_%H%M%S}",
        "architecture": f"xgboost-cpu ({xgboost.__version__})",
        "framework_version": f"xgboost=={xgboost.__version__}",
        "sha256": sha,
        "size_bytes": model_path.stat().st_size,
        "classes": LABELS,
        "class_mapping": {lab: i for i, lab in enumerate(LABELS)},
        "feature_names": list(FEATURE_NAMES),
        "training_date": now.isoformat(),
        "dataset_fingerprint": fingerprint,
        "training_config": {
            "framework": "xgboost", "device": "CPU", "seed": SEED,
            "n_estimators": 500, "max_depth": 6, "learning_rate": 0.05,
            "subsample": 0.9, "colsample_bytree": 0.9,
            "scenes": "40 dark seeds x3 lightings + 20 blue seeds x2 lightings, 80 grains, touching+jitter",
            "split": "scene-grouped by seed+tray 60/20/20 train/val/test; final refit train+val",
            "chalk_feature": "P3 batch-relative chalk_fraction (current pipeline)",
            "matched_grains": int(len(y)),
            "truth_grains": int(total_truth),
        },
        "evaluation_metrics": {
            "test_samples": int(idx["test"].sum()),
            **test_m,
            "validation": val_m,
            "rules_only_test": rules_m,
            "note": "Held-out SIMULATOR scenes only (train-split model). Not real-world accuracy.",
            "generalization": {
                "varieties": {"status": "UNVERIFIED (insufficient real-world coverage)", "values": []},
                "lighting": {"status": "SIMULATED_ONLY", "values": list(LIGHTING)},
                "cameras": {"status": "UNVERIFIED (insufficient real-world coverage)", "values": []},
                "sessions": {"status": "UNVERIFIED (insufficient real-world coverage)", "values": []},
            },
        },
    }
    manifest_path = PROJECT_ROOT / "backend" / "model_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("saved", model_path, sha, model_path.stat().st_size)
    (PROJECT_ROOT / "training" / "p4_metrics.json").write_text(
        json.dumps({"val": val_m, "test": test_m, "rules_test": rules_m,
                    "matched": int(len(y)), "truth": int(total_truth)},
                   indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
