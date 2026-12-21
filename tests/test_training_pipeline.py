"""Tests for AgriVisio GPU-accelerated training automation (without full training)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.classifier_adapter import TabularGrainClassifierAdapter
from backend.grain_analysis import FEATURE_NAMES, ModelIntegrityError, verify_model_integrity
from training.dataset_validator import CLASSES, DatasetValidationError, validate_dataset
from training.evaluate import evaluate_model
from training.export_model import (
    export_model_bundle,
    promote_exported_model,
    rollback_production_model,
    verify_exported_artifact,
)
from training.hardware_detection import (
    confirm_cpu_fallback,
    detect_hardware,
    format_hardware_report,
)
from training.train import build_parser, load_config, run_pipeline


def _make_grain_image(path: Path, color_bgr: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    cv2.ellipse(img, (32, 32), (18, 7), 0, 0, 360, color_bgr, -1)
    cv2.imwrite(str(path), img)


def test_hardware_detection_and_cpu_fallback_handling():
    hw = detect_hardware(prefer_gpu=True, requested_framework="auto")
    assert hw.python_version
    assert hw.cpu_cores >= 1
    assert hw.training_device in ("CUDA", "CPU")
    report_text = format_hardware_report(hw, dataset_summary="test-fixture")
    assert "AGRIVISIO TRAINING INITIALIZATION" in report_text
    assert "Training device:" in report_text

    # Non-interactive GPU-unavailable refusal unless allow_cpu=True
    assert confirm_cpu_fallback("No CUDA", allow_cpu=False, interactive=False) is False
    assert confirm_cpu_fallback("No CUDA", allow_cpu=True, interactive=False) is True


def test_config_loading():
    cfg = load_config(PROJECT_ROOT / "training" / "config.yaml")
    assert cfg["project"]["classes"] == list(CLASSES)
    assert cfg["project"]["feature_names"] == list(FEATURE_NAMES)
    assert cfg["training"]["seed"] == 1729


def test_dataset_validation_missing_dataset_raises(tmp_path: Path):
    with pytest.raises(DatasetValidationError, match="No labeled training dataset found"):
        validate_dataset(tmp_path / "does_not_exist")


def test_dataset_validation_group_split_and_integrity(tmp_path: Path):
    colors = {
        "good": (210, 220, 225),
        "broken": (190, 200, 205),
        "chalky": (250, 250, 250),
        "discolored": (60, 120, 190),
    }
    # Create 6 distinct source groups per class (no group leakage)
    for cls, bgr in colors.items():
        for g in range(6):
            # Vary pixel slightly so SHA-256 is unique per sample
            c = (bgr[0], bgr[1], max(0, bgr[2] - g * 3))
            _make_grain_image(tmp_path / cls / f"batch{g}_crop_1.png", c)

    # Add one corrupt file and one duplicate to verify detection
    (tmp_path / "good" / "corrupt.png").write_bytes(b"not-an-image")
    dup_src = (tmp_path / "good" / "batch0_crop_1.png").read_bytes()
    (tmp_path / "good" / "batch99_dup.png").write_bytes(dup_src)

    train_r, val_r, test_r, report = validate_dataset(
        tmp_path,
        source="folder",
        min_samples_per_class=5,
        val_size=0.17,
        test_size=0.17,
        seed=42,
    )
    assert report.leakage_verified is True
    assert report.duplicates_found == 1
    assert len(report.corrupt_images) == 1
    assert {r.group_id for r in train_r}.isdisjoint({r.group_id for r in val_r})
    assert {r.group_id for r in train_r}.isdisjoint({r.group_id for r in test_r})


def test_training_startup_dry_run():
    parser = build_parser()
    args = parser.parse_args(["--source", "simulator", "--allow-cpu", "--yes", "--dry-run"])
    rc = run_pipeline(args)
    assert rc == 0


def test_export_manifest_integrity_and_rollback(tmp_path: Path):
    rng = np.random.default_rng(7)
    X = rng.normal(loc=5.0, scale=1.5, size=(40, len(FEATURE_NAMES))).astype(np.float32)
    y = np.array([CLASSES[i % 4] for i in range(40)], dtype=object)

    rf = RandomForestClassifier(n_estimators=10, random_state=7).fit(X, y)
    adapter = TabularGrainClassifierAdapter(rf, classes=list(rf.classes_), framework="sklearn-test")

    metrics = evaluate_model(adapter, X[:12], y[:12])
    assert "confusion_matrix" in metrics
    assert metrics["generalization"]["varieties"]["status"].startswith("UNVERIFIED")

    export_dir = tmp_path / "exports"
    model_path, manifest_path = export_model_bundle(
        model_adapter=adapter,
        export_dir=export_dir,
        model_version="test-1.0",
        framework_version="scikit-learn-test",
        dataset_fingerprint="abc123",
        training_config={"seed": 7},
        evaluation_metrics=metrics,
    )

    manifest = verify_exported_artifact(model_path, manifest_path)
    assert manifest["sha256"]
    assert verify_model_integrity(model_path, manifest_path)["model_version"] == "test-1.0"

    # Tampering must fail closed
    model_path.write_bytes(model_path.read_bytes() + b"\x00")
    with pytest.raises(ModelIntegrityError):
        verify_exported_artifact(model_path, manifest_path)

    # Re-export cleanly and test safe promote + rollback
    model_path, manifest_path = export_model_bundle(
        model_adapter=adapter,
        export_dir=export_dir,
        model_version="test-2.0",
        framework_version="scikit-learn-test",
        dataset_fingerprint="def456",
        training_config={"seed": 7},
        evaluation_metrics=metrics,
    )
    prod_model = tmp_path / "prod" / "model.joblib"
    prod_manifest = tmp_path / "prod" / "model_manifest.json"
    prod_model.parent.mkdir(parents=True, exist_ok=True)
    prod_model.write_bytes(b"old-model")
    prod_manifest.write_text(json.dumps({"sha256": "old"}), encoding="utf-8")

    backup_dir = promote_exported_model(
        model_path, manifest_path, prod_model, prod_manifest, tmp_path / "backups"
    )
    assert backup_dir is not None and (backup_dir / "model.joblib").is_file()
    assert verify_model_integrity(prod_model, prod_manifest)["model_version"] == "test-2.0"

    # Test rollback with a valid backup
    valid_bkp = tmp_path / "valid_bkp"
    valid_bkp.mkdir()
    (valid_bkp / "model.joblib").write_bytes(model_path.read_bytes())
    (valid_bkp / "model_manifest.json").write_text(manifest_path.read_text(encoding="utf-8"), encoding="utf-8")
    rollback_production_model(valid_bkp, prod_model, prod_manifest)
    assert verify_model_integrity(prod_model, prod_manifest)["model_version"] == "test-2.0"
