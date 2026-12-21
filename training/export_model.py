"""Model export, SHA-256 manifest generation, loader verification, and safe promotion."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.grain_analysis import FEATURE_NAMES, verify_model_integrity


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest().lower()


def export_model_bundle(
    model_adapter: Any,
    export_dir: Path,
    model_version: str,
    framework_version: str,
    dataset_fingerprint: str,
    training_config: dict[str, Any],
    evaluation_metrics: dict[str, Any],
    extra_metadata: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Export model.joblib + model_manifest.json and verify compatibility with grain_analysis."""
    export_dir.mkdir(parents=True, exist_ok=True)
    model_path = export_dir / "model.joblib"
    manifest_path = export_dir / "model_manifest.json"

    bundle = {
        "model": model_adapter,
        "feature_names": list(FEATURE_NAMES),
        "model_version": model_version,
        "dataset_fingerprint": dataset_fingerprint,
    }
    if extra_metadata:
        bundle.update(extra_metadata)

    joblib.dump(bundle, model_path)
    sha256_hex = compute_sha256(model_path)
    size_bytes = model_path.stat().st_size

    manifest = {
        "artifact_name": model_path.name,
        "model_file": model_path.name,
        "model_version": model_version,
        "architecture": getattr(model_adapter, "framework", "unknown"),
        "framework_version": framework_version,
        "sha256": sha256_hex,
        "size_bytes": size_bytes,
        "classes": [str(c) for c in model_adapter.classes_],
        "class_mapping": {str(c): idx for idx, c in enumerate(model_adapter.classes_)},
        "feature_names": list(FEATURE_NAMES),
        "training_date": datetime.now(timezone.utc).isoformat(),
        "dataset_fingerprint": dataset_fingerprint,
        "training_config": training_config,
        "evaluation_metrics": evaluation_metrics,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Fail-closed verification against production integrity & inference contract
    verify_exported_artifact(model_path, manifest_path)
    return model_path, manifest_path


def verify_exported_artifact(model_path: Path, manifest_path: Path) -> dict[str, Any]:
    """Verify SHA-256 manifest and AgriVisio inference interface compatibility."""
    manifest = verify_model_integrity(model_path, manifest_path)
    bundle = joblib.load(model_path)
    if not isinstance(bundle, dict) or "model" not in bundle:
        raise RuntimeError(f"Exported bundle at {model_path} is malformed.")
    if bundle.get("feature_names") != list(FEATURE_NAMES):
        raise RuntimeError("Exported feature_names do not match FEATURE_NAMES.")

    model = bundle["model"]
    if not hasattr(model, "feature_importances_"):
        raise RuntimeError("Exported model lacks feature_importances_ required by AgriVisio.")
    if len(model.feature_importances_) != len(FEATURE_NAMES):
        raise RuntimeError("Exported feature_importances_ length mismatch.")

    sample = np.array([[7.5, 2.2, 3.4, 0.05, 210.0, 205.0, 195.0, 18.0]], dtype=np.float32)
    probs = model.predict_proba(sample)
    if probs.shape != (1, 4):
        raise RuntimeError(f"Unexpected predict_proba output shape: {probs.shape}")
    return manifest


def promote_exported_model(
    exported_model: Path,
    exported_manifest: Path,
    prod_model: Path,
    prod_manifest: Path,
    backups_dir: Path,
) -> Path | None:
    """Safely back up existing production model before promoting a verified export."""
    verify_exported_artifact(exported_model, exported_manifest)

    backup_subdir: Path | None = None
    if prod_model.is_file() or prod_manifest.is_file():
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        backup_subdir = backups_dir / f"backup_{stamp}"
        backup_subdir.mkdir(parents=True, exist_ok=True)
        if prod_model.is_file():
            shutil.copy2(prod_model, backup_subdir / prod_model.name)
        if prod_manifest.is_file():
            shutil.copy2(prod_manifest, backup_subdir / prod_manifest.name)

    prod_model.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(exported_model, prod_model)
    shutil.copy2(exported_manifest, prod_manifest)
    verify_exported_artifact(prod_model, prod_manifest)
    return backup_subdir


def rollback_production_model(
    backup_dir: Path,
    prod_model: Path,
    prod_manifest: Path,
) -> None:
    """Restore a previously backed-up production model and verify its integrity."""
    src_model = backup_dir / prod_model.name
    src_manifest = backup_dir / prod_manifest.name
    if not src_model.is_file() or not src_manifest.is_file():
        raise FileNotFoundError(f"Incomplete rollback backup in {backup_dir}")
    verify_exported_artifact(src_model, src_manifest)
    shutil.copy2(src_model, prod_model)
    shutil.copy2(src_manifest, prod_manifest)
    verify_exported_artifact(prod_model, prod_manifest)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="AgriVisio Model Export & Promotion Tool")
    parser.add_argument("--promote", action="store_true", help="Promote training/exports/model.joblib to backend/")
    parser.add_argument("--rollback", type=Path, default=None, help="Restore production model from backup directory")
    args = parser.parse_args()

    prod_m = PROJECT_ROOT / "backend" / "model.joblib"
    prod_mf = PROJECT_ROOT / "backend" / "model_manifest.json"
    if args.rollback:
        rollback_production_model(args.rollback.resolve(), prod_m, prod_mf)
        print(f"Rolled back production model from {args.rollback}")
    elif args.promote:
        exp_m = PROJECT_ROOT / "training" / "exports" / "model.joblib"
        exp_mf = PROJECT_ROOT / "training" / "exports" / "model_manifest.json"
        bkp = promote_exported_model(exp_m, exp_mf, prod_m, prod_mf, PROJECT_ROOT / "training" / "backups")
        print(f"Promoted exported model to {prod_m} (backup: {bkp})")
    else:
        exp_m = PROJECT_ROOT / "training" / "exports" / "model.joblib"
        exp_mf = PROJECT_ROOT / "training" / "exports" / "model_manifest.json"
        mf = verify_exported_artifact(exp_m, exp_mf)
        print(f"Verified export: {exp_m} (SHA-256: {mf['sha256']})")
