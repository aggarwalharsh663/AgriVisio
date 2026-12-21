"""Reproducible GPU-accelerated training pipeline for AgriVisio."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import random
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.calibration import calibrate
from backend.classifier_adapter import TabularGrainClassifierAdapter
from backend.grain_analysis import (
    FEATURE_NAMES,
    _measure_grain_details,
    feature_vector,
    segment_grains,
)
from backend.simulator import LIGHTING, make_scene
from backend.train_classifier import _match_scene
from training.dataset_validator import (
    CLASSES,
    DatasetValidationError,
    SampleRecord,
    detect_dataset_source,
    split_dataset_by_group,
    validate_dataset,
)
from training.evaluate import evaluate_model, save_evaluation_report
from training.export_model import export_model_bundle, promote_exported_model
from training.hardware_detection import (
    HardwareReport,
    confirm_cpu_fallback,
    detect_hardware,
    format_hardware_report,
)


def _parse_simple_yaml(text: str) -> dict[str, Any]:
    """Minimal indentation-based YAML parser for training/config.yaml when PyYAML is absent."""
    root: dict[str, Any] = {}
    stack: list[tuple[int, Any]] = [(-1, root)]

    def _cast(val: str) -> Any:
        low = val.lower()
        if low == "true":
            return True
        if low == "false":
            return False
        if low in ("null", "none", "~"):
            return None
        try:
            return int(val)
        except ValueError:
            pass
        try:
            return float(val)
        except ValueError:
            pass
        return val.strip("\"'")

    for raw_line in text.splitlines():
        stripped = raw_line.split("#", 1)[0].rstrip()
        if not stripped.strip():
            continue
        indent = len(stripped) - len(stripped.lstrip(" "))
        content = stripped.strip()

        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]

        if content.startswith("- "):
            item = _cast(content[2:].strip())
            if isinstance(parent, list):
                parent.append(item)
            continue

        key, _, rest = content.partition(":")
        key = key.strip()
        val_str = rest.strip()
        if val_str == "":
            # Peek next non-empty line to see if list or dict
            container: Any = {}
            idx = text.splitlines().index(raw_line)
            for nxt in text.splitlines()[idx + 1 :]:
                ns = nxt.split("#", 1)[0].strip()
                if ns:
                    if ns.startswith("- "):
                        container = []
                    break
            parent[key] = container
            stack.append((indent, container))
        else:
            parent[key] = _cast(val_str)
    return root


def load_config(config_path: Path) -> dict[str, Any]:
    if not config_path.is_file():
        raise FileNotFoundError(f"Training configuration not found: {config_path}")
    text = config_path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(text)
    except ImportError:
        data = _parse_simple_yaml(text)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML config structure in {config_path}")
    return data


def _setup_logger(logs_dir: Path, stamp: str) -> tuple[logging.Logger, Path]:
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / f"train_{stamp}.log"
    logger = logging.getLogger(f"agrivisio.training.{stamp}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(formatter)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(formatter)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger, log_path


def _extract_features_from_records(
    records: list[SampleRecord], logger: logging.Logger
) -> tuple[np.ndarray, np.ndarray]:
    features: list[list[float]] = []
    labels: list[str] = []

    for rec in records:
        image = cv2.imread(str(rec.image_path))
        if image is None:
            continue
        if rec.bbox is not None:
            bx, by, bw, bh = rec.bbox
            image = image[by : by + bh, bx : bx + bw]
            if image.size == 0:
                continue

        contours = segment_grains(
            image,
            mm_per_pixel=rec.mm_per_pixel,
            ignore_calibration_card=False,
            split_touching=False,
        )
        if contours:
            # Pick the largest segmented grain contour in the crop
            contour = max(contours, key=cv2.contourArea)
        else:
            # Fallback for tightly cropped single-grain images: threshold non-black foreground
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            _, mask = cv2.threshold(gray, 25, 255, cv2.THRESH_BINARY)
            found, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not found:
                logger.warning("Skipping sample with no foreground grain pixels: %s", rec.image_path.name)
                continue
            contour = max(found, key=cv2.contourArea)

        measurement, saturation = _measure_grain_details(
            contour, image, rec.mm_per_pixel, is_blue_tray=rec.is_blue_tray
        )
        features.append(feature_vector(measurement, saturation))
        labels.append(rec.label)

    if not features:
        raise DatasetValidationError("No valid grain features could be extracted from dataset records.")
    return np.asarray(features, dtype=np.float32), np.asarray(labels, dtype=object)


def _collect_simulator_splits(
    scene_count: int,
    grains_per_scene: int,
    seed: int,
    val_size: float,
    test_size: float,
    logger: logging.Logger,
) -> tuple[
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
    dict[str, Any],
]:
    if scene_count < 5:
        raise ValueError("simulator.scene_count must be at least 5 for group-isolated splits.")
    feature_rows: list[list[float]] = []
    labels: list[str] = []
    groups: list[int] = []

    with tempfile.TemporaryDirectory(prefix="agrivisio-gpu-sim-") as tmp_dir:
        for offset in range(scene_count):
            scene_seed = seed + offset
            for lighting in LIGHTING:
                scene_dir = Path(tmp_dir) / f"seed-{scene_seed}" / lighting
                scene = make_scene(
                    seed=scene_seed,
                    n_grains=grains_per_scene,
                    lighting=lighting,
                    out_dir=str(scene_dir),
                )
                calibrated_path = scene_dir / "calibrated.jpg"
                calibrate(
                    scene["photo_path"],
                    scene["card_patches"],
                    scene["card_true_rgb"],
                    str(calibrated_path),
                )
                image = cv2.imread(str(calibrated_path))
                if image is None:
                    raise OSError(f"Failed to read calibrated simulator scene: {calibrated_path}")
                gt = json.loads(Path(scene["ground_truth_path"]).read_text(encoding="utf-8"))["grains"]
                s_feats, s_labels = _match_scene(image, gt, scene["mm_per_pixel"])
                feature_rows.extend(s_feats)
                labels.extend(s_labels)
                groups.extend([scene_seed] * len(s_labels))

    X_all = np.asarray(feature_rows, dtype=np.float32)
    y_all = np.asarray(labels, dtype=object)
    g_all = np.asarray(groups)

    unique_seeds = sorted(set(groups))
    n_val = max(1, round(len(unique_seeds) * val_size))
    n_test = max(1, round(len(unique_seeds) * test_size))
    rng = np.random.default_rng(seed)
    shuffled = list(rng.permutation(unique_seeds))
    val_seeds = set(shuffled[:n_val])
    test_seeds = set(shuffled[n_val : n_val + n_test])
    train_seeds = set(shuffled[n_val + n_test :])

    train_mask = np.isin(g_all, list(train_seeds))
    val_mask = np.isin(g_all, list(val_seeds))
    test_mask = np.isin(g_all, list(test_seeds))

    logger.info(
        "Simulator splits (grouped by seed): train=%d (%d seeds), val=%d (%d seeds), test=%d (%d seeds)",
        int(train_mask.sum()),
        len(train_seeds),
        int(val_mask.sum()),
        len(val_seeds),
        int(test_mask.sum()),
        len(test_seeds),
    )

    meta = {
        "source_type": "simulator",
        "total_samples": int(len(y_all)),
        "unique_groups": len(unique_seeds),
        "coverage": {"lighting": list(LIGHTING), "varieties": [], "cameras": [], "sessions": []},
        "split_counts": {
            "train": int(train_mask.sum()),
            "val": int(val_mask.sum()),
            "test": int(test_mask.sum()),
        },
    }
    return (
        (X_all[train_mask], y_all[train_mask]),
        (X_all[val_mask], y_all[val_mask]),
        (X_all[test_mask], y_all[test_mask]),
        meta,
    )


def _augment_optical_features(
    X_train: np.ndarray,
    y_train: np.ndarray,
    aug_cfg: dict[str, Any],
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply conservative optical/white-balance jitter to training features only."""
    if not aug_cfg.get("enabled", False) or len(X_train) == 0:
        return X_train, y_train

    rng = np.random.default_rng(seed + 101)
    b_jit = float(aug_cfg.get("brightness_jitter_max", 0.06))
    c_jit = float(aug_cfg.get("color_temp_shift_max", 6.0))

    X_aug = X_train.copy()
    # Indices: 4=mean_red, 5=mean_green, 6=mean_blue, 7=saturation
    scale = rng.uniform(1.0 - b_jit, 1.0 + b_jit, size=(len(X_aug), 1)).astype(np.float32)
    temp_shift = rng.uniform(-c_jit, c_jit, size=len(X_aug)).astype(np.float32)

    X_aug[:, 4:7] = np.clip(X_aug[:, 4:7] * scale, 0.0, 255.0)
    X_aug[:, 4] = np.clip(X_aug[:, 4] + temp_shift, 0.0, 255.0)
    X_aug[:, 6] = np.clip(X_aug[:, 6] - temp_shift, 0.0, 255.0)
    X_aug[:, 7] = np.clip(X_aug[:, 7] + np.abs(temp_shift) * 0.4, 0.0, 255.0)

    return np.vstack([X_train, X_aug]), np.concatenate([y_train, y_train])


def _train_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    cfg: dict[str, Any],
    use_cuda: bool,
    checkpoint_dir: Path,
    stamp: str,
    logger: logging.Logger,
) -> tuple[TabularGrainClassifierAdapter, str]:
    import xgboost as xgb  # type: ignore

    label_to_idx = {cls: i for i, cls in enumerate(CLASSES)}
    y_train_idx = np.asarray([label_to_idx[str(y)] for y in y_train], dtype=np.int32)
    y_val_idx = np.asarray([label_to_idx[str(y)] for y in y_val], dtype=np.int32)

    t_cfg = cfg["training"]
    device = "cuda" if use_cuda else "cpu"
    logger.info(
        "Starting XGBoost training on device=%s (epochs=%d, lr=%.4f, max_depth=%d)",
        device,
        int(t_cfg["epochs"]),
        float(t_cfg["learning_rate"]),
        int(t_cfg["max_depth"]),
    )

    clf = xgb.XGBClassifier(
        n_estimators=int(t_cfg["epochs"]),
        learning_rate=float(t_cfg["learning_rate"]),
        max_depth=int(t_cfg["max_depth"]),
        subsample=float(t_cfg["subsample"]),
        colsample_bytree=float(t_cfg["colsample_bytree"]),
        tree_method="hist",
        device=device,
        early_stopping_rounds=int(t_cfg["early_stopping_rounds"]),
        eval_metric="mlogloss",
        random_state=int(t_cfg["seed"]),
    )

    clf.fit(
        X_train,
        y_train_idx,
        eval_set=[(X_train, y_train_idx), (X_val, y_val_idx)],
        verbose=50,
    )

    best_iter = getattr(clf, "best_iteration", None)
    logger.info("XGBoost training complete (best_iteration=%s).", best_iter)

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = checkpoint_dir / f"xgb_best_{stamp}.json"
    clf.save_model(str(ckpt_path))
    logger.info("Saved best XGBoost checkpoint to %s", ckpt_path)

    adapter = TabularGrainClassifierAdapter(
        estimator=clf,
        classes=CLASSES,
        framework=f"xgboost-{device} ({xgb.__version__})",
    )
    return adapter, f"xgboost=={xgb.__version__}"


def _train_sklearn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    cfg: dict[str, Any],
    checkpoint_dir: Path,
    stamp: str,
    logger: logging.Logger,
) -> tuple[TabularGrainClassifierAdapter, str]:
    import sklearn

    t_cfg = cfg["training"]
    logger.info(
        "Starting Scikit-learn RandomForestClassifier training on CPU (n_estimators=%d)",
        int(t_cfg["n_estimators"]),
    )
    clf = RandomForestClassifier(
        n_estimators=int(t_cfg["n_estimators"]),
        class_weight="balanced_subsample",
        min_samples_leaf=int(t_cfg["min_samples_leaf"]),
        random_state=int(t_cfg["seed"]),
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = checkpoint_dir / f"rf_best_{stamp}.joblib"
    joblib.dump(clf, ckpt_path)
    logger.info("Saved Scikit-learn checkpoint to %s", ckpt_path)

    adapter = TabularGrainClassifierAdapter(
        estimator=clf,
        classes=list(clf.classes_),
        framework=f"scikit-learn-cpu ({sklearn.__version__})",
    )
    return adapter, f"scikit-learn=={sklearn.__version__}"


def run_pipeline(args: argparse.Namespace) -> int:
    config_path = (PROJECT_ROOT / args.config).resolve() if not args.config.is_absolute() else args.config
    cfg = load_config(config_path)

    seed = int(cfg["training"]["seed"])
    random.seed(seed)
    np.random.seed(seed)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    paths_cfg = cfg["paths"]
    logs_dir = PROJECT_ROOT / paths_cfg["logs_dir"]
    ckpt_dir = PROJECT_ROOT / paths_cfg["checkpoints_dir"]
    reports_dir = PROJECT_ROOT / paths_cfg["reports_dir"]
    exports_dir = PROJECT_ROOT / paths_cfg["exports_dir"]
    backups_dir = PROJECT_ROOT / paths_cfg["backups_dir"]

    logger, log_path = _setup_logger(logs_dir, stamp)

    hw: HardwareReport = detect_hardware(
        prefer_gpu=bool(cfg["hardware"]["prefer_gpu"]),
        requested_framework=str(cfg["training"]["framework"]),
    )

    ds_cfg = cfg["dataset"]
    source = args.source or ds_cfg["source"]
    dataset_dir = (PROJECT_ROOT / (args.dataset_dir or ds_cfg["dataset_dir"])).resolve()
    resolved_source = detect_dataset_source(dataset_dir, source)

    ds_summary = (
        f"simulator ({ds_cfg['simulator']['scene_count']} seeds x {len(LIGHTING)} lightings)"
        if resolved_source == "simulator"
        else f"{resolved_source} @ {dataset_dir.name}"
    )

    print()
    print(format_hardware_report(hw, dataset_summary=ds_summary))
    print()

    if not hw.cuda_available and cfg["hardware"]["prefer_gpu"]:
        if not confirm_cpu_fallback(
            hw.cuda_framework_reason,
            allow_cpu=args.allow_cpu,
            interactive=not args.yes,
        ):
            logger.error("Aborted: GPU/CUDA unavailable and CPU fallback was not confirmed.")
            return 2

    # Validate dataset BEFORE asking for training confirmation
    if resolved_source == "simulator":
        sim_cfg = ds_cfg["simulator"]
        if args.dry_run:
            dataset_meta = {
                "source_type": "simulator",
                "total_samples": sim_cfg["scene_count"] * len(LIGHTING) * sim_cfg["grains_per_scene"],
                "unique_groups": sim_cfg["scene_count"],
                "coverage": {"lighting": list(LIGHTING), "varieties": [], "cameras": [], "sessions": []},
                "split_counts": {"train": 0, "val": 0, "test": 0},
            }
            X_train = y_train = X_val = y_val = X_test = y_test = None
        else:
            (X_train, y_train), (X_val, y_val), (X_test, y_test), dataset_meta = _collect_simulator_splits(
                scene_count=int(sim_cfg["scene_count"]),
                grains_per_scene=int(sim_cfg["grains_per_scene"]),
                seed=seed,
                val_size=float(ds_cfg["val_size"]),
                test_size=float(ds_cfg["test_size"]),
                logger=logger,
            )
    else:
        train_recs, val_recs, test_recs, val_report = validate_dataset(
            dataset_dir=dataset_dir,
            source=source,
            default_mm_per_pixel=float(ds_cfg["default_mm_per_pixel"]),
            min_samples_per_class=int(ds_cfg["min_samples_per_class"]),
            imbalance_warn_ratio=float(ds_cfg["imbalance_warn_ratio"]),
            val_size=float(ds_cfg["val_size"]),
            test_size=float(ds_cfg["test_size"]),
            seed=seed,
        )
        dataset_meta = val_report.to_dict()
        logger.info(
            "Dataset validated: total=%d, classes=%s, splits=%s, leakage_verified=%s",
            val_report.total_samples,
            val_report.class_counts,
            val_report.split_counts,
            val_report.leakage_verified,
        )
        for w in val_report.warnings:
            logger.warning("Dataset warning: %s", w)
        if not args.dry_run:
            X_train, y_train = _extract_features_from_records(train_recs, logger)
            X_val, y_val = _extract_features_from_records(val_recs, logger)
            X_test, y_test = _extract_features_from_records(test_recs, logger)
        else:
            X_train = y_train = X_val = y_val = X_test = y_test = None

    batch_size = hw.recommended_batch_size if cfg["training"]["batch_size"] == "auto" else int(cfg["training"]["batch_size"])
    print("TRAINING CONFIGURATION")
    print("----------------------")
    print(f"Framework:      {hw.selected_framework} ({hw.training_device})")
    print(f"Batch size:     {batch_size}")
    print(f"Epochs / trees: {cfg['training']['epochs'] if hw.selected_framework == 'xgboost' else cfg['training']['n_estimators']}")
    print(f"Learning rate:  {cfg['training']['learning_rate']}")
    print(f"Seed:           {seed}")
    print(f"Checkpoints:    {ckpt_dir}")
    print(f"Export dir:     {exports_dir}")
    print(f"Auto-promote:   {bool(args.promote)}")

    if args.dry_run:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        exports_dir.mkdir(parents=True, exist_ok=True)
        reports_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Dry-run completed successfully. All paths, hardware, and dataset checks passed.")
        return 0

    if not args.yes and sys.stdin.isatty():
        confirm = input("\nStart training with this configuration? [y/N]: ").strip().lower()
        if confirm not in ("y", "yes"):
            logger.info("Training cancelled by user before start.")
            return 0

    t_start = time.perf_counter()
    aug_cfg = cfg["training"].get("augmentation", {})
    X_train_fit, y_train_fit = _augment_optical_features(X_train, y_train, aug_cfg, seed)
    if hw.selected_framework == "xgboost":
        adapter, fw_version = _train_xgboost(
            X_train_fit, y_train_fit, X_val, y_val, cfg, hw.cuda_available, ckpt_dir, stamp, logger
        )
    else:
        adapter, fw_version = _train_sklearn(
            X_train_fit, y_train_fit, cfg, ckpt_dir, stamp, logger
        )
    train_seconds = round(time.perf_counter() - t_start, 2)
    logger.info("Training finished in %.2fs", train_seconds)

    # Evaluate on held-out test set
    metrics = evaluate_model(
        adapter,
        X_test,
        y_test,
        coverage=dataset_meta.get("coverage"),
        dataset_source=dataset_meta.get("source_type", "unknown"),
    )
    metrics["training_seconds"] = train_seconds
    metrics["training_device"] = hw.training_device

    ds_fp = hashlib.sha256(json.dumps(dataset_meta, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    model_version = f"2.0.0-{stamp}"

    exported_model, exported_manifest = export_model_bundle(
        model_adapter=adapter,
        export_dir=exports_dir,
        model_version=model_version,
        framework_version=fw_version,
        dataset_fingerprint=ds_fp,
        training_config={
            "framework": hw.selected_framework,
            "device": hw.training_device,
            "seed": seed,
            "batch_size": batch_size,
            "epochs": cfg["training"]["epochs"],
            "learning_rate": cfg["training"]["learning_rate"],
        },
        evaluation_metrics=metrics,
    )
    metrics["model_size_bytes"] = exported_model.stat().st_size
    metrics["model_size_mb"] = round(exported_model.stat().st_size / (1024 * 1024), 3)
    report_path = save_evaluation_report(metrics, reports_dir / f"eval_{stamp}.json")

    logger.info(
        "Evaluation complete: test_accuracy=%.4f, macro_f1=%.4f, report=%s",
        metrics["accuracy"],
        metrics["macro_f1"],
        report_path,
    )
    logger.info("Exported verified model to %s (manifest: %s)", exported_model, exported_manifest)

    if args.promote:
        backup = promote_exported_model(
            exported_model,
            exported_manifest,
            PROJECT_ROOT / paths_cfg["production_model"],
            PROJECT_ROOT / paths_cfg["production_manifest"],
            backups_dir,
        )
        logger.info("Promoted new model to production. Rollback backup saved at: %s", backup)
    else:
        logger.info(
            "Production model left untouched. To promote after review, run: "
            "python training/export_model.py (or re-run with --promote)."
        )

    # Clean up GPU memory
    del adapter
    gc.collect()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AgriVisio GPU-Accelerated Training Pipeline")
    parser.add_argument("--config", type=Path, default=Path("training/config.yaml"))
    parser.add_argument("--source", choices=["auto", "folder", "csv", "simulator"], default=None)
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--allow-cpu", action="store_true", help="Allow CPU fallback without prompt")
    parser.add_argument("--yes", "-y", action="store_true", help="Skip confirmation prompt")
    parser.add_argument("--dry-run", action="store_true", help="Validate hardware, dataset, and paths without training")
    parser.add_argument("--promote", action="store_true", help="Promote verified export to backend/model.joblib with backup")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        return run_pipeline(args)
    except DatasetValidationError as exc:
        print(f"\n[DATASET ERROR] {exc}", file=sys.stderr)
        return 3
    except Exception as exc:
        print(f"\n[TRAINING ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
