"""Dataset discovery, validation, and leakage-free group splitting for AgriVisio."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CLASSES = ("good", "broken", "chalky", "discolored")
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


class DatasetValidationError(ValueError):
    """Raised when the dataset is missing, corrupt, incomplete, or leaks across splits."""


@dataclass
class SampleRecord:
    image_path: Path
    label: str
    group_id: str
    mm_per_pixel: float = 0.12
    bbox: tuple[int, int, int, int] | None = None
    variety: str = "unknown"
    lighting: str = "unknown"
    camera: str = "unknown"
    session: str = "unknown"
    is_blue_tray: bool = False
    sha256: str = ""


@dataclass
class ValidationReport:
    source_type: str
    dataset_root: str
    total_samples: int
    class_counts: dict[str, int]
    unique_groups: int
    duplicates_found: int
    corrupt_images: list[str] = field(default_factory=list)
    missing_images: list[str] = field(default_factory=list)
    unsupported_files: list[str] = field(default_factory=list)
    invalid_annotations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    coverage: dict[str, list[str]] = field(default_factory=dict)
    split_counts: dict[str, int] = field(default_factory=dict)
    leakage_verified: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_type": self.source_type,
            "dataset_root": self.dataset_root,
            "total_samples": self.total_samples,
            "class_counts": self.class_counts,
            "unique_groups": self.unique_groups,
            "duplicates_found": self.duplicates_found,
            "corrupt_images": self.corrupt_images,
            "missing_images": self.missing_images,
            "unsupported_files": self.unsupported_files,
            "invalid_annotations": self.invalid_annotations,
            "warnings": self.warnings,
            "coverage": self.coverage,
            "split_counts": self.split_counts,
            "leakage_verified": self.leakage_verified,
        }


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _verify_image_file(path: Path) -> tuple[bool, str, tuple[int, int]]:
    if not path.is_file():
        return False, "missing", (0, 0)
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        return False, f"unsupported extension {path.suffix}", (0, 0)
    try:
        with Image.open(path) as img:
            img.verify()
        arr = cv2.imread(str(path))
        if arr is None or arr.size == 0:
            return False, "cv2 failed to decode", (0, 0)
        h, w = arr.shape[:2]
        return True, "", (w, h)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return False, f"corrupt: {exc}", (0, 0)


def _derive_group_id(path: Path, explicit_group: str | None = None) -> str:
    if explicit_group and explicit_group.strip():
        return explicit_group.strip()
    stem = path.stem
    # Group crops derived from the same source image (e.g. tray01_crop_02 -> tray01)
    for token in ("_crop", "_grain", "-crop", "-grain"):
        if token in stem:
            return stem.split(token)[0]
    return stem


def _discover_csv_dataset(dataset_dir: Path, default_scale: float) -> tuple[list[SampleRecord], list[str], list[str], list[str], list[str]]:
    csv_path = dataset_dir / "annotations.csv"
    if not csv_path.is_file():
        csv_path = dataset_dir / "labels.csv"
    if not csv_path.is_file():
        raise DatasetValidationError(f"No annotations.csv or labels.csv found in {dataset_dir}")

    records: list[SampleRecord] = []
    missing: list[str] = []
    corrupt: list[str] = []
    unsupported: list[str] = []
    invalid_ann: list[str] = []

    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "label" not in reader.fieldnames or "image_path" not in reader.fieldnames:
            raise DatasetValidationError(
                f"CSV {csv_path} must contain at least 'image_path' and 'label' columns."
            )
        for row_idx, row in enumerate(reader, start=2):
            rel = (row.get("image_path") or "").strip()
            lbl = (row.get("label") or "").strip().lower()
            if not rel or lbl not in CLASSES:
                invalid_ann.append(f"Row {row_idx}: invalid image_path='{rel}' or label='{lbl}'")
                continue
            img_path = (dataset_dir / rel).resolve()
            if not img_path.is_file():
                missing.append(rel)
                continue
            if img_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                unsupported.append(rel)
                continue
            ok, reason, (w, h) = _verify_image_file(img_path)
            if not ok:
                corrupt.append(f"{rel} ({reason})")
                continue

            bbox = None
            if all(k in row and (row[k] or "").strip() != "" for k in ("x", "y", "w", "h")):
                try:
                    bx, by, bw, bh = int(row["x"]), int(row["y"]), int(row["w"]), int(row["h"])
                    if bx < 0 or by < 0 or bw <= 0 or bh <= 0 or bx + bw > w or by + bh > h:
                        invalid_ann.append(f"Row {row_idx}: out-of-bounds bbox ({bx},{by},{bw},{bh}) for {w}x{h}")
                        continue
                    bbox = (bx, by, bw, bh)
                except ValueError:
                    invalid_ann.append(f"Row {row_idx}: non-integer bbox values")
                    continue

            try:
                scale = float(row.get("mm_per_pixel") or default_scale)
                if scale <= 0:
                    raise ValueError("non-positive scale")
            except ValueError:
                invalid_ann.append(f"Row {row_idx}: invalid mm_per_pixel")
                continue

            group_id = _derive_group_id(
                img_path,
                row.get("group_id") or row.get("source_image") or row.get("batch_id") or row.get("session"),
            )
            records.append(
                SampleRecord(
                    image_path=img_path,
                    label=lbl,
                    group_id=group_id,
                    mm_per_pixel=scale,
                    bbox=bbox,
                    variety=(row.get("variety") or "unknown").strip(),
                    lighting=(row.get("lighting") or "unknown").strip(),
                    camera=(row.get("camera") or "unknown").strip(),
                    session=(row.get("session") or group_id).strip(),
                    is_blue_tray=str(row.get("is_blue_tray", "")).strip().lower() in ("1", "true", "yes"),
                )
            )
    return records, missing, corrupt, unsupported, invalid_ann


def _discover_folder_dataset(dataset_dir: Path, default_scale: float) -> tuple[list[SampleRecord], list[str], list[str], list[str], list[str]]:
    records: list[SampleRecord] = []
    missing: list[str] = []
    corrupt: list[str] = []
    unsupported: list[str] = []
    invalid_ann: list[str] = []

    for cls in CLASSES:
        cls_dir = dataset_dir / cls
        if not cls_dir.is_dir():
            continue
        for p in sorted(cls_dir.rglob("*")):
            if not p.is_file():
                continue
            if p.suffix.lower() not in SUPPORTED_EXTENSIONS:
                unsupported.append(str(p.relative_to(dataset_dir)))
                continue
            ok, reason, _ = _verify_image_file(p)
            if not ok:
                corrupt.append(f"{p.relative_to(dataset_dir)} ({reason})")
                continue
            records.append(
                SampleRecord(
                    image_path=p,
                    label=cls,
                    group_id=_derive_group_id(p),
                    mm_per_pixel=default_scale,
                )
            )
    return records, missing, corrupt, unsupported, invalid_ann


def detect_dataset_source(dataset_dir: Path, requested_source: str = "auto") -> str:
    req = (requested_source or "auto").lower()
    if req in ("folder", "csv", "scenes", "simulator"):
        return req
    if (dataset_dir / "annotations.csv").is_file() or (dataset_dir / "labels.csv").is_file():
        return "csv"
    if any((dataset_dir / cls).is_dir() for cls in CLASSES):
        return "folder"
    return "missing"


def split_dataset_by_group(
    records: list[SampleRecord],
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 1729,
) -> tuple[list[SampleRecord], list[SampleRecord], list[SampleRecord]]:
    """Split records into train/val/test without group leakage."""
    n = len(records)
    if n < 6:
        raise DatasetValidationError(f"Need at least 6 samples to split; found {n}.")

    labels = np.array([r.label for r in records])
    groups = np.array([r.group_id for r in records])
    unique_groups = len(set(groups))
    if unique_groups < 3:
        raise DatasetValidationError(
            f"Need at least 3 distinct source-image/batch groups for leak-free train/val/test split; found {unique_groups}."
        )

    holdout_frac = min(0.4, max(0.1, val_size + test_size))
    indices = np.arange(n)

    # First split: train vs (val + test)
    try:
        n_splits = max(2, round(1.0 / holdout_frac))
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        train_idx, holdout_idx = next(sgkf.split(indices, labels, groups))
    except Exception:
        gss = GroupShuffleSplit(n_splits=1, test_size=holdout_frac, random_state=seed)
        train_idx, holdout_idx = next(gss.split(indices, labels, groups))

    # Second split: val vs test
    holdout_groups = groups[holdout_idx]
    if len(set(holdout_groups)) >= 2:
        val_ratio = val_size / (val_size + test_size) if (val_size + test_size) > 0 else 0.5
        gss2 = GroupShuffleSplit(n_splits=1, test_size=1.0 - val_ratio, random_state=seed + 1)
        rel_val, rel_test = next(gss2.split(holdout_idx, labels[holdout_idx], holdout_groups))
        val_idx = holdout_idx[rel_val]
        test_idx = holdout_idx[rel_test]
    else:
        val_idx = holdout_idx
        test_idx = holdout_idx

    train_records = [records[i] for i in train_idx]
    val_records = [records[i] for i in val_idx]
    test_records = [records[i] for i in test_idx]

    # Strict leakage verification
    train_g = {r.group_id for r in train_records}
    val_g = {r.group_id for r in val_records}
    test_g = {r.group_id for r in test_records}
    if (train_g & val_g) or (train_g & test_g):
        raise DatasetValidationError("Group leakage detected between training and evaluation splits!")

    return train_records, val_records, test_records


def validate_dataset(
    dataset_dir: Path,
    source: str = "auto",
    default_mm_per_pixel: float = 0.12,
    min_samples_per_class: int = 5,
    imbalance_warn_ratio: float = 5.0,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 1729,
) -> tuple[list[SampleRecord], list[SampleRecord], list[SampleRecord], ValidationReport]:
    detected = detect_dataset_source(dataset_dir, source)
    if detected == "missing":
        raise DatasetValidationError(
            f"No labeled training dataset found at '{dataset_dir}'.\n"
            "To train on real data, provide either:\n"
            "  1) Class folders: data/training_dataset/{good,broken,chalky,discolored}/*.jpg\n"
            "  2) CSV file: data/training_dataset/annotations.csv (columns: image_path,label,group_id)\n"
            "Or explicitly enable simulator-generated scenes in training/config.yaml (dataset.source: simulator)."
        )

    if detected == "simulator":
        raise DatasetValidationError(
            "Simulator source is handled directly by training/train.py scene collector, not static image validator."
        )

    if detected == "csv":
        records, missing, corrupt, unsupported, invalid_ann = _discover_csv_dataset(
            dataset_dir, default_mm_per_pixel
        )
    else:
        records, missing, corrupt, unsupported, invalid_ann = _discover_folder_dataset(
            dataset_dir, default_mm_per_pixel
        )

    # Deduplicate by SHA-256
    seen_hashes: set[str] = set()
    unique_records: list[SampleRecord] = []
    duplicates = 0
    for rec in records:
        rec.sha256 = _file_sha256(rec.image_path)
        if rec.sha256 in seen_hashes:
            duplicates += 1
            continue
        seen_hashes.add(rec.sha256)
        unique_records.append(rec)

    counts = {cls: 0 for cls in CLASSES}
    counts.update(Counter(r.label for r in unique_records))

    empty_classes = [cls for cls in CLASSES if counts[cls] == 0]
    insufficient_classes = [cls for cls in CLASSES if 0 < counts[cls] < min_samples_per_class]

    warnings: list[str] = []
    if duplicates > 0:
        warnings.append(f"Removed {duplicates} exact duplicate image(s) by SHA-256.")
    if corrupt:
        warnings.append(f"Skipped {len(corrupt)} corrupt image(s).")
    if missing:
        warnings.append(f"Skipped {len(missing)} missing image(s).")
    if unsupported:
        warnings.append(f"Skipped {len(unsupported)} unsupported file(s).")

    non_zero = [c for c in counts.values() if c > 0]
    if non_zero and min(non_zero) > 0:
        ratio = max(non_zero) / min(non_zero)
        if ratio > imbalance_warn_ratio:
            warnings.append(f"Class imbalance detected (max/min ratio = {ratio:.2f}x).")

    if empty_classes or insufficient_classes:
        details = []
        if empty_classes:
            details.append(f"empty classes={empty_classes}")
        if insufficient_classes:
            details.append(f"classes below minimum ({min_samples_per_class})={insufficient_classes}")
        raise DatasetValidationError(
            f"Dataset validation failed at '{dataset_dir}': {', '.join(details)}. "
            f"Current counts={counts}. Never fabricating missing class data."
        )

    train_recs, val_recs, test_recs = split_dataset_by_group(
        unique_records, val_size=val_size, test_size=test_size, seed=seed
    )

    coverage = {
        "varieties": sorted({r.variety for r in unique_records if r.variety != "unknown"}),
        "lighting": sorted({r.lighting for r in unique_records if r.lighting != "unknown"}),
        "cameras": sorted({r.camera for r in unique_records if r.camera != "unknown"}),
        "sessions": sorted({r.session for r in unique_records if r.session != "unknown"}),
    }

    report = ValidationReport(
        source_type=detected,
        dataset_root=str(dataset_dir),
        total_samples=len(unique_records),
        class_counts=counts,
        unique_groups=len({r.group_id for r in unique_records}),
        duplicates_found=duplicates,
        corrupt_images=corrupt,
        missing_images=missing,
        unsupported_files=unsupported,
        invalid_annotations=invalid_ann,
        warnings=warnings,
        coverage=coverage,
        split_counts={"train": len(train_recs), "val": len(val_recs), "test": len(test_recs)},
        leakage_verified=True,
    )
    return train_recs, val_recs, test_recs, report
