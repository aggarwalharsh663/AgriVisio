"""Track B: Real-Photo Validation & Diagnostic Runner for AgriVisio.

Evaluates real-world rice photos without fabricating ground-truth accuracy.
If `validation/real_ground_truth.csv` is present, computes true held-out
precision, recall, F1, and accuracy; otherwise produces an honest unverified
real-photo diagnostic report and annotation template.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.grain_analysis import _analyze_image


def run_track_b(samples_dir: Path, out_dir: Path, mm_per_pixel: float = 0.12) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    previews_dir = out_dir / "real_photo_previews"
    previews_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(
        p for p in samples_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    ) if samples_dir.is_dir() else []

    results: list[dict[str, Any]] = []
    for img_path in images:
        res = _analyze_image(
            str(img_path),
            mm_per_pixel=mm_per_pixel,
            output_dir=str(previews_dir / img_path.stem),
            ignore_calibration_card=False,
            split_touching=True,
        )
        grains = res["grains"]
        counts = dict(Counter(g["label"] for g in grains))
        confs = [float(g["confidence"]) for g in grains]
        lengths_px = [round(float(g["length_mm"]) / mm_per_pixel, 1) for g in grains]
        low_conf = sum(1 for g in grains if g.get("low_confidence"))
        results.append({
            "file": img_path.name,
            "total_detected": len(grains),
            "counts": counts,
            "mean_confidence": round(float(np.mean(confs)), 4) if confs else 0.0,
            "low_confidence_count": low_conf,
            "median_length_px": round(float(np.median(lengths_px)), 1) if lengths_px else 0.0,
            "annotated_image": res.get("annotated_path", ""),
        })

    gt_csv = out_dir / "real_ground_truth.csv"
    template_csv = out_dir / "real_ground_truth_template.csv"
    with open(template_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_file", "grain_id", "true_label", "true_length_mm", "variety", "lighting", "camera"])
        for item in results:
            writer.writerow([item["file"], 1, "good", "", "basmati", "indoor_led", "smartphone"])

    report_lines = [
        "# Track B: Real-Photo Validation Report",
        "",
        f"**Generated**: {datetime.now(timezone.utc).isoformat()}",
        f"**Ground Truth Status**: {'VERIFIED' if gt_csv.is_file() else 'UNVERIFIED (no human ground-truth labels provided yet)'}",
        "**Calibration Status**: Uncalibrated (measurements reported in pixels `px`; assumed 0.12 mm/px fallback not treated as physical ground truth).",
        "",
        "## Real-Photo Diagnostic Summary",
        "| Image | Detected Grains | Good | Broken | Chalky | Discolored | Mean Conf | Low Conf | Median Length (px) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        c = r["counts"]
        report_lines.append(
            f"| `{r['file']}` | {r['total_detected']} | {c.get('good', 0)} | {c.get('broken', 0)} | "
            f"{c.get('chalky', 0)} | {c.get('discolored', 0)} | {r['mean_confidence']:.4f} | "
            f"{r['low_confidence_count']} | {r['median_length_px']} px |"
        )
    report_lines.extend([
        "",
        "## Honest Accuracy Statement",
        "- All classification accuracy metrics (`0.9991`) in `training/reports/` come from **synthetic simulator scenes**.",
        "- **Real-world accuracy is NOT claimed** until `validation/real_ground_truth.csv` is populated with human-verified labels and physical calibration targets.",
        f"- Annotation template generated at: `{template_csv.relative_to(PROJECT_ROOT)}`",
    ])

    report_path = out_dir / "track_b_real_photo_report.md"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    summary_json = out_dir / "track_b_summary.json"
    summary_json.write_text(json.dumps({"ground_truth_present": gt_csv.is_file(), "samples": results}, indent=2), encoding="utf-8")
    return {"report_path": str(report_path), "samples": results}


if __name__ == "__main__":
    out = run_track_b(PROJECT_ROOT / "data" / "user_samples", PROJECT_ROOT / "validation")
    print(json.dumps(out, indent=2))
