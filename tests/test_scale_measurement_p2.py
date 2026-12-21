"""P2 scale + length-measurement regression tests.

Known-size synthetic grains must measure close to truth after the
pixel-footprint correction; implausible scales/references must be
rejected; uncalibrated analysis must report count + pixels only (no mm,
no classifier model); editor-default DPI metadata must not calibrate.
"""
import io
import math
import re
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

import backend.grain_analysis as ga
from backend.grain_analysis import (
    _measure_grain_details,
    analyze_image,
    analyze_uploaded_image,
    compute_batch_summary,
    reference_scale,
    segment_grains,
    validate_grain_contour,
    validate_scale,
)
from backend.hardware_scanner import (
    calculate_scanner_scale,
    extract_dpi_from_image,
    resolve_scanner_calibration,
)

CREAM_BGR = (205, 226, 232)
DARK_BG = (22, 22, 22)
BLUE_BG = (180, 80, 30)
SS = 8


def _grain_image(length_mm, width_mm, scale, angle=0, bg=DARK_BG,
                 canvas=(900, 700), centers=None):
    """Supersampled ellipse grain(s) of known mm size at a known scale."""
    w, h = canvas
    img = np.full((h * SS, w * SS, 3), bg, np.uint8)
    for cx, cy, grain_length in centers or [(w // 2, h // 2, length_mm)]:
        a, b = (grain_length / scale) / 2 * SS, (width_mm / scale) / 2 * SS
        xs = np.linspace(-a, a, 400)
        hw = b * np.sqrt(np.maximum(0, 1 - (xs / a) ** 2))
        pts = np.vstack([np.column_stack([xs, -hw]),
                         np.column_stack([xs[::-1], hw[::-1]])])
        th = math.radians(angle)
        rot = np.array([[math.cos(th), -math.sin(th)],
                        [math.sin(th), math.cos(th)]])
        pts = pts @ rot.T + np.array([cx * SS, cy * SS])
        cv2.fillPoly(img, [pts.astype(np.int32)], CREAM_BGR)
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


def _measure_one(img, scale, is_blue=False):
    contours = segment_grains(
        img, ignore_calibration_card=False, split_touching=True,
        mm_per_pixel=scale,
    )
    assert len(contours) == 1
    measurement, _ = _measure_grain_details(
        contours[0], img, scale, is_blue_tray=is_blue
    )
    return contours[0], measurement


@pytest.mark.parametrize("scale", [0.12, 0.0847])
@pytest.mark.parametrize("angle", [0, 30, 45])
def test_known_size_dark_grain_measures_close_to_truth(scale, angle):
    img = _grain_image(5.9, 1.9, scale, angle=angle)
    contour, m = _measure_one(img, scale)
    assert m["length_mm"] == pytest.approx(5.9, abs=0.12)
    assert m["width_mm"] == pytest.approx(1.9, abs=0.10)
    assert m["length_px"] == pytest.approx(5.9 / scale, rel=0.03)
    assert m["width_px"] == pytest.approx(1.9 / scale, rel=0.06)
    assert m["measurement_basis"] == "calibrated"
    assert m["measurement_uncertainty_mm"] == pytest.approx(0.5 * scale, abs=0.01)
    # Validation metrics use the same correction as measurement.
    valid, _, metrics = validate_grain_contour(contour, mm_per_pixel=scale)
    assert valid
    assert metrics["length_mm"] == pytest.approx(m["length_mm"], abs=0.01)
    assert metrics["width_mm"] == pytest.approx(m["width_mm"], abs=0.01)
    assert metrics["effective_width_mm"] > metrics["width_mm"]


@pytest.mark.parametrize("angle", [0, 30, 45])
def test_blue_tray_width_not_overcorrected(angle):
    scale = 25.4 / 300
    img = _grain_image(5.9, 1.9, scale, angle=angle, bg=BLUE_BG,
                       canvas=(1200, 900))
    _, m = _measure_one(img, scale, is_blue=True)
    assert m["length_mm"] == pytest.approx(5.9, abs=0.12)
    # Blue mask already reads slightly wide; width correction is 0 there.
    assert m["width_mm"] == pytest.approx(1.9, abs=0.10)


def test_anisotropic_scale_measurement():
    # Grain drawn 49x16 px; scale_x=0.12, scale_y=0.06 -> 5.88 x 0.96 mm
    # before correction, at angle 0 (length along x, width along y).
    img = _grain_image(5.88, 1.92, 0.12, angle=0)
    contours = segment_grains(
        img, ignore_calibration_card=False, split_touching=True,
        mm_per_pixel=(0.12, 0.12),
    )
    assert len(contours) == 1
    m, _ = _measure_grain_details(contours[0], img, (0.12, 0.06))
    assert m["length_mm"] == pytest.approx(5.88, abs=0.15)
    assert m["width_mm"] == pytest.approx(0.96, abs=0.08)
    assert m["length_px"] == pytest.approx(49, abs=2)


@pytest.mark.parametrize("bad", [12, 0, -0.1, 300, 0.001, 2.5,
                                 float("nan"), float("inf"), "0.12x", True])
def test_validate_scale_rejects_implausible(bad):
    with pytest.raises(ValueError):
        validate_scale(bad)


def test_validate_scale_rejects_anisotropy():
    with pytest.raises(ValueError, match="anisotropy"):
        validate_scale((0.12, 2.0))
    with pytest.raises(ValueError):
        validate_scale((0.12,))
    assert validate_scale(0.12) == (0.12, 0.12)
    assert validate_scale((0.12, 0.06)) == (0.12, 0.06)


def test_reference_scale_rules():
    scale, warnings = reference_scale(25.0, 250)
    assert scale == pytest.approx(0.1)
    assert warnings == []
    scale, warnings = reference_scale(10.0, 50)
    assert scale == pytest.approx(0.2)
    assert len(warnings) == 1 and "100" in warnings[0]
    with pytest.raises(ValueError, match="at least 20"):
        reference_scale(10.0, 10)
    with pytest.raises(ValueError):
        reference_scale(0.1, 100)      # reference too small / unit mistake
    with pytest.raises(ValueError):
        reference_scale(10000.0, 100)  # reference too large / unit mistake
    with pytest.raises(ValueError):
        reference_scale(100.0, 25)     # resulting scale 4 mm/px implausible


def test_uncalibrated_upload_is_pixels_only_and_never_loads_model(
    tmp_path, monkeypatch
):
    def _boom():
        raise AssertionError("classifier model must not load uncalibrated")

    monkeypatch.setattr(ga, "_load_model", _boom)
    # Five whole grains + one clearly broken (half-length) grain.
    centers = [(150, 150, 5.9), (350, 150, 5.9), (550, 150, 5.9),
               (150, 350, 5.9), (350, 350, 5.9), (550, 350, 2.6)]
    img = _grain_image(5.9, 1.9, 0.12, canvas=(700, 500), centers=centers)
    path = tmp_path / "uncalibrated.png"
    assert cv2.imwrite(str(path), img)

    result = analyze_uploaded_image(str(path), None, str(tmp_path / "out"))
    grains = result["grains"]
    assert len(grains) >= 5
    for grain in grains:
        assert grain["length_mm"] is None
        assert grain["width_mm"] is None
        assert grain["length_px"] > 0
        assert grain["width_px"] > 0
        assert grain["lb_ratio"] > 0
        assert grain["measurement_basis"] == "uncalibrated_pixels"
        assert grain["measurement_uncertainty_mm"] is None
        assert grain["confidence"] <= 0.80
        assert "pixels only" in grain["reason"]
    assert any(g["label"] == "broken" for g in grains)

    summary = compute_batch_summary(grains)
    assert summary["mean_length_mm"] is None
    assert summary["std_length_mm"] is None
    assert summary["mean_width_mm"] is None
    assert summary["mean_length_px"] > 0
    assert summary["mean_width_px"] > 0
    assert summary["mean_lb_ratio"] > 0
    assert Path(result["annotated_image_path"]).is_file()


def test_analyze_image_requires_scale(tmp_path):
    img = _grain_image(5.9, 1.9, 0.12)
    path = tmp_path / "scene.png"
    assert cv2.imwrite(str(path), img)
    with pytest.raises(ValueError, match="requires a calibrated"):
        analyze_image(str(path), None, str(tmp_path / "out"))
    with pytest.raises(ValueError):
        analyze_uploaded_image(str(path), 12, str(tmp_path / "out2"))


def test_summary_calibrated_and_empty():
    grains = [
        {"length_mm": 6.0, "width_mm": 2.0, "length_px": 50.0,
         "width_px": 16.7, "lb_ratio": 3.0, "label": "good",
         "confidence": 0.9},
        {"length_mm": 5.0, "width_mm": 1.8, "length_px": 41.7,
         "width_px": 15.0, "lb_ratio": 2.78, "label": "good",
         "confidence": 0.9},
    ]
    summary = compute_batch_summary(grains)
    assert summary["mean_length_mm"] == pytest.approx(5.5)
    assert summary["mean_length_px"] == pytest.approx(45.85, abs=0.1)
    empty = compute_batch_summary([])
    assert empty["mean_length_mm"] is None
    assert empty["mean_length_px"] is None
    assert empty["total_grains"] == 0


def _jpeg_bytes(dpi):
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (200, 200, 200)).save(
        buf, format="JPEG", dpi=dpi
    )
    return buf.getvalue()


@pytest.mark.parametrize("dpi", [(72, 72), (96, 96)])
def test_editor_default_dpi_metadata_rejected(dpi):
    assert extract_dpi_from_image(raw_bytes=_jpeg_bytes(dpi)) is None
    calib = resolve_scanner_calibration(raw_bytes=_jpeg_bytes(dpi))
    assert calib["calibration_status"] == "UNCALIBRATED"
    assert calib["mm_per_pixel"] is None


def test_scanner_dpi_metadata_accepted():
    assert extract_dpi_from_image(raw_bytes=_jpeg_bytes((300, 300))) == (
        300.0, 300.0,
    )
    calib = resolve_scanner_calibration(raw_bytes=_jpeg_bytes((300, 300)))
    assert calib["calibration_status"] == "CALIBRATED"
    assert calib["mm_per_pixel"] == pytest.approx(25.4 / 300, abs=1e-4)


def test_scanner_dpi_plausibility():
    with pytest.raises(ValueError):
        calculate_scanner_scale(5)
    with pytest.raises(ValueError):
        calculate_scanner_scale(50000)
    # Implausible explicit DPI/scale never produces a fake calibration.
    calib = resolve_scanner_calibration(explicit_dpi=50000)
    assert calib["calibration_status"] == "UNCALIBRATED"
    assert calib["mm_per_pixel"] is None
    calib = resolve_scanner_calibration(explicit_scale=12)
    assert calib["calibration_status"] == "UNCALIBRATED"
    assert calib["mm_per_pixel"] is None
    calib = resolve_scanner_calibration()
    assert calib["calibration_status"] == "UNCALIBRATED"
    assert calib["mm_per_pixel"] is None
    assert calib["scale_x"] is None


def test_wia_readback_has_no_default_300():
    source = (
        Path(__file__).parent.parent / "backend" / "hardware_scanner.py"
    ).read_text(encoding="utf-8")
    assert "$actualXRes = $null" in source
    assert "$actualYRes = $null" in source
    assert not re.search(r"\$actual[XY]Res\s*=\s*300", source)
