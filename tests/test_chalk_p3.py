"""P3 chalkiness regression tests.

Synthetic ground truth: cream grains must read ~0 chalk on dark AND
blue trays (the old blue rule read 1.00), known chalk areas must read
monotonically, and exposure/white-balance changes must not cliff the
reading to zero (the old dark rule did at x0.92 exposure).  The real
classifier model is never loaded; calibrated analysis tests monkeypatch
in a fake model.
"""
import json
import math

import cv2
import numpy as np
import pytest

import backend.grain_analysis as ga
from backend.grain_analysis import (
    _measure_batch_details,
    analyze_uploaded_image,
    compute_batch_summary,
    measure_grain,
    segment_grains,
    validate_expected_length_mm,
    validate_tray_mode,
)
from backend.simulator import make_scene

SS = 4
SCALE = 0.12
CREAM_RGB = (232, 226, 205)
CHALK_RGB = (255, 255, 252)


def _scene(n_cream=6, chalk_fracs=(0.0,), bg_rgb=(22, 22, 22),
           gain_rgb=(1.0, 1.0, 1.0), specular=False, short_chalky=False):
    specs = [(5.9, 0.0)] * n_cream + [(5.9, f) for f in chalk_fracs]
    if short_chalky:
        specs.append((3.2, 0.42))
    cols = 4
    rows = math.ceil(len(specs) / cols)
    width, height = cols * 220, rows * 180
    img = np.full((height * SS, width * SS, 3), bg_rgb[::-1], np.uint8)
    centers = []
    for i, (length_mm, frac) in enumerate(specs):
        cx, cy = (i % cols) * 220 + 110, (i // cols) * 180 + 90
        centers.append((cx, cy))
        length, wid = length_mm / SCALE, 1.9 / SCALE
        cv2.ellipse(img, (cx * SS, cy * SS),
                    (int(length / 2 * SS), int(wid / 2 * SS)), 15, 0, 360,
                    CREAM_RGB[::-1], -1)
        if frac > 0:
            cv2.ellipse(img, (cx * SS, cy * SS),
                        (int(length / 2 * math.sqrt(frac) * SS),
                         int(wid / 2 * math.sqrt(frac) * SS)), 15, 0, 360,
                        CHALK_RGB[::-1], -1)
        if specular and i == 0:
            cv2.ellipse(img, (cx * SS, cy * SS),
                        (int(length / 2 * math.sqrt(0.05) * SS),
                         int(wid / 2 * math.sqrt(0.05) * SS)), 15, 0, 360,
                        (255, 255, 255), -1)
    img = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
    if gain_rgb != (1.0, 1.0, 1.0):
        gains_bgr = np.array(gain_rgb[::-1], float)
        img = np.clip(img.astype(float) * gains_bgr, 0, 255).astype(np.uint8)
    return img, centers


def _chalk_by_center(img, centers, tray_mode="auto"):
    contours, diag = segment_grains(
        img, ignore_calibration_card=False, split_touching=True,
        mm_per_pixel=SCALE, return_diagnostics=True, tray_mode=tray_mode,
    )
    details, basis = _measure_batch_details(
        contours, img, SCALE, is_blue_tray=diag["is_blue_tray"]
    )
    values = []
    for cx, cy in centers:
        best = min(
            details,
            key=lambda d: (d[0]["center"][0] - cx) ** 2
            + (d[0]["center"][1] - cy) ** 2,
        )
        values.append(best[0]["chalk_fraction"])
    return values, basis, diag


@pytest.mark.parametrize("bg_rgb", [(22, 22, 22), (30, 80, 180)],
                         ids=["dark", "blue"])
def test_cream_zero_chalk_and_known_areas(bg_rgb):
    img, centers = _scene(chalk_fracs=(0.10, 0.20, 0.42), bg_rgb=bg_rgb)
    values, basis, _ = _chalk_by_center(img, centers)
    assert basis == "batch_relative"
    assert max(values[:6]) < 0.05            # cream 0% chalk
    assert values[6] < values[7] < values[8]  # monotonic 10/20/42%
    assert 0.28 <= values[8] <= 0.60


@pytest.mark.parametrize("gain", [0.85, 0.92, 1.0])
def test_exposure_no_cliff(gain):
    img, centers = _scene(chalk_fracs=(0.42,), gain_rgb=(gain, gain, gain))
    values, _, _ = _chalk_by_center(img, centers)
    assert max(values[:6]) < 0.10
    assert 0.25 <= values[6] <= 0.65


@pytest.mark.parametrize("gain_rgb", [(1.08, 1.0, 0.92), (0.92, 1.0, 1.08)],
                         ids=["warm", "cool"])
def test_white_balance(gain_rgb):
    img, centers = _scene(chalk_fracs=(0.42,), gain_rgb=gain_rgb)
    values, _, _ = _chalk_by_center(img, centers)
    assert max(values[:6]) < 0.10
    assert values[6] > 0.20


def test_small_specular_patch_not_chalky():
    img, centers = _scene(chalk_fracs=(), specular=True)
    values, _, _ = _chalk_by_center(img, centers)
    assert values[0] < 0.10


def test_explicit_tray_mode_and_validation():
    img, centers = _scene(chalk_fracs=(0.42,), bg_rgb=(30, 80, 180))
    values, _, diag = _chalk_by_center(img, centers, tray_mode="blue")
    assert diag["is_blue_tray"] is True
    assert diag["tray_mode_source"] == "explicit"
    assert values[6] > 0.28
    with pytest.raises(ValueError):
        validate_tray_mode("green")
    with pytest.raises(ValueError):
        segment_grains(img, tray_mode="green")
    assert validate_tray_mode(None) == "auto"
    assert validate_tray_mode(" BLUE ") == "blue"


def test_expected_length_validation():
    assert validate_expected_length_mm(None) is None
    assert validate_expected_length_mm(5.9) == 5.9
    for bad in (1.0, 20.0, float("nan")):
        with pytest.raises(ValueError):
            validate_expected_length_mm(bad)


class _FakeModel:
    classes_ = ["good", "broken", "chalky", "discolored"]

    def predict_proba(self, features):
        return np.tile([0.9, 0.04, 0.03, 0.03], (len(features), 1))


@pytest.fixture
def fake_model(monkeypatch):
    monkeypatch.setattr(
        ga, "_load_model",
        lambda: {"model": _FakeModel(),
                 "top_features": ["grain length", "chalk fraction"]},
    )


def _write(tmp_path, img, name="scene.png"):
    path = tmp_path / name
    cv2.imwrite(str(path), img)
    return str(path)


def test_multilabel_flags_and_summary(tmp_path, fake_model):
    img, _ = _scene(chalk_fracs=(0.42,), short_chalky=True)
    result = analyze_uploaded_image(
        _write(tmp_path, img), SCALE, str(tmp_path / "out")
    )
    grains = result["grains"]
    assert result["chalk_basis"] == "batch_relative"
    both = [g for g in grains if g["flags"]["chalky"] and g["flags"]["broken"]]
    assert both, "short chalky grain must carry both flags"
    assert all(set(g["flags"]) == {"chalky", "broken", "discolored"}
               for g in grains)
    summary = compute_batch_summary(grains)
    assert summary["flag_counts"]["chalky"] >= 2
    assert summary["flag_counts"]["broken"] >= 1
    # Primary counts still sum to the grain total.
    assert sum(summary["counts"].values()) == len(grains)


def test_expected_length_broken_threshold(tmp_path, fake_model):
    # All grains 5.9mm: with expected 9mm, threshold 6.75mm -> all broken
    # by flag; with expected 5.9mm, threshold 4.425mm -> none broken.
    img, _ = _scene(chalk_fracs=())
    path = _write(tmp_path, img)
    strict = analyze_uploaded_image(
        path, SCALE, str(tmp_path / "a"), expected_length_mm=9.0
    )
    assert all(g["flags"]["broken"] for g in strict["grains"])
    normal = analyze_uploaded_image(
        path, SCALE, str(tmp_path / "b"), expected_length_mm=5.9
    )
    assert not any(g["flags"]["broken"] for g in normal["grains"])


def test_uncalibrated_flags_and_no_model(tmp_path, monkeypatch):
    def _boom():
        raise AssertionError("model must not load when uncalibrated")

    monkeypatch.setattr(ga, "_load_model", _boom)
    img, _ = _scene(chalk_fracs=(0.42,), short_chalky=True)
    result = analyze_uploaded_image(
        _write(tmp_path, img), None, str(tmp_path / "out"),
        tray_mode="dark",
    )
    assert result["tray_mode_source"] == "explicit"
    for grain in result["grains"]:
        assert grain["measurement_basis"] == "estimated_uncalibrated"
        assert grain["length_px"] > 0
        assert set(grain["flags"]) == {"chalky", "broken", "discolored"}
    assert any(g["flags"]["chalky"] and g["flags"]["broken"]
               for g in result["grains"])


def test_single_grain_within_basis():
    img, centers = _scene(n_cream=0, chalk_fracs=(0.42,))
    contours = segment_grains(
        img, ignore_calibration_card=False, split_touching=True,
        mm_per_pixel=SCALE,
    )
    measurement = measure_grain(contours[0], img, SCALE)
    assert measurement["chalk_basis"] == "within_grain"
    assert measurement["chalk_fraction"] > 0.20


def test_simulator_chalk_by_true_label(tmp_path):
    all_rows = []
    for seed in (42, 43, 44):
        for lighting in ("ring_light", "daylight", "tube_light"):
            scene = make_scene(seed, 80, lighting, str(tmp_path / f"{seed}_{lighting}"))
            img = cv2.imread(scene["photo_path"])
            truth = json.loads(
                open(scene["ground_truth_path"]).read()
            )["grains"]
            contours, diag = segment_grains(
                img, ignore_calibration_card=True, split_touching=True,
                mm_per_pixel=0.12, return_diagnostics=True,
            )
            details, basis = _measure_batch_details(
                contours, img, 0.12, is_blue_tray=diag["is_blue_tray"]
            )
            assert basis == "batch_relative"
            rows = []
            for grain in truth:
                cx, cy = grain["center"]
                best = min(
                    details,
                    key=lambda d: (d[0]["center"][0] - cx) ** 2
                    + (d[0]["center"][1] - cy) ** 2,
                )
                rows.append((grain["label"], best[0]["chalk_fraction"]))
            good = [v for lab, v in rows if lab == "good"]
            chalky = [v for lab, v in rows if lab == "chalky"]
            # P4 simulator realism: chalky grains are cream-based with
            # a 12-60% chalk patch (previously whole-grain near-white,
            # reading 0.6-0.9), so separation is smaller and daylight
            # + vignette can confound a single scene (known P3 limit).
            # Require chalky > good per scene on average across the
            # pooled scenes below, few good grains crossing the flag.
            assert np.mean([v >= 0.20 for v in good]) < 0.15
            all_rows.extend(rows)
    tp = sum(1 for lab, v in all_rows if lab == "chalky" and v >= 0.20)
    fp = sum(1 for lab, v in all_rows if lab != "chalky" and v >= 0.20)
    fn = sum(1 for lab, v in all_rows if lab == "chalky" and v < 0.20)
    # Pooled over scenes chalky still separates from good; P/R are
    # lower than the old whole-white simulator because some chalky
    # grains now have <20% patch area by construction.
    good_all = [v for lab, v in all_rows if lab == "good"]
    chalky_all = [v for lab, v in all_rows if lab == "chalky"]
    assert np.mean(chalky_all) > 2.5 * max(np.mean(good_all), 0.01)
    assert tp / (tp + fp) > 0.50   # precision
    assert tp / (tp + fn) > 0.40   # recall
