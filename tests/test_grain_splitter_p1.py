"""P1 grain-splitter regression tests.

Synthetic ground truth: one waisted grain must count 1, touching pairs
must count 2, counts must not depend on crop/resolution, narrow grains
must not vanish, border partials must be tallied, and turning splitting
on must not shrink an isolated grain.
"""
import json
import math

import cv2
import numpy as np
import pytest

from backend.grain_analysis import _measure_grain_details, segment_grains
from backend.simulator import make_scene

CREAM_BGR = (205, 226, 232)
DARK_BG = (22, 22, 22)
BLUE_BG = (180, 80, 30)
SS = 4


def _canvas(w, h, bg):
    return np.full((h * SS, w * SS, 3), bg, np.uint8)


def _finish(img):
    h, w = img.shape[:2]
    return cv2.resize(img, (w // SS, h // SS), interpolation=cv2.INTER_AREA)


def _draw(img, cx, cy, length, width, angle=0, waist=0.0, color=CREAM_BGR):
    a, b = length / 2, width / 2
    xs = np.linspace(-a, a, 240)
    hw = b * np.sqrt(np.maximum(0, 1 - (xs / a) ** 2))
    if waist:
        hw = hw * (1 - waist * np.exp(-(xs / (0.20 * a)) ** 2))
    pts = np.vstack([np.column_stack([xs, -hw]),
                     np.column_stack([xs[::-1], hw[::-1]])])
    th = math.radians(angle)
    rot = np.array([[math.cos(th), -math.sin(th)],
                    [math.sin(th), math.cos(th)]])
    pts = ((pts @ rot.T + [cx, cy]) * SS).astype(np.int32)
    cv2.fillPoly(img, [pts], color, cv2.LINE_8)
    return img


def _segment(img, scale=0.12, split=True):
    return segment_grains(
        img, ignore_calibration_card=False, split_touching=split,
        mm_per_pixel=scale, return_diagnostics=True,
    )


def _lengths(img, contours, scale=0.12):
    return sorted(
        _measure_grain_details(c, img, scale)[0]["length_mm"] for c in contours
    )


@pytest.mark.parametrize("waist", [0.0, 0.10, 0.20, 0.35, 0.50])
@pytest.mark.parametrize("length,width", [(49, 16), (70, 15)])
def test_single_waisted_grain_counts_one_dark(length, width, waist):
    img = _finish(_draw(_canvas(400, 300, DARK_BG), 200, 150,
                        length, width, waist=waist))
    contours, diag = _segment(img)
    assert len(contours) == 1
    assert diag["contours_rejected"] == 0


@pytest.mark.parametrize("waist", [0.0, 0.10, 0.20, 0.35, 0.50])
@pytest.mark.parametrize("canvas", [(1000, 750), (2442, 1832), (500, 375)])
def test_single_waisted_grain_counts_one_blue(canvas, waist):
    w, h = canvas
    img = _finish(_draw(_canvas(w, h, BLUE_BG), w // 2, h // 2,
                        70, 22, waist=waist))
    contours, _ = _segment(img, scale=25.4 / 300)
    assert len(contours) == 1


def test_parallel_touching_pair_counts_two():
    img = _canvas(400, 300, DARK_BG)
    _draw(img, 200, 142, 49, 16)
    _draw(img, 200, 157, 49, 16)
    contours, _ = _segment(_finish(img))
    assert len(contours) == 2


def test_parallel_overlapping_pair_counts_two():
    img = _canvas(400, 300, DARK_BG)
    _draw(img, 200, 144, 49, 16)
    _draw(img, 200, 156, 49, 16)
    contours, _ = _segment(_finish(img))
    assert len(contours) == 2


def test_crossing_pair_counts_two():
    img = _canvas(400, 300, DARK_BG)
    _draw(img, 200, 150, 49, 16, angle=30)
    _draw(img, 200, 150, 49, 16, angle=-30)
    img = _finish(img)
    contours, _ = _segment(img)
    assert len(contours) == 2
    lengths = _lengths(img, contours)
    assert lengths[0] == pytest.approx(lengths[1], abs=0.3)


def test_end_to_end_pair_counts_two_symmetric():
    img = _canvas(500, 300, DARK_BG)
    _draw(img, 200, 150, 49, 16)
    _draw(img, 248, 150, 49, 16)
    img = _finish(img)
    contours, _ = _segment(img)
    assert len(contours) == 2
    lengths = _lengths(img, contours)
    # Was 4.80 + 6.24 mm before the fix for two identical grains.
    assert lengths[1] - lengths[0] < 0.4
    assert all(5.2 < length < 6.2 for length in lengths)


def test_crop_invariance():
    base = _finish(_draw(_canvas(1200, 900, DARK_BG), 600, 450,
                         70, 15, waist=0.20))
    counts = [
        len(_segment(base)[0]),
        len(_segment(base[300:600, 400:800].copy())[0]),
        len(_segment(base[360:540, 480:720].copy())[0]),
    ]
    assert counts == [1, 1, 1]


@pytest.mark.parametrize(
    "scale,length,width,canvas",
    [(0.12, 49, 16, (400, 300)), (0.06, 98, 32, (800, 600)),
     (0.03, 197, 63, (1200, 900)), (0.24, 25, 8, (300, 220))],
)
def test_resolution_invariance(scale, length, width, canvas):
    w, h = canvas
    img = _finish(_draw(_canvas(w, h, DARK_BG), w // 2, h // 2,
                        length, width, waist=0.20))
    contours, _ = _segment(img, scale=scale)
    assert len(contours) == 1


@pytest.mark.parametrize("canvas", [(2442, 1832), (1000, 750)])
@pytest.mark.parametrize("width", [8, 10, 12])
def test_narrow_blue_grain_does_not_vanish(canvas, width):
    w, h = canvas
    img = _finish(_draw(_canvas(w, h, BLUE_BG), w // 2, h // 2, 40, width))
    contours, diag = _segment(img, scale=25.4 / 300)
    assert len(contours) == 1
    assert diag["contours_rejected"] == 0


@pytest.mark.parametrize("cx", [10, 395])
def test_border_partial_tallied_not_counted(cx):
    img = _finish(_draw(_canvas(400, 300, DARK_BG), cx, 150, 49, 16))
    contours, diag = _segment(img)
    assert len(contours) == 0
    assert diag["rejection_breakdown"].get("border_partial") == 1
    assert diag["border_partial_count"] == 1


def test_hole_and_shadow_band_do_not_split_grain():
    img = _draw(_canvas(400, 300, DARK_BG), 200, 150, 70, 15)
    cv2.circle(img, (200 * SS, 150 * SS), 5 * SS, DARK_BG, -1)
    assert len(_segment(_finish(img))[0]) == 1

    img = _draw(_canvas(400, 300, DARK_BG), 200, 150, 70, 15)
    img[:, 196 * SS:204 * SS] = (150, 120, 90)  # bluish band, B-R = 60
    img[:138 * SS, 196 * SS:204 * SS] = DARK_BG
    img[162 * SS:, 196 * SS:204 * SS] = DARK_BG
    assert len(_segment(_finish(img))[0]) == 1


@pytest.mark.parametrize("angle", [0, 30, 45])
def test_split_measurement_matches_nosplit(angle):
    img = _finish(_draw(_canvas(500, 400, DARK_BG), 250, 200,
                        5.9 / 0.12, 1.9 / 0.12, angle=angle))
    measured = {}
    for split in (False, True):
        contours, _ = _segment(img, split=split)
        assert len(contours) == 1
        measured[split] = _measure_grain_details(contours[0], img, 0.12)[0]
    for key in ("length_mm", "width_mm"):
        assert measured[True][key] == pytest.approx(
            measured[False][key], rel=0.01
        )


@pytest.mark.parametrize("seed", [42, 43, 44])
@pytest.mark.parametrize("lighting", ["ring_light", "daylight", "tube_light"])
def test_simulator_scene_count_split(tmp_path, seed, lighting):
    scene = make_scene(seed, 80, lighting, str(tmp_path / f"s{seed}_{lighting}"))
    image = cv2.imread(scene["photo_path"])
    truth = json.loads(
        (tmp_path / f"s{seed}_{lighting}" / "ground_truth.json").read_text()
    )["grains"]
    contours, diag = segment_grains(
        image, ignore_calibration_card=True, split_touching=True,
        mm_per_pixel=scene["mm_per_pixel"], return_diagnostics=True,
    )
    assert len(truth) == 80
    assert len(contours) >= 78
    assert diag["assigned_pixels"] > 0


def test_three_parallel_grains_count_three():
    img = _canvas(500, 400, DARK_BG)
    for cy in (170, 185, 200):
        _draw(img, 250, cy, 49, 16)
    contours, _ = _segment(_finish(img))
    assert len(contours) == 3


def test_dense_167_grain_sample_counts():
    image = np.full((720, 1200, 3), 24, dtype=np.uint8)
    rng = np.random.default_rng(73)
    for index in range(167):
        row, column = divmod(index, 21)
        center = (30 + column * 45 + (row % 2) * 22, 20 + row * 24)
        angle = int(rng.integers(0, 180))
        cv2.ellipse(image, center, (24, 7), angle, 0, 360, (228, 222, 200), -1)
    contours, diag = segment_grains(
        image, ignore_calibration_card=False, split_touching=True,
        mm_per_pixel=0.12, return_diagnostics=True,
    )
    # Border partials are excluded and tallied, not counted as whole.
    assert 155 <= len(contours) <= 175
    assert diag["border_partial_count"] >= 1
