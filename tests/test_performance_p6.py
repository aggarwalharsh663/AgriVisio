"""Performance regression: dense scene must segment in bounded time.

Generous bound (CI machines vary; ~0.4 s locally after P7).  The
pre-P6 code took ~90 s on a dense real photo; P7 took that photo
from ~18 s to ~5 s (bbox-cropped recursion, gated two-line search).
"""
import time

import cv2
import numpy as np

from backend.grain_analysis import segment_grains


def test_dense_scene_runtime_bound():
    image = np.full((720, 1200, 3), 24, dtype=np.uint8)
    rng = np.random.default_rng(73)
    for index in range(167):
        row, column = divmod(index, 21)
        center = (30 + column * 45 + (row % 2) * 22, 20 + row * 24)
        angle = int(rng.integers(0, 180))
        cv2.ellipse(image, center, (24, 7), angle, 0, 360, (228, 222, 200), -1)
    start = time.time()
    contours, diag = segment_grains(
        image, ignore_calibration_card=False, split_touching=True,
        mm_per_pixel=0.12, return_diagnostics=True,
    )
    elapsed = time.time() - start
    assert 140 <= len(contours) <= 190
    assert elapsed < 5.0, f"dense segmentation took {elapsed:.1f}s"
    assert "cluster_seed_spacing_mm" in diag
