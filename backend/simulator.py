"""Generate simulated rice-grain photos and ground truth."""

import json
from pathlib import Path

import cv2
import numpy as np


W, H = 1280, 960
MM_PER_PIXEL = 0.12

CARD_COLORS = [
    (255, 255, 255),
    (200, 200, 200),
    (128, 128, 128),
    (30, 30, 30),
    (200, 30, 30),
    (30, 160, 50),
    (30, 60, 200),
    (230, 210, 40),
    (40, 190, 200),
    (190, 50, 160),
    (230, 120, 30),
    (110, 70, 40),
]

LIGHTING = {
    "ring_light": {"gain": (1.00, 1.00, 1.00), "gamma": 1.00, "bright": 0, "noise": 3},
    "daylight": {"gain": (0.92, 1.00, 1.12), "gamma": 1.10, "bright": -10, "noise": 4},
    "tube_light": {"gain": (0.85, 1.05, 0.90), "gamma": 0.90, "bright": 10, "noise": 5},
}

BASE_COLOR = {
    "good": (232, 226, 205),
    "broken": (228, 222, 200),
    # Chalky grains have a normal cream base; the chalk is the opaque
    # white patch drawn on top (area varies per grain, see _draw_grain).
    # Previously the whole grain was near-white, which inflated
    # chalk_fraction to 0.6-0.9 regardless of patch area.
    "chalky": (230, 224, 202),
    "discolored": (205, 170, 105),
}

# Per-grain colour jitter (sd per channel, RGB) and scene-level cream
# tint range: real batches vary by variety/session, not one fixed RGB.
COLOR_JITTER_SD = {"good": 4.0, "broken": 4.0, "chalky": 4.0, "discolored": 12.0}
BLUE_TRAY_RGB = (30, 80, 180)
DARK_TRAY_RGB = (22, 22, 22)


_yy, _xx = np.mgrid[0:H, 0:W]
_VIGNETTE = (
    1.0 - 0.25 * (((_xx - W / 2) / (W / 2)) ** 2 + ((_yy - H / 2) / (H / 2)) ** 2)
)[..., None].astype(np.float32)


def _draw_grain(img, cx, cy, length, width, angle, label, rng, scene_tint=None):
    """Draw one grain; return drawn chalk area fraction (0 if not chalky)."""
    color = np.array(BASE_COLOR[label], dtype=np.float32)
    if scene_tint is not None and label != "discolored":
        color = color + np.asarray(scene_tint, dtype=np.float32)
    # Correlated brightness jitter + smaller per-channel hue jitter:
    # independent large hue noise would make some cream grains
    # indistinguishable from chalk, which is not variety variation.
    color += rng.normal(0, 6.0) + rng.normal(0, COLOR_JITTER_SD[label], 3)
    color = np.clip(color, 60, 252)
    pad = int(np.ceil(max(length, width) / 2 + max(width / 4, 1) * 3 + 2))
    x0 = max(0, int(cx) - pad)
    x1 = min(W, int(cx) + pad + 1)
    y0 = max(0, int(cy) - pad)
    y1 = min(H, int(cy) + pad + 1)

    sub_w = x1 - x0
    sub_h = y1 - y0
    local_cx = int(cx) - x0
    local_cy = int(cy) - y0

    mask = np.zeros((sub_h, sub_w), np.uint8)
    cv2.ellipse(
        mask,
        (local_cx, local_cy),
        (int(length / 2), int(width / 2)),
        angle,
        0,
        360,
        255,
        -1,
    )
    dist = cv2.GaussianBlur(mask, (0, 0), max(width / 4, 1)).astype(np.float32) / 255
    shade = 0.80 + 0.25 * dist
    layer = np.empty((sub_h, sub_w, 3), np.float32)
    for channel in range(3):
        layer[..., channel] = color[channel] * shade
    chalk_fraction = 0.0
    if label == "chalky":
        # Patch area 12-60% of grain area, centre- or end-offset, dull
        # to bright neutral white. Axes scale with sqrt(area fraction).
        chalk_fraction = float(rng.uniform(0.12, 0.60))
        axis_scale = float(np.sqrt(chalk_fraction))
        offset_frac = float(rng.choice([0.0, 0.0, 0.22, -0.22, 0.32, -0.32]))
        theta = np.deg2rad(angle)
        patch_cx = int(round(local_cx + np.cos(theta) * offset_frac * length))
        patch_cy = int(round(local_cy + np.sin(theta) * offset_frac * length))
        brightness = float(rng.uniform(245, 255))
        chalk_color = tuple(
            float(np.clip(brightness + rng.normal(0, 2.5), 225, 255))
            for _ in range(3)
        )
        patch_mask = np.zeros((sub_h, sub_w), np.uint8)
        cv2.ellipse(
            patch_mask,
            (patch_cx, patch_cy),
            (max(2, int(length / 2 * axis_scale)),
             max(1, int(width / 2 * axis_scale))),
            angle,
            0,
            360,
            255,
            -1,
        )
        patch_hit = (patch_mask > 0) & (mask > 0)
        for channel in range(3):
            channel_layer = layer[..., channel]
            # Opaque chalk shades less than translucent cream.
            patch_shade = 0.96 + 0.07 * dist
            channel_layer[patch_hit] = (
                chalk_color[channel] * patch_shade[patch_hit]
            )
        grain_px = int(np.count_nonzero(mask))
        chalk_fraction = (
            float(np.count_nonzero(patch_hit)) / grain_px if grain_px else 0.0
        )
    hit = mask > 0
    img_sub = img[y0:y1, x0:x1]
    img_sub[hit] = layer[hit]
    return chalk_fraction


def _build_scene(n_grains, rng, tray="dark", include_card=True,
                 allow_touching=False):
    bg = BLUE_TRAY_RGB if tray == "blue" else DARK_TRAY_RGB
    img = np.empty((H, W, 3), np.float32)
    img[..., 0], img[..., 1], img[..., 2] = bg
    # Scene-level cream tint (variety/session variation).
    scene_tint = rng.normal(0, 5, 3) + np.array(
        [rng.uniform(-4, 4), rng.uniform(-3, 3), rng.uniform(-8, 8)]
    )
    grains = []
    placed = []
    classes = ["good"] * 70 + ["broken"] * 12 + ["chalky"] * 10 + ["discolored"] * 8
    tries = 0

    while len(grains) < n_grains and tries < n_grains * 200:
        tries += 1
        label = classes[rng.integers(len(classes))]
        length_mm = rng.normal(5.9, 0.35)
        width_mm = rng.normal(1.9, 0.12)
        if label == "broken":
            length_mm *= rng.uniform(0.30, 0.70)
        length = length_mm / MM_PER_PIXEL
        width = width_mm / MM_PER_PIXEL
        cx = rng.uniform(70, W - 340 if include_card else W - 70)
        cy = rng.uniform(50, H - 50)
        angle = rng.uniform(0, 180)
        radius = length / 2 + 6
        # Occasional touching/overlapping placement (training only;
        # default off so count regression scenes stay isolated).
        placement_radius = radius
        if allow_touching and rng.random() < 0.30:
            placement_radius = radius * float(rng.uniform(0.68, 0.88))
        if any(
            (cx - px) ** 2 + (cy - py) ** 2
            < (placement_radius + other_radius) ** 2
            for px, py, other_radius in placed
        ):
            continue
        placed.append((cx, cy, placement_radius))
        chalk_fraction = _draw_grain(
            img, cx, cy, length, width, angle, label, rng,
            scene_tint=scene_tint,
        )
        grains.append(
            {
                "id": len(grains) + 1,
                "label": label,
                "true_length_mm": round(float(length_mm), 2),
                "true_width_mm": round(float(width_mm), 2),
                "center": [round(float(cx), 1), round(float(cy), 1)],
                "chalk_area_fraction": round(float(chalk_fraction), 3),
            }
        )
    return img, grains


def _draw_card(img):
    patches = []
    x0, y0, size, gap = W - 310, 80, 90, 8
    for index, color in enumerate(CARD_COLORS):
        row, column = divmod(index, 3)
        x = x0 + column * (size + gap)
        y = y0 + row * (size + gap)
        img[y : y + size, x : x + size] = color
        patches.append([x, y, size])
    return patches


def _apply_lighting(ideal, params, rng, vignette=True):
    img = ideal / 255.0
    img = img * np.array(params["gain"], np.float32)[None, None, :]
    gamma = params["gamma"]
    if gamma != 1.0:
        img = np.clip(img, 0, 1) ** gamma
    else:
        img = np.clip(img, 0, 1)
    if vignette:
        img = img * _VIGNETTE
    img = img * 255 + (params["bright"] + rng.normal(0, params["noise"], img.shape))
    return np.clip(img, 0, 255).astype(np.uint8)


def make_scene(seed: int, n_grains: int, lighting: str, out_dir: str,
               tray: str = "dark", include_card: bool | None = None,
               allow_touching: bool = False,
               lighting_jitter: bool = False) -> dict:
    """Save one simulated scene and return its image and ground-truth metadata.

    Defaults preserve the historical dark-tray + colour-card scene.
    ``tray="blue"`` renders a blue scanner tray (no card unless
    ``include_card=True``). ``allow_touching`` and ``lighting_jitter``
    are training-realism options, off by default so regression scenes
    (seeds 42-44 counts/chalk separation) stay comparable.
    """
    if lighting not in LIGHTING:
        raise ValueError(f"lighting must be one of: {', '.join(LIGHTING)}")
    if tray not in ("dark", "blue"):
        raise ValueError("tray must be 'dark' or 'blue'")
    if n_grains < 0:
        raise ValueError("n_grains must be non-negative")
    if include_card is None:
        include_card = tray == "dark"

    output_dir = Path(out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    ideal, grains = _build_scene(
        n_grains, rng, tray=tray, include_card=include_card,
        allow_touching=allow_touching,
    )
    card_patches = _draw_card(ideal) if include_card else []
    params = dict(LIGHTING[lighting])
    if lighting_jitter:
        jitter_rng = np.random.default_rng(seed + 101)
        exposure = float(jitter_rng.uniform(0.88, 1.08))
        params["gain"] = tuple(
            float(g * exposure * jitter_rng.uniform(0.92, 1.08))
            for g in params["gain"]
        )
        params["gamma"] = float(params["gamma"] + jitter_rng.uniform(-0.08, 0.08))
        params["bright"] = float(params["bright"] + jitter_rng.uniform(-12, 12))
    # Flatbed blue tray has no camera vignette; applying it turned the
    # blue background into false foreground at the corners.
    photo = _apply_lighting(
        ideal, params, np.random.default_rng(seed + 7),
        vignette=(tray == "dark"),
    )

    photo_path = output_dir / "photo.jpg"
    if not cv2.imwrite(str(photo_path), cv2.cvtColor(photo, cv2.COLOR_RGB2BGR)):
        raise OSError(f"Could not write simulated photo to {photo_path}")
    ground_truth_path = output_dir / "ground_truth.json"
    ground_truth_path.write_text(
        json.dumps({"grains": grains}, indent=2),
        encoding="utf-8",
    )
    return {
        "photo_path": str(photo_path),
        "ground_truth_path": str(ground_truth_path),
        "mm_per_pixel": MM_PER_PIXEL,
        "card_patches": card_patches,
        "card_true_rgb": [list(color) for color in CARD_COLORS],
        "tray": tray,
        "lighting": lighting,
    }