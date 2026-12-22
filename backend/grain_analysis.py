"""Basic grain segmentation and measurements for simulated rice images."""

import hashlib
import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
import scipy.ndimage

LOGGER = logging.getLogger("agrivisio.grain_analysis")

MODEL_PATH = Path(__file__).with_name("model.joblib")
MANIFEST_PATH = Path(__file__).with_name("model_manifest.json")


class ModelIntegrityError(RuntimeError):
    """Raised when the classifier model artifact fails integrity or provenance verification."""
    pass


def verify_model_integrity(model_path: Path = MODEL_PATH, manifest_path: Path = MANIFEST_PATH) -> dict:
    """Verify SHA-256 integrity and provenance of the model artifact before loading."""
    if not model_path.is_file():
        raise ModelIntegrityError(f"Classifier model file not found at {model_path}.")
    if not manifest_path.is_file():
        raise ModelIntegrityError(f"Model manifest not found at {manifest_path}.")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ModelIntegrityError(f"Could not parse model manifest: {exc}")

    expected_sha256 = manifest.get("sha256")
    if not expected_sha256:
        raise ModelIntegrityError("Model manifest does not specify expected 'sha256' checksum.")

    hasher = hashlib.sha256()
    with open(model_path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    actual_sha256 = hasher.hexdigest().lower()

    if actual_sha256 != expected_sha256.lower():
        raise ModelIntegrityError(
            f"Security Error: Classifier model integrity verification failed! "
            f"Expected SHA-256: {expected_sha256}, Actual: {actual_sha256}. "
            "Artifact may be modified, substituted, or corrupted."
        )
    return manifest


CARD_IGNORE_X = 970
BLUR_KERNEL_SIZE = (5, 5)
OPENING_KERNEL_SIZE = (3, 3)

# Physical minimum grain area threshold in square millimeters (Step 2)
# 1.0 mm² corresponds to small broken rice fragments (~1.3mm x ~1.0mm)
# Dust specks (<0.3 mm²) and paper fibers (<0.2 mm²) are safely rejected.
MIN_GRAIN_AREA_MM2: float = 1.0
# Internal morphology-only scale for uncalibrated images. It must never be
# reported as a measurement scale: uncalibrated results are pixels-only.
DEFAULT_FALLBACK_SCALE: float = 0.12
MIN_GRAIN_AREA: int = 80  # Backward-compatible nominal threshold (at 0.12 mm/pixel, ~1.15 mm²)

# P2 scale plausibility bounds (mm/pixel). 0.002 ~= 12700 DPI, 2.0 is far
# coarser than any grain photo; values outside almost always mean a unit
# mistake (e.g. entering 12, 300 DPI, or cm/pixel instead of mm/pixel).
MIN_PLAUSIBLE_SCALE_MM_PER_PIXEL: float = 0.002
MAX_PLAUSIBLE_SCALE_MM_PER_PIXEL: float = 2.0
MAX_SCALE_ANISOTROPY_RATIO: float = 4.0

# P2 pixel-footprint correction, from synthetic known-size probes
# (bias_probe.py): minAreaRect over pixel-centre contours plus the
# threshold edge reads dark-tray grains ~0.8 px short in length and
# ~0.35 px short in width; the blue-tray colour-difference mask expands
# slightly, so it needs a smaller length correction and none for width.
DARK_LENGTH_CORRECTION_PX: float = 0.8
DARK_WIDTH_CORRECTION_PX: float = 0.35
BLUE_LENGTH_CORRECTION_PX: float = 0.2
BLUE_WIDTH_CORRECTION_PX: float = 0.0


def validate_scale(
    mm_per_pixel: float | tuple[float, float] | list[float],
) -> tuple[float, float]:
    """Validate a calibration scale and return ``(scale_x, scale_y)``.

    Each component must be finite and within
    [MIN_PLAUSIBLE_SCALE_MM_PER_PIXEL, MAX_PLAUSIBLE_SCALE_MM_PER_PIXEL]
    mm/pixel, with an anisotropy ratio of at most
    MAX_SCALE_ANISOTROPY_RATIO. Raises ValueError otherwise.
    """
    if isinstance(mm_per_pixel, bool):
        raise ValueError("mm_per_pixel must be a number, not a boolean.")
    if isinstance(mm_per_pixel, (tuple, list)):
        if len(mm_per_pixel) != 2:
            raise ValueError(
                "mm_per_pixel tuple must have exactly 2 elements (scale_x, scale_y)."
            )
        raw = list(mm_per_pixel)
    else:
        raw = [mm_per_pixel, mm_per_pixel]
    scales: list[float] = []
    for value in raw:
        if isinstance(value, bool):
            raise ValueError("mm_per_pixel components must be numbers, not booleans.")
        try:
            scale = float(value)
        except (TypeError, ValueError):
            raise ValueError(
                f"mm_per_pixel must be a number in mm/pixel, got {value!r}."
            ) from None
        if not np.isfinite(scale) or not (
            MIN_PLAUSIBLE_SCALE_MM_PER_PIXEL
            <= scale
            <= MAX_PLAUSIBLE_SCALE_MM_PER_PIXEL
        ):
            raise ValueError(
                f"mm_per_pixel={scale:g} is outside the plausible range "
                f"{MIN_PLAUSIBLE_SCALE_MM_PER_PIXEL:g}.."
                f"{MAX_PLAUSIBLE_SCALE_MM_PER_PIXEL:g} mm/pixel. Check for a "
                "unit mistake (e.g. DPI, cm/pixel, or pixels/mm entered "
                "instead of mm/pixel)."
            )
        scales.append(scale)
    ratio = max(scales) / min(scales)
    if ratio > MAX_SCALE_ANISOTROPY_RATIO:
        raise ValueError(
            f"mm_per_pixel anisotropy ratio {ratio:.2f} exceeds "
            f"{MAX_SCALE_ANISOTROPY_RATIO:g}; horizontal and vertical scales "
            f"{scales[0]:g} and {scales[1]:g} mm/pixel cannot both be right. "
            "Check for a unit mistake."
        )
    return scales[0], scales[1]


def reference_scale(
    reference_length_mm: float, reference_pixels: float
) -> tuple[float, list[str]]:
    """Scale (mm/pixel) from a physical reference, with quality warnings.

    The reference must span at least 20 px; below 100 px a +/-1 px
    reading error alone shifts every measurement by more than ~1%, so a
    warning is returned for the caller to surface/store.
    """
    try:
        length_mm = float(reference_length_mm)
        pixels = float(reference_pixels)
    except (TypeError, ValueError):
        raise ValueError(
            "reference_length_mm and reference_pixels must be numbers."
        ) from None
    if not np.isfinite(length_mm) or not (0.5 <= length_mm <= 2000.0):
        raise ValueError(
            "reference_length_mm must be between 0.5 and 2000 mm; check for "
            "a unit mistake (e.g. cm entered as mm)."
        )
    if not np.isfinite(pixels) or pixels < 20:
        raise ValueError(
            "reference_pixels must be at least 20 pixels; a shorter "
            "reference cannot calibrate millimetre measurements reliably. "
            "Use a longer reference object or move the camera closer."
        )
    scale = length_mm / pixels
    validate_scale(scale)
    warnings: list[str] = []
    if pixels < 100:
        warnings.append(
            f"Reference spans only {pixels:g} px; a +/-1 px reading error "
            f"shifts all measurements by about {100.0 / pixels:.1f}%. "
            "Use a reference spanning 100+ px for ~1% scale accuracy."
        )
    return scale, warnings


def _rect_dimensions(
    contour: np.ndarray,
    scale_x: float,
    scale_y: float,
    is_blue_tray: bool = False,
) -> dict[str, float]:
    """Corrected min-area-rect dimensions for one contour.

    Returns length/width in mm and in pixels (along each axis), the
    mm-per-pixel pitch along the length/width directions, and the rect
    centre in pixel coordinates. The tray-specific pixel-footprint
    correction is applied in pixel units along each axis, so anisotropic
    scales are handled through the directional pitch.
    """
    contour_mm = contour.astype(np.float32) * np.array(
        [scale_x, scale_y], dtype=np.float32
    )
    rect = cv2.minAreaRect(contour_mm)
    (center_x_mm, center_y_mm), _, _ = rect
    box = cv2.boxPoints(rect)
    edge1 = box[1] - box[0]
    edge2 = box[2] - box[1]
    len1 = float(np.hypot(edge1[0], edge1[1]))
    len2 = float(np.hypot(edge2[0], edge2[1]))
    if len1 >= len2:
        raw_length_mm, raw_width_mm = len1, len2
        long_axis, short_axis = edge1, edge2
    else:
        raw_length_mm, raw_width_mm = len2, len1
        long_axis, short_axis = edge2, edge1

    def _pitch(axis: np.ndarray, axis_len_mm: float) -> float:
        # mm travelled per 1-pixel step along this axis direction. For an
        # isotropic scale this is the scale itself at every angle; the
        # anisotropic form follows from mapping the mm-space unit vector
        # back to pixel space.
        if axis_len_mm <= 1e-7:
            return float(min(scale_x, scale_y))
        ux = float(axis[0] / axis_len_mm)
        uy = float(axis[1] / axis_len_mm)
        return float(1.0 / np.hypot(ux / scale_x, uy / scale_y))

    pitch_length = _pitch(long_axis, raw_length_mm)
    pitch_width = _pitch(short_axis, raw_width_mm)
    if is_blue_tray:
        corr_length_px = BLUE_LENGTH_CORRECTION_PX
        corr_width_px = BLUE_WIDTH_CORRECTION_PX
    else:
        corr_length_px = DARK_LENGTH_CORRECTION_PX
        corr_width_px = DARK_WIDTH_CORRECTION_PX
    length_mm = raw_length_mm + corr_length_px * pitch_length
    width_mm = raw_width_mm + corr_width_px * pitch_width
    return {
        "length_mm": float(length_mm),
        "width_mm": float(width_mm),
        "length_px": float(length_mm / pitch_length) if pitch_length > 0 else 0.0,
        "width_px": float(width_mm / pitch_width) if pitch_width > 0 else 0.0,
        "pitch_length_mm": float(pitch_length),
        "pitch_width_mm": float(pitch_width),
        "center_x": float(center_x_mm / scale_x),
        "center_y": float(center_y_mm / scale_y),
    }


def calculate_min_pixel_area(
    mm_per_pixel: float | tuple[float, float] | None,
    min_grain_area_mm2: float = MIN_GRAIN_AREA_MM2,
    image_shape: tuple[int, int] | None = None,
) -> tuple[int, bool]:
    """
    Calculate minimum contour area in pixels from physical mm² threshold.

    Returns:
        (min_area_pixels, is_calibrated):
        - min_area_pixels: Minimum contour area in pixels (clamped to >= 4)
        - is_calibrated: True if physical calibration was provided and valid
    """
    if min_grain_area_mm2 <= 0 or not np.isfinite(min_grain_area_mm2):
        min_grain_area_mm2 = MIN_GRAIN_AREA_MM2

    # Case 1: Separate horizontal and vertical scales (anisotropic)
    if isinstance(mm_per_pixel, (tuple, list)) and len(mm_per_pixel) == 2:
        try:
            scale_x, scale_y = float(mm_per_pixel[0]), float(mm_per_pixel[1])
            if scale_x > 0 and scale_y > 0 and np.isfinite(scale_x) and np.isfinite(scale_y):
                pixel_area_mm2 = scale_x * scale_y
                if pixel_area_mm2 >= 1e-12 and np.isfinite(pixel_area_mm2):
                    min_pixels = round(min_grain_area_mm2 / pixel_area_mm2)
                    if np.isfinite(min_pixels) and min_pixels >= 0:
                        return max(4, int(min_pixels)), True
        except (ValueError, TypeError, OverflowError, ZeroDivisionError):
            pass

    # Case 2: Uniform physical scale
    if isinstance(mm_per_pixel, (int, float)):
        try:
            scale = float(mm_per_pixel)
            if scale > 0 and np.isfinite(scale):
                pixel_area_mm2 = scale * scale
                if pixel_area_mm2 >= 1e-12 and np.isfinite(pixel_area_mm2):
                    min_pixels = round(min_grain_area_mm2 / pixel_area_mm2)
                    if np.isfinite(min_pixels) and min_pixels >= 0:
                        return max(4, int(min_pixels)), True
        except (ValueError, TypeError, OverflowError, ZeroDivisionError):
            pass

    # Case 3: Missing / uncalibrated fallback
    # When uncalibrated, use the documented fallback strategy based on DEFAULT_FALLBACK_SCALE (0.12 mm/pixel).
    # This maintains physical plausibility without claiming verified accuracy, and avoids
    # arbitrary pixel distortion from image cropping or non-standard aspect ratios.
    min_pixels = round(min_grain_area_mm2 / (DEFAULT_FALLBACK_SCALE ** 2))
    return max(4, min_pixels), False


# Morphological & aspect-ratio validation thresholds for rice kernels (Prompt 9)
# In rice agronomic classification (IRRI / USDA / ISO 7301 standards):
# - Round/Short grains: L/B ~ 1.4 - 2.0
# - Medium grains: L/B ~ 2.1 - 3.0
# - Long grains: L/B ~ 3.0 - 3.5
# - Extra-long slender grains (e.g. Basmati, Pusa 1121): L/B ~ 3.5 - 5.5 (max ~6.0)
# - Broken grains/chips: L/B ~ 1.0 - 2.0
# Rice grains cannot physically have width < 0.50 mm (even broken pinpoints are >= 0.8 mm).
# No legitimate rice cultivar exceeds L/B = 6.0; L/B = 8.0 provides a generous safety margin
# ensuring 100% retention of extra-long varieties while rejecting scratches and fibers.
MIN_GRAIN_WIDTH_MM: float = 0.50
MAX_PLAUSIBLE_LB_RATIO: float = 8.0
MIN_CONTOUR_SOLIDITY: float = 0.55
HIGH_ASPECT_RATIO_FLAG_THRESHOLD: float = 5.5


def validate_grain_contour(
    contour: np.ndarray,
    mm_per_pixel: float | tuple[float, float] | None = None,
    min_grain_area_mm2: float = MIN_GRAIN_AREA_MM2,
    min_grain_width_mm: float = MIN_GRAIN_WIDTH_MM,
    max_lb_ratio: float = MAX_PLAUSIBLE_LB_RATIO,
    min_solidity: float = MIN_CONTOUR_SOLIDITY,
    is_blue_tray: bool = False,
) -> tuple[bool, str, dict[str, Any]]:
    """
    Validate whether a contour exhibits physical dimensions and shape plausible for a rice grain.

    Rejects:
    - Degenerate contours (< 4 pixels or collinear 1D lines)
    - Dust / noise artifacts (area < min_grain_area_mm2)
    - Extremely thin scratches / hair / fibers (width < min_grain_width_mm)
    - Extreme aspect-ratio outliers (lb_ratio > max_lb_ratio)
    - Highly concave / serpentine artifacts (solidity < min_solidity)

    Returns:
        (is_valid, rejection_reason, metrics_dict)
    """
    if min_solidity is None or min_solidity < 0 or not np.isfinite(min_solidity):
        min_solidity = MIN_CONTOUR_SOLIDITY

    # Uncalibrated (mm_per_pixel=None): physical gates run on the internal
    # fallback scale so segmentation behaviour is unchanged, but no mm
    # values are reported in the metrics.
    is_calibrated = mm_per_pixel is not None
    if contour is None or len(contour) < 3:
        dist_px = 0.0
        if contour is not None and len(contour) == 2:
            p1, p2 = contour[0][0], contour[1][0]
            dist_px = float(np.hypot(p1[0] - p2[0], p1[1] - p2[1]))
        length_mm = None
        if is_calibrated:
            sx, _ = validate_scale(mm_per_pixel)  # type: ignore[arg-type]
            length_mm = round(dist_px * sx, 3)
        return False, "degenerate_contour", {
            "reason": "Contour has fewer than 3 vertices (collinear segment/scratch)",
            "width_mm": 0.0 if is_calibrated else None,
            "length_mm": length_mm,
            "lb_ratio": 999.0,
            "length_px": round(dist_px, 1),
            "width_px": 0.0,
            "area_px": 0.0,
            "area_mm2": 0.0 if is_calibrated else None,
            "solidity": 0.0,
        }

    area_px = float(cv2.contourArea(contour))

    if is_calibrated:
        scale_x, scale_y = validate_scale(mm_per_pixel)  # type: ignore[arg-type]
    else:
        scale_x = scale_y = DEFAULT_FALLBACK_SCALE

    # Corrected rotated bounding box; identical correction to
    # _measure_grain_details so validation metrics match measurements.
    dims = _rect_dimensions(contour, scale_x, scale_y, is_blue_tray=is_blue_tray)
    length_mm = dims["length_mm"]
    width_mm = dims["width_mm"]
    pitch_in_width_dir = dims["pitch_width_mm"]
    length_px = dims["length_px"]
    width_px = dims["width_px"]

    area_mm2 = area_px * (scale_x * scale_y)
    safe_width = max(width_mm, 1e-4)
    lb_ratio = float(length_mm / safe_width)

    hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull))
    solidity = float(area_px / hull_area) if hull_area > 0 else 0.0

    # Pick's theorem boundary compensation: cv2.contourArea connects pixel centers,
    # underestimating discrete raster pixel area by ~ perimeter/2 + 1.
    perimeter_px = float(cv2.arcLength(contour, True))
    effective_pixel_area = max(area_px, area_px + 0.5 * perimeter_px + 1.0)
    effective_area_mm2 = effective_pixel_area * (scale_x * scale_y)

    # Width already carries the pixel-footprint correction; the effective
    # width adds a further half pitch as admission margin so valid small
    # broken fragments are retained by the minimum-width gate below.
    effective_width_mm = width_mm + 0.5 * pitch_in_width_dir
    effective_width_px = effective_width_mm / pitch_in_width_dir if pitch_in_width_dir > 0 else 0.0

    metrics: dict[str, Any] = {
        "area_px": round(area_px, 1),
        "area_mm2": round(area_mm2, 3) if is_calibrated else None,
        "effective_area_mm2": round(effective_area_mm2, 3) if is_calibrated else None,
        "effective_pixel_area": round(effective_pixel_area, 1),
        "length_mm": round(length_mm, 3) if is_calibrated else None,
        "width_mm": round(width_mm, 3) if is_calibrated else None,
        "effective_width_mm": round(effective_width_mm, 3) if is_calibrated else None,
        "lb_ratio": round(lb_ratio, 3),
        "solidity": round(solidity, 3),
        "length_px": round(length_px, 1),
        "width_px": round(width_px, 1),
        "effective_width_px": round(effective_width_px, 1),
    }

    # 1. Zero or near-zero width (e.g. 1-pixel line / collinear points / scratches)
    if width_mm < 0.1 or width_px < 1.0:
        return False, "near_zero_width", {**metrics, "reason": f"Near-zero width ({width_mm:.3f} mm, {width_px:.1f} px)"}

    # 2. Minimum width check (scratch / hair / fiber)
    # Compensates for pixel-center boundary shrink so valid small broken fragments >= min_grain_width_mm are retained
    if effective_width_mm < min_grain_width_mm:
        return False, "too_thin", {**metrics, "reason": f"Width {width_mm:.2f} mm (effective {effective_width_mm:.2f} mm) < minimum {min_grain_width_mm:.2f} mm (scratch/hair)"}

    # 3. Maximum plausible aspect ratio (scratch / hair / artifact)
    if lb_ratio > max_lb_ratio:
        return False, "extreme_aspect_ratio", {**metrics, "reason": f"Aspect ratio {lb_ratio:.2f} > maximum {max_lb_ratio:.1f}"}

    # 4. Solidity check (irregular / serpentine shape / hair)
    if solidity < min_solidity:
        return False, "low_solidity", {**metrics, "reason": f"Solidity {solidity:.2f} < minimum {min_solidity:.2f} (irregular shape)"}

    # 5. Minimum area check (dust / sensor noise)
    # Uses Pick's theorem boundary compensation to align with calculate_min_pixel_area and pre-filters
    if effective_area_mm2 < min_grain_area_mm2:
        return False, "below_min_area", {**metrics, "reason": f"Area {area_mm2:.2f} mm² (effective {effective_area_mm2:.2f} mm²) < minimum {min_grain_area_mm2:.2f} mm²"}

    if effective_pixel_area < 4.0:
        return False, "degenerate_contour", {"reason": f"Contour area {area_px:.1f} px < 4 px", "area_px": area_px}

    return True, "", metrics
MIN_THRESHOLD_BRIGHTNESS = 50
BRIGHT_VALUE_THRESHOLD = 238
LOW_SATURATION_THRESHOLD = 12
LOW_CONFIDENCE_THRESHOLD = 0.6
FEATURE_NAMES = (
    "length_mm",
    "width_mm",
    "lb_ratio",
    "chalk_fraction",
    "mean_red",
    "mean_green",
    "mean_blue",
    "saturation",
)
FEATURE_LABELS = {
    "length_mm": "grain length",
    "width_mm": "grain width",
    "lb_ratio": "length-to-width ratio",
    "chalk_fraction": "chalk fraction",
    "mean_red": "mean red colour",
    "mean_green": "mean green colour",
    "mean_blue": "mean blue colour",
    "saturation": "colour saturation",
}
LABEL_COLORS_BGR = {
    "good": (0, 200, 0),
    "broken": (0, 0, 255),
    "chalky": (0, 165, 255),
    "discolored": (180, 0, 180),
}


# ---------------------------------------------------------------------------
# P3 chalkiness: one batch-relative colour model for dark and blue trays.
#
# The old model used two incompatible absolute-colour rules (near-clipped
# neutral white on dark trays; almost any cream pixel on blue trays), so a
# cream 0%-chalk grain read 100% chalk on blue and a true 42%-chalk grain
# read 0% after a x0.92 exposure change.  Chalk is instead measured
# relative to the batch's own cream reference (median of per-grain median
# RGB over eroded masks).  Per-channel ratios to that reference cancel
# exposure gain and white-balance gains: chalk is brighter than cream in
# every channel and disproportionately brighter in blue (cream's weakest
# channel), i.e. whiter and less yellow than the reference.  A secondary
# neutral-whiteness rule (saturation/spread well below the reference)
# catches dull chalk.  Constants were tuned on synthetic known-area
# probes (tests/test_chalk_p3.py); they assume most grains in the batch
# are normal cream, which is what makes the reference meaningful.
CHALK_ERODE_MM: float = 0.15          # rim/shadow exclusion depth
CHALK_OPEN_DIAMETER_MM: float = 0.20  # min chalk-region width kept
CHALK_MIN_BLUE_RATIO: float = 1.08    # B / reference B
CHALK_MIN_GREEN_RATIO: float = 1.00   # G / reference G
CHALK_MIN_BLUE_RED_GAIN: float = 0.05  # (B/refB) - (R/refR): de-yellowing
CHALK_MIN_MEDIAN_RATIO: float = 0.98
CHALK_SATURATION_RATIO: float = 0.55
CHALK_SPREAD_RATIO: float = 0.60
CHALK_VALUE_RATIO: float = 0.95
# A reference this neutral is not cream (e.g. an all-chalky batch); the
# batch-relative model then degenerates and per-grain contrast is used.
CHALK_REFERENCE_MIN_SATURATION: float = 10.0
CHALK_REFERENCE_MIN_SPREAD: float = 10.0
CHALKY_FLAG_THRESHOLD: float = 0.20

TRAY_MODES = ("auto", "dark", "blue")


def validate_tray_mode(tray_mode: str | None) -> str:
    """Normalise/validate tray_mode; None means "auto"."""
    if tray_mode is None:
        return "auto"
    mode = str(tray_mode).strip().lower()
    if mode not in TRAY_MODES:
        raise ValueError(
            f"tray_mode must be one of {', '.join(TRAY_MODES)}; got {tray_mode!r}"
        )
    return mode


def validate_expected_length_mm(
    expected_length_mm: float | None,
) -> float | None:
    """Validate the optional whole-grain reference length for broken rule."""
    if expected_length_mm is None:
        return None
    value = float(expected_length_mm)
    if not np.isfinite(value) or not (2.0 <= value <= 15.0):
        raise ValueError(
            "expected_length_mm must be between 2 and 15 mm "
            f"(whole-grain length of the variety); got {expected_length_mm!r}"
        )
    return value


def _resolve_tray(
    image_bgr: np.ndarray, tray_mode: str | None
) -> tuple[bool, str, str]:
    """Return (is_blue_tray, normalised_mode, source explicit|auto)."""
    mode = validate_tray_mode(tray_mode)
    if mode == "blue":
        return True, mode, "explicit"
    if mode == "dark":
        return False, mode, "explicit"
    b_med = float(np.median(image_bgr[:, :, 0]))
    r_med = float(np.median(image_bgr[:, :, 2]))
    return b_med > r_med + 35, mode, "auto"


def _eroded_grain_mask(
    contour: np.ndarray, box_width: int, box_height: int,
    offset_x: int, offset_y: int, mean_scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Filled contour mask eroded ~CHALK_ERODE_MM; uneroded if that empties it.

    The rim of a grain carries shadow, tray bleed and threshold-edge
    pixels that are not endosperm colour; excluding it keeps both the
    cream reference and the chalk denominator honest.
    """
    mask = np.zeros((box_height, box_width), dtype=np.uint8)
    cv2.drawContours(
        mask, [contour - [offset_x, offset_y]], -1, 255, thickness=cv2.FILLED
    )
    depth_px = max(1, int(round(CHALK_ERODE_MM / mean_scale)))
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * depth_px + 1, 2 * depth_px + 1)
    )
    eroded = cv2.erode(mask, kernel)
    if cv2.countNonZero(eroded) < 20:
        return mask, mask
    return eroded, mask


def _grain_crop(
    contour: np.ndarray, image: np.ndarray, mean_scale: float
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    """Return (crop_rgb, eroded_mask, bbox, filled_mask) for a contour."""
    x, y, box_width, box_height = cv2.boundingRect(contour)
    crop_bgr = image[y : y + box_height, x : x + box_width]
    mask, filled = _eroded_grain_mask(
        contour, box_width, box_height, x, y, mean_scale
    )
    return crop_bgr[:, :, ::-1], mask, (x, y, box_width, box_height), filled


def _colour_reference(median_rgb: np.ndarray) -> dict:
    """Cream reference dict from an RGB triple, with degeneracy flag."""
    ref = np.asarray(median_rgb, dtype=np.float64)
    ref = np.maximum(ref, 1.0)
    spread = float(ref.max() - ref.min())
    value = float(ref.max())
    saturation = 255.0 * spread / value if value > 0 else 0.0
    return {
        "rgb": ref,
        "spread": spread,
        "value": value,
        "saturation": saturation,
        "degenerate": (
            saturation <= CHALK_REFERENCE_MIN_SATURATION
            and spread <= CHALK_REFERENCE_MIN_SPREAD
        ),
    }


def _batch_cream_reference(median_rgbs: list[np.ndarray]) -> dict:
    """Robust batch cream reference: median of per-grain median RGB."""
    return _colour_reference(np.median(np.asarray(median_rgbs), axis=0))


def _chalk_fraction(
    crop_rgb: np.ndarray,
    eroded_mask: np.ndarray,
    reference: dict,
    mean_scale: float,
) -> float:
    """Fraction of eroded-mask pixels that are chalk relative to reference.

    Opening-by-reconstruction: a chalk component is kept whole only if
    it survives erosion by a ~CHALK_OPEN_DIAMETER_MM kernel, so small
    specular spots are removed without shrinking a real chalk patch
    (plain opening would bias its area down).
    """
    inside = eroded_mask > 0
    denom = int(inside.sum())
    if denom == 0:
        return 0.0
    # Work on eroded-mask pixels only (a rotated grain's bounding box
    # is mostly background), in float32.
    rgb = crop_rgb[inside].astype(np.float32)
    ratios = rgb / reference["rgb"].astype(np.float32)[None, :]
    r_ratio, g_ratio, b_ratio = ratios[:, 0], ratios[:, 1], ratios[:, 2]
    median_ratio = (
        ratios.sum(axis=1) - ratios.min(axis=1) - ratios.max(axis=1))
    spread = rgb.max(axis=1) - rgb.min(axis=1)
    value = rgb.max(axis=1)
    saturation = np.where(value > 0, 255.0 * spread / np.maximum(value, 1.0), 0.0)

    ratio_rule = (
        (b_ratio >= CHALK_MIN_BLUE_RATIO)
        & (g_ratio >= CHALK_MIN_GREEN_RATIO)
        & ((b_ratio - r_ratio) >= CHALK_MIN_BLUE_RED_GAIN)
        & (median_ratio >= CHALK_MIN_MEDIAN_RATIO)
    )
    neutral_rule = (
        (saturation <= max(8.0, CHALK_SATURATION_RATIO * reference["saturation"]))
        & (spread <= max(8.0, CHALK_SPREAD_RATIO * reference["spread"]))
        & (value >= CHALK_VALUE_RATIO * reference["value"])
        & (b_ratio >= 1.02)
    )
    chalk = np.zeros(eroded_mask.shape, dtype=np.uint8)
    chalk_inside = np.zeros(denom, dtype=np.uint8)
    chalk_inside[ratio_rule | neutral_rule] = 255
    chalk[inside] = chalk_inside

    open_px = max(1, int(round(CHALK_OPEN_DIAMETER_MM / mean_scale)))
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * open_px + 1, 2 * open_px + 1)
    )
    survivors = cv2.erode(chalk, kernel)
    if cv2.countNonZero(survivors) == 0:
        return 0.0
    count, labels = cv2.connectedComponents(chalk, connectivity=8)
    keep = np.zeros(count, dtype=bool)
    keep[np.unique(labels[survivors > 0])] = True
    keep[0] = False
    kept = keep[labels]
    return float(kept.sum() / denom)


def _measure_grain_details(
    contour: np.ndarray,
    image: np.ndarray,
    mm_per_pixel: float | tuple[float, float] | None,
    is_blue_tray: bool = False,
    chalk_reference: dict | None = None,
    chalk_basis: str | None = None,
    _crop: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[dict, float]:
    """Measure one grain; return dimensions and mean HSV saturation.

    With ``mm_per_pixel=None`` the grain is uncalibrated: length/width are
    reported as ESTIMATED millimetres at the assumed scale
    DEFAULT_FALLBACK_SCALE (0.12 mm/px), measurement_basis=
    "estimated_uncalibrated".  The estimate is only as good as that
    assumption; calibrate with a reference for accurate mm.
    """
    is_calibrated = mm_per_pixel is not None
    if is_calibrated:
        scale_x, scale_y = validate_scale(mm_per_pixel)  # type: ignore[arg-type]
    else:
        scale_x = scale_y = DEFAULT_FALLBACK_SCALE
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be a three-channel BGR image")

    dims = _rect_dimensions(contour, scale_x, scale_y, is_blue_tray=is_blue_tray)
    length_mm = dims["length_mm"]
    width_mm = dims["width_mm"]
    center_x = dims["center_x"]
    center_y = dims["center_y"]
    x, y, box_width, box_height = cv2.boundingRect(contour)

    crop_bgr = image[y : y + box_height, x : x + box_width]
    if _crop is not None:
        contour_mask = _crop[2]
    else:
        contour_mask = np.zeros((box_height, box_width), dtype=np.uint8)
        cv2.drawContours(
            contour_mask, [contour - [x, y]], -1, 255, thickness=cv2.FILLED
        )
    grain_pixels = contour_mask > 0
    grain_bgr = crop_bgr[grain_pixels]
    if grain_bgr.size == 0:
        raise ValueError("contour does not contain any image pixels")

    grain_rgb = grain_bgr[:, ::-1]
    # P3 batch-relative chalk: eroded-mask denominator (rim/shadow
    # excluded), one model for both trays.  Without a batch reference
    # (single-grain measurement) the grain's own median is the cream
    # reference, which measures within-grain chalk contrast only.
    mean_scale = float(np.sqrt(scale_x * scale_y))
    if _crop is not None:
        crop_rgb, eroded_mask = _crop[0], _crop[1]
    else:
        crop_rgb, eroded_mask, _, _ = _grain_crop(contour, image, mean_scale)
    if chalk_reference is None:
        own_median = np.median(crop_rgb[eroded_mask > 0], axis=0)
        chalk_reference = _colour_reference(own_median)
        chalk_basis = chalk_basis or "within_grain"
        if chalk_reference["degenerate"]:
            # The whole grain is near-neutral white: within-grain
            # contrast cannot see chalk, so fall back to absolute
            # whiteness of the median itself.
            chalk_frac = 1.0 if chalk_reference["value"] >= 230.0 else 0.0
        else:
            chalk_frac = _chalk_fraction(
                crop_rgb, eroded_mask, chalk_reference, mean_scale
            )
    else:
        chalk_basis = chalk_basis or "batch_relative"
        chalk_frac = _chalk_fraction(
            crop_rgb, eroded_mask, chalk_reference, mean_scale
        )
    mean_rgb = grain_rgb.mean(axis=0)
    safe_width = max(width_mm, 1e-4)
    measurement = {
        "length_mm": round(float(length_mm), 3),
        "width_mm": round(float(width_mm), 3),
        "length_px": round(float(dims["length_px"]), 2),
        "width_px": round(float(dims["width_px"]), 2),
        "lb_ratio": round(float(length_mm / safe_width), 3),
        "measurement_basis": "calibrated" if is_calibrated else "estimated_uncalibrated",
        # ~half a pixel along the length axis: threshold-edge placement
        # cannot be located more precisely than that from a binary mask.
        # For estimated_uncalibrated grains this is only the pixel-edge
        # component; the unknown scale error dominates and is not included.
        "measurement_uncertainty_mm": round(
            0.5 * float(dims["pitch_length_mm"]), 3
        ),
        "assumed_mm_per_pixel": (
            None if is_calibrated else DEFAULT_FALLBACK_SCALE
        ),
        "bbox": [int(x), int(y), int(box_width), int(box_height)],
        "center": [round(float(center_x), 2), round(float(center_y), 2)],
        "mean_rgb": [round(float(channel), 1) for channel in mean_rgb],
        "chalk_fraction": round(float(chalk_frac), 4),
        "chalk_basis": chalk_basis,
        "chalk_reference_degenerate": bool(chalk_reference["degenerate"]),
    }
    # Mean HSV saturation by formula (S = 255*(max-min)/max), avoiding
    # a per-grain colour conversion for one summary number.
    channel_max = grain_bgr.max(axis=1).astype(np.float64)
    channel_min = grain_bgr.min(axis=1).astype(np.float64)
    saturation = np.where(
        channel_max > 0,
        255.0 * (channel_max - channel_min) / np.maximum(channel_max, 1.0),
        0.0,
    )
    return measurement, float(saturation.mean())


def _measure_batch_details(
    contours: list[np.ndarray],
    image: np.ndarray,
    mm_per_pixel: float | tuple[float, float] | None,
    is_blue_tray: bool = False,
) -> tuple[list[tuple[dict, float, np.ndarray]], str]:
    """Two-pass batch measurement with a batch-relative chalk reference.

    Pass 1 collects each grain's eroded-mask median RGB; the cream
    reference is the median of those medians (robust while most grains
    are normal cream).  With fewer than 3 grains, or a degenerate
    (near-neutral) reference such as an all-chalky batch, chalk falls
    back to within-grain contrast and the basis says so.  Returns
    ([(measurement, saturation, contour), ...], chalk_basis).
    """
    if mm_per_pixel is not None:
        scale_x, scale_y = validate_scale(mm_per_pixel)  # type: ignore[arg-type]
    else:
        scale_x = scale_y = DEFAULT_FALLBACK_SCALE
    mean_scale = float(np.sqrt(scale_x * scale_y))

    medians: list[np.ndarray] = []
    usable: list[np.ndarray] = []
    crops: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for contour in contours:
        try:
            crop_rgb, eroded_mask, _, filled_mask = _grain_crop(
                contour, image, mean_scale)
            pixels = crop_rgb[eroded_mask > 0]
            if pixels.size == 0:
                continue
            medians.append(np.median(pixels, axis=0))
            usable.append(contour)
            crops.append((crop_rgb, eroded_mask, filled_mask))
        except (ValueError, cv2.error) as exc:
            LOGGER.warning("Skipping degenerate contour during analysis: %s", exc)

    reference = None
    basis = "within_grain"
    if len(medians) >= 3:
        candidate = _batch_cream_reference(medians)
        if not candidate["degenerate"]:
            reference = candidate
            basis = "batch_relative"

    details = []
    for contour, crop in zip(usable, crops):
        try:
            measurement, saturation = _measure_grain_details(
                contour,
                image,
                mm_per_pixel,
                is_blue_tray=is_blue_tray,
                chalk_reference=reference,
                chalk_basis=basis,
                _crop=crop,
            )
            details.append((measurement, saturation, contour))
        except ValueError as exc:
            LOGGER.warning("Skipping degenerate contour during analysis: %s", exc)
    return details, basis


def feature_vector(measurement: dict, saturation: float) -> list[float]:
    """Return the classifier features in the documented order."""
    red, green, blue = measurement["mean_rgb"]
    return [
        float(measurement["length_mm"]),
        float(measurement["width_mm"]),
        float(measurement["lb_ratio"]),
        float(measurement["chalk_fraction"]),
        float(red),
        float(green),
        float(blue),
        float(saturation),
    ]


# ---------------------------------------------------------------------------
# P1 grain splitter (prototype fix, AgriVisio @9db9896)
#
# Design notes
# ------------
# * Splitting is per connected component.  Distance-transform basins are
#   merged back together whenever the saddle (neck) between them is at
#   least SPLIT_SADDLE_MERGE_RATIO of the smaller basin peak, i.e. a basin
#   pair is only kept apart when there is a genuinely narrow neck.  A
#   single waisted grain therefore stays one grain, while two grains
#   touching end-to-end (neck a small fraction of grain width) split.
# * Every foreground pixel of a processed component is assigned to exactly
#   one region (nearest seed, physical units).  No watershed boundary
#   pixels are discarded, so turning splitting on no longer erodes every
#   grain by ~1 px per side.
# * All morphology / seed parameters are derived from mm_per_pixel
#   (documented fallback DEFAULT_FALLBACK_SCALE when uncalibrated), never
#   from image dimensions, so counts are invariant to crop/resolution
#   when the correct scale is supplied.  The old blue-tray median-length
#   regime switch is deleted.
# * A region that is implausible as a single grain (area / width / length
#   above the MAX_PLAUSIBLE_* limits below) may be split by a gated
#   two-grain model (projection-valley for parallel / end-to-end pairs,
#   two-line clustering for crossing pairs).  The gate requires positive
#   evidence of two grains (a projection valley or a large two-line
#   residual improvement), so a merely large single grain is not cut.
# * Component accounting: every component is either retained, tallied in
#   rejection_breakdown with a reason, or tallied as border_partial.
#   Seedless / narrow components fall back to whole-component validation;
#   small or invalid regions merge into their best neighbour instead of
#   deleting pixels.
# * Border policy (all trays, split and no-split): a component touching
#   any image edge, or the calibration-card boundary when the card is
#   being ignored, is a partial grain.  It is excluded from the returned
#   contours and tallied as "border_partial" in rejection_breakdown
#   (and border_partial_count in diagnostics) rather than being counted
#   as a whole grain or vanishing silently.
# ---------------------------------------------------------------------------

SPLIT_SADDLE_MERGE_RATIO: float = 0.65
SPLIT_MIN_PEAK_RADIUS_MM: float = 0.25
SPLIT_SEED_SPACING_MM: float = 0.90
CLOSING_DIAMETER_MM: float = 0.36
BLUR_DIAMETER_MM: float = 0.48
# Tray-glare deletion now needs strong evidence.  The old B-R > 3 rule
# deleted shaded grain parts under blue-ish (daylight) lighting and lost
# ~35-40% of grains; genuine blue tray reflection is far bluer than this.
GLARE_MIN_BLUE_EXCESS: int = 70
GLARE_MAX_RED: int = 150
# Upper plausibility limits for one rice grain, used only to decide
# whether a region may be attempted as a two-grain cluster.  Generous:
# extra-long basmati ~8.4x1.8 mm (area ~11.9 mm2), round japonica
# ~5x3 mm (area ~11.8 mm2) both stay below every limit.
MAX_PLAUSIBLE_GRAIN_AREA_MM2: float = 12.8
MAX_PLAUSIBLE_GRAIN_WIDTH_MM: float = 3.1
MAX_PLAUSIBLE_GRAIN_LENGTH_MM: float = 10.0
MODEL_SPLIT_MAX_VALLEY_RATIO: float = 0.86
MODEL_SPLIT_MIN_PEAK_SEPARATION_MM: float = 1.0
# Large touching clusters (dense samples) cannot be separated grain by
# grain with neck/model tests; above this area, seed-grouped assignment
# with a physical seed spacing is used instead.
CLUSTER_MIN_AREA_MM2: float = 30.0
CLUSTER_SEED_SPACING_MM: float = 2.1
CLUSTER_MIN_PEAK_RADIUS_MM: float = 0.35


def _resolve_scale(
    mm_per_pixel: float | tuple[float, float] | None,
) -> tuple[float, float, float, bool]:
    """Return (scale_x, scale_y, mean_scale, is_calibrated)."""
    if isinstance(mm_per_pixel, (tuple, list)) and len(mm_per_pixel) == 2:
        try:
            sx, sy = float(mm_per_pixel[0]), float(mm_per_pixel[1])
            if sx > 0 and sy > 0 and np.isfinite(sx) and np.isfinite(sy):
                return sx, sy, float(np.sqrt(sx * sy)), True
        except (TypeError, ValueError):
            pass
    elif isinstance(mm_per_pixel, (int, float)):
        try:
            s = float(mm_per_pixel)
            if s > 0 and np.isfinite(s):
                return s, s, s, True
        except (TypeError, ValueError):
            pass
    s = DEFAULT_FALLBACK_SCALE
    return s, s, s, False


def _kernel_size(diameter_mm: float, scale: float) -> int:
    """Odd kernel size in px for a physical diameter (1 = no-op)."""
    n = int(round(diameter_mm / scale))
    if n % 2 == 0:
        n -= 1
    return max(1, n)


def _fill_holes(mask: np.ndarray, max_hole_area_px: int) -> np.ndarray:
    """Fill small background holes fully enclosed by foreground.

    Size-limited: enclosed voids *between* grains in a dense sample are
    background, not grain interior, and must not be filled.
    """
    inverse = (mask == 0).astype(np.uint8)
    count, labels = cv2.connectedComponents(inverse, connectivity=4)
    if count <= 1:
        return mask
    border_labels = set(
        np.unique(
            np.concatenate(
                [labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]]
            )
        ).tolist()
    )
    areas = np.bincount(labels.ravel(), minlength=count)
    lut = np.zeros(count, dtype=bool)
    for i in range(1, count):
        if i not in border_labels and areas[i] <= max_hole_area_px:
            lut[i] = True
    holes = lut[labels]
    if not holes.any():
        return mask
    filled = mask.copy()
    filled[holes] = 255
    return filled


def _prepare_foreground(mask: np.ndarray, scale_x: float, scale_y: float) -> np.ndarray:
    """Physical-size closing + hole fill.  No opening: opening eroded
    grain tips/waists and the opened mask was then measured."""
    kx = _kernel_size(CLOSING_DIAMETER_MM, scale_x)
    ky = _kernel_size(CLOSING_DIAMETER_MM, scale_y)
    if kx > 1 or ky > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kx, ky))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return _fill_holes(mask, max(1, int(round(1.5 / (scale_x * scale_y)))))


def _region_contour(region_mask: np.ndarray, offset: tuple[int, int] = (0, 0)):
    found, _ = cv2.findContours(
        region_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=offset
    )
    if not found:
        return None
    return max(found, key=cv2.contourArea)


def _region_metrics(
    region_mask: np.ndarray, scale_x: float, scale_y: float,
    need_solidity: bool = False,
) -> dict:
    """Area / length / width (and solidity on request) of a region, mm.

    Solidity needs a convex hull; most callers only test
    area/length/width plausibility, so it is opt-in (0.0 otherwise).
    """
    area_px = int(cv2.countNonZero(region_mask))
    contour = _region_contour(region_mask)
    if contour is None or len(contour) < 3:
        return {"area_mm2": area_px * scale_x * scale_y, "length_mm": 0.0,
                "width_mm": 0.0, "solidity": 0.0, "area_px": area_px}
    contour_mm = contour.astype(np.float32) * np.array(
        [scale_x, scale_y], dtype=np.float32
    )
    (_, _), (side_a, side_b), _ = cv2.minAreaRect(contour_mm)
    solidity = 0.0
    if need_solidity:
        hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
        solidity = (
            float(cv2.contourArea(contour) / hull_area)
            if hull_area > 0 else 0.0
        )
    return {
        "area_mm2": area_px * scale_x * scale_y,
        "length_mm": float(max(side_a, side_b)),
        "width_mm": float(min(side_a, side_b)),
        "solidity": solidity,
        "area_px": area_px,
    }


def _is_implausible_single(metrics: dict) -> bool:
    return (
        metrics["area_mm2"] > MAX_PLAUSIBLE_GRAIN_AREA_MM2
        or metrics["width_mm"] > MAX_PLAUSIBLE_GRAIN_WIDTH_MM
        or metrics["length_mm"] > MAX_PLAUSIBLE_GRAIN_LENGTH_MM
    )


def _assign_to_seeds(
    seed_labels: np.ndarray, foreground: np.ndarray,
    scale_x: float, scale_y: float,
) -> np.ndarray:
    """Assign every foreground pixel to its nearest seed (physical units).

    Full assignment is what removes the old watershed erosion: boundary
    pixels belong to a region instead of being discarded.
    """
    if scale_x == scale_y:
        # OpenCV labelled distance transform: each pixel gets the label
        # of its nearest seed pixel (DIST_LABEL_PIXEL numbers the zero
        # pixels row-major).  Far faster than scipy EDT on dense photos.
        seed_ys, seed_xs = np.nonzero(seed_labels)
        if len(seed_ys) == 0:
            return np.zeros_like(seed_labels)
        _, pixel_labels = cv2.distanceTransformWithLabels(
            (seed_labels == 0).astype(np.uint8),
            cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL,
        )
        # DIST_LABEL_PIXEL numbers zero pixels row-major, which is
        # exactly np.nonzero order: one LUT lookup per pixel.
        lut = np.zeros(len(seed_ys) + 1, dtype=np.int32)
        lut[1:] = seed_labels[seed_ys, seed_xs]
        nearest = lut[pixel_labels]
        return np.where(foreground > 0, nearest, 0).astype(np.int32)
    _, indices = scipy.ndimage.distance_transform_edt(
        seed_labels == 0, sampling=(scale_y, scale_x), return_indices=True
    )
    nearest = seed_labels[indices[0], indices[1]]
    return np.where(foreground > 0, nearest, 0).astype(np.int32)


def _local_maxima(distance_mm: np.ndarray, spacing_px: int,
                  min_peak_mm: float, foreground: np.ndarray) -> np.ndarray:
    """Pixels that are local maxima of the distance transform."""
    if spacing_px > 1:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (spacing_px, spacing_px))
        is_max = distance_mm >= cv2.dilate(distance_mm, kernel) - 1e-6
    else:
        is_max = np.ones(distance_mm.shape, dtype=bool)
    return (
        is_max
        & (distance_mm >= min_peak_mm)
        & (foreground > 0)
    ).astype(np.uint8)


def _bbox_crop(mask: np.ndarray):
    """(cropped_mask, (y0, y1, x0, x1)) tight around foreground."""
    x, y, w, h = cv2.boundingRect(mask)
    if w == 0 or h == 0:
        return mask, (0, mask.shape[0], 0, mask.shape[1])
    return mask[y:y + h, x:x + w], (y, y + h, x, x + w)



def _basin_regions(
    comp_mask: np.ndarray, scale_x: float, scale_y: float,
    merge_ratio: float = SPLIT_SADDLE_MERGE_RATIO,
) -> np.ndarray:
    """Distance-transform basins merged by the saddle/neck prominence test.

    Returns an int32 label image (0 = background, 1..n = regions) that
    covers every foreground pixel of the component.
    """
    # Pad so a tight component crop does not inflate distances at its
    # edges (foreground touching the array border has background beyond).
    comp_mask = np.pad(comp_mask, 2)
    mean_scale = float(np.sqrt(scale_x * scale_y))
    distance_mm = cv2.distanceTransform(comp_mask, cv2.DIST_L2, 5) * mean_scale
    sigma_px = 0.04 / mean_scale
    if sigma_px >= 0.3:
        distance_mm = cv2.GaussianBlur(distance_mm, (0, 0), sigma_px)

    spacing = _kernel_size(SPLIT_SEED_SPACING_MM, mean_scale)
    maxima = _local_maxima(
        distance_mm, spacing, SPLIT_MIN_PEAK_RADIUS_MM, comp_mask)
    seed_count, seed_labels = cv2.connectedComponents(maxima, connectivity=8)
    seed_count -= 1
    if seed_count <= 1:
        # No seed (narrow component) or a single peak: whole component is
        # one region.  Nothing vanishes.
        return (comp_mask[2:-2, 2:-2] > 0).astype(np.int32)

    # Per-seed peak distance, over seed pixels only (a tiny subset):
    # np.maximum.at over the whole crop was profiled at tens of
    # seconds on dense photos, and scipy's labelled maximum is worse.
    peaks = np.zeros(seed_count + 1, dtype=np.float64)
    seed_ys, seed_xs = np.nonzero(seed_labels)
    np.maximum.at(
        peaks, seed_labels[seed_ys, seed_xs], distance_mm[seed_ys, seed_xs]
    )

    labels = _assign_to_seeds(seed_labels, comp_mask, scale_x, scale_y)

    # Saddle height between each pair of adjacent basins: the highest
    # point on their shared boundary (min of the two sides' distances).
    saddle = np.zeros((seed_count + 1, seed_count + 1), dtype=np.float64)
    for a, b, da, db in (
        (labels[:, :-1], labels[:, 1:], distance_mm[:, :-1], distance_mm[:, 1:]),
        (labels[:-1, :], labels[1:, :], distance_mm[:-1, :], distance_mm[1:, :]),
    ):
        boundary = (a > 0) & (b > 0) & (a != b)
        if not boundary.any():
            continue
        lo = np.minimum(a, b)[boundary]
        hi = np.maximum(a, b)[boundary]
        height = np.minimum(da, db)[boundary]
        np.maximum.at(saddle, (lo, hi), height)

    # Merge basins in decreasing saddle order (persistent-homology style):
    # a pair stays split only if its best saddle is a narrow neck
    # relative to the smaller peak.
    parent = list(range(seed_count + 1))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    comp_peak = {i: float(peaks[i]) for i in range(1, seed_count + 1)}
    edge_i, edge_j = np.nonzero(np.triu(saddle, k=1) > 0)
    edges = [
        (float(saddle[i, j]), int(i), int(j))
        for i, j in zip(edge_i.tolist(), edge_j.tolist())
    ]
    for height, i, j in sorted(edges, reverse=True):
        ri, rj = find(i), find(j)
        if ri == rj:
            continue
        if height >= merge_ratio * min(comp_peak[ri], comp_peak[rj]):
            parent[rj] = ri
            comp_peak[ri] = max(comp_peak[ri], comp_peak[rj])

    roots = {}
    lut = np.zeros(seed_count + 1, dtype=np.int32)
    for i in range(1, seed_count + 1):
        root = find(i)
        if root not in roots:
            roots[root] = len(roots) + 1
        lut[i] = roots[root]
    return lut[labels][2:-2, 2:-2]


def _coords_mm(mask: np.ndarray, scale_x: float, scale_y: float) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    return np.column_stack([xs * scale_x, ys * scale_y]).astype(np.float64)


def _pca_axes(points: np.ndarray):
    """Centroid, eigenvalues (descending) and axis vectors of points.

    Analytic 2x2 eigendecomposition: np.linalg.eigh overhead dominates
    at the thousands of small calls the splitter makes.
    """
    n = max(len(points), 1)
    centroid = points.sum(axis=0) / n
    cov = points.T @ points / n - np.outer(centroid, centroid)
    a, b, c = float(cov[0, 0]), float(cov[0, 1]), float(cov[1, 1])
    half_trace = 0.5 * (a + c)
    disc = float(np.hypot(0.5 * (a - c), b))
    lam1, lam2 = half_trace + disc, half_trace - disc
    if abs(b) > 1e-12:
        v1 = np.array([lam1 - c, b])
        alt = np.array([b, lam1 - a])
        if alt @ alt > v1 @ v1:
            v1 = alt
    elif a >= c:
        v1 = np.array([1.0, 0.0])
    else:
        v1 = np.array([0.0, 1.0])
    norm = float(np.hypot(v1[0], v1[1])) or 1.0
    v1 = v1 / norm
    vectors = np.column_stack([v1, [-v1[1], v1[0]]])
    return centroid, np.array([lam1, lam2]), vectors


def _projection_candidate(
    mask: np.ndarray, scale_x: float, scale_y: float, axis: int,
    points: np.ndarray | None = None, pca=None,
) -> np.ndarray | None:
    """Split along a PCA axis at a genuine projection valley, else None.

    Parallel pairs valley on the minor axis, end-to-end pairs on the
    major axis.  A single ellipse's projection is unimodal, so the
    valley-depth gate rejects it.
    """
    if points is None:
        points = _coords_mm(mask, scale_x, scale_y)
    if len(points) < 20:
        return None
    centroid, _, axes = pca if pca is not None else _pca_axes(points)
    proj = (points - centroid) @ axes[:, axis]
    bin_mm = max(0.10, float(np.sqrt(scale_x * scale_y)))
    lo, hi = float(proj.min()), float(proj.max())
    bins = max(8, int(np.ceil((hi - lo) / bin_mm)) + 1)
    bin_idx = np.clip(((proj - lo) / bin_mm).astype(np.int64), 0, bins - 1)
    counts = np.bincount(bin_idx, minlength=bins)
    smooth = np.convolve(counts.astype(np.float64), [1, 3, 4, 3, 1], mode="same")
    centers = lo + (np.arange(bins) + 0.5) * bin_mm
    peak1 = int(np.argmax(smooth))
    far = np.abs(centers - centers[peak1]) >= MODEL_SPLIT_MIN_PEAK_SEPARATION_MM
    if not far.any():
        return None
    peak2 = int(np.argmax(np.where(far, smooth, -1)))
    if smooth[peak2] < 0.35 * smooth[peak1]:
        return None
    a, b = sorted((peak1, peak2))
    valley = a + int(np.argmin(smooth[a:b + 1]))
    if smooth[valley] > MODEL_SPLIT_MAX_VALLEY_RATIO * min(smooth[peak1], smooth[peak2]):
        return None
    labels = np.zeros(mask.shape, dtype=np.int32)
    ys, xs = np.nonzero(mask)
    labels[ys, xs] = np.where(proj <= centers[valley], 1, 2)
    return labels


def _two_line_candidate(
    mask: np.ndarray, scale_x: float, scale_y: float,
    points: np.ndarray | None = None, pca=None,
) -> np.ndarray | None:
    """Split a crossing pair by two-line clustering, else None.

    Accepted only when two lines explain the pixels far better than one
    line and both clusters are elongated and balanced.
    """
    if points is None:
        points = _coords_mm(mask, scale_x, scale_y)
    if len(points) < 40:
        return None
    centroid, values, _ = pca if pca is not None else _pca_axes(points)
    centered = points - centroid
    # Angle search on a bounded systematic subsample: the 6-degree
    # grid does not need more than ~500 points to pick a direction;
    # refinement and the acceptance gates use far more/all points.
    stride = max(1, len(points) // 500)
    sample = centered[::stride]
    one_line_rms = float(np.sqrt(max(values[1], 0.0)))

    # Vectorised angle search: perpendicular distances for every
    # candidate normal at once, then all 30x30 angle-pair scores and
    # assignment fractions by broadcasting over the sample (float32;
    # the 6-degree grid makes float64 precision irrelevant here).
    # Same grid/gates as the original nested loop, ~3x faster.
    thetas = np.deg2rad(np.arange(0, 180, 6, dtype=np.float64))
    normals = np.column_stack([-np.sin(thetas), np.cos(thetas)])
    dist_all = np.abs(sample @ normals.T).astype(np.float32)  # (n, 30)
    dist2 = dist_all * dist_all
    pair_scores = np.minimum(
        dist2[:, :, None], dist2[:, None, :]).mean(axis=0)    # (30, 30)
    pair_fracs = (
        dist_all[:, :, None] <= dist_all[:, None, :]).mean(axis=0)
    angle_idx = np.arange(len(thetas))
    best = None
    for delta_deg in range(24, 157, 6):
        partner = (angle_idx + delta_deg // 6) % len(thetas)
        fracs = pair_fracs[angle_idx, partner]
        scores = pair_scores[angle_idx, partner]
        valid = (fracs >= 0.25) & (fracs <= 0.75)
        if not valid.any():
            continue
        i = int(np.argmin(np.where(valid, scores, np.inf)))
        if best is None or scores[i] < best[0]:
            best = (float(scores[i]), float(thetas[i]),
                    float(thetas[i] + np.deg2rad(delta_deg)))
    if best is None:
        return None
    _, theta, phi = best
    directions = [np.array([np.cos(theta), np.sin(theta)]),
                  np.array([np.cos(phi), np.sin(phi)])]
    centers = [centroid.copy(), centroid.copy()]
    # Refine line parameters on a bounded subsample; assign all points
    # once at the end.  Same gates, far less work on dense photos.
    stride_r = max(1, len(points) // 800)
    refine_points = points[::stride_r]
    assign_r = np.zeros(len(refine_points), dtype=np.int32)
    for _ in range(6):
        dists = []
        for center, direction in zip(centers, directions):
            rel = refine_points - center
            # |cross(rel, unit direction)| = perpendicular distance.
            dists.append(np.abs(
                rel[:, 0] * direction[1] - rel[:, 1] * direction[0]))
        new_assign = (dists[1] < dists[0]).astype(np.int32)
        if np.array_equal(new_assign, assign_r) and _ > 0:
            assign_r = new_assign
            break
        assign_r = new_assign
        for k in (0, 1):
            cluster = refine_points[assign_r == k]
            if len(cluster) < 20:
                return None
            centers[k], _, axes = _pca_axes(cluster)
            directions[k] = axes[:, 0]
    dists = []
    for center, direction in zip(centers, directions):
        rel = points - center
        dists.append(np.abs(
            rel[:, 0] * direction[1] - rel[:, 1] * direction[0]))
    assign = (dists[1] < dists[0]).astype(np.int32)
    frac = float((assign == 0).mean())
    if frac < 0.28 or frac > 0.72:
        return None
    cos_angle = abs(float(directions[0] @ directions[1]))
    if cos_angle > np.cos(np.deg2rad(25)):
        return None
    chosen = np.where(assign == 0, dists[0], dists[1])
    two_line_rms = float(np.sqrt(np.mean(chosen ** 2)))
    if two_line_rms > 0.50 or two_line_rms > 0.65 * one_line_rms:
        return None
    labels = np.zeros(mask.shape, dtype=np.int32)
    ys, xs = np.nonzero(mask)
    labels[ys, xs] = assign + 1
    return labels


def _candidate_score(
    labels: np.ndarray, scale_x: float, scale_y: float, min_area_mm2: float
) -> float | None:
    """Penalty score for a two-region split, or None if implausible."""
    counts = np.bincount(labels.ravel(), minlength=3)
    total = int(counts[1] + counts[2])
    slices = scipy.ndimage.find_objects(labels)
    score = 0.0
    areas = []
    for label in (1, 2):
        sl = slices[label - 1]
        region = np.where(labels[sl] == label, 255, 0).astype(np.uint8)
        metrics = _region_metrics(region, scale_x, scale_y, need_solidity=True)
        areas.append(metrics["area_px"])
        if metrics["area_mm2"] < min_area_mm2:
            return None
        if metrics["area_px"] < 0.28 * total:
            return None
        if metrics["length_mm"] > MAX_PLAUSIBLE_GRAIN_LENGTH_MM + 0.5:
            return None
        if metrics["width_mm"] > MAX_PLAUSIBLE_GRAIN_WIDTH_MM + 0.5:
            return None
        if metrics["solidity"] < 0.60:
            return None
        if metrics["width_mm"] > 0 and metrics["length_mm"] / metrics["width_mm"] > 6.5:
            return None
        score += max(0.0, metrics["area_mm2"] - MAX_PLAUSIBLE_GRAIN_AREA_MM2)
        score += max(0.0, metrics["width_mm"] - MAX_PLAUSIBLE_GRAIN_WIDTH_MM) * 2
        if metrics["width_mm"] > 0:
            lb_ratio = metrics["length_mm"] / metrics["width_mm"]
            score += 0.5 * abs(float(np.log(max(lb_ratio, 0.1) / 3.0)))
        score += 0.25 * abs(metrics["width_mm"] - 1.9)
    score += abs(areas[0] - areas[1]) / max(total, 1)
    return score


def _try_model_split(
    mask: np.ndarray, scale_x: float, scale_y: float, min_area_mm2: float,
    metrics: dict | None = None,
) -> np.ndarray | None:
    """Gated two-grain split for a region implausible as a single grain."""
    if metrics is None:
        metrics = _region_metrics(mask, scale_x, scale_y)
    if not _is_implausible_single(metrics):
        return None
    candidates = []
    points = _coords_mm(mask, scale_x, scale_y)
    pca = _pca_axes(points) if len(points) >= 20 else None
    # Projection axes are gated by the implausibility they can fix:
    # a parallel pair is too wide, an end-to-end pair too long.  A
    # region implausible only by area (fat/round) tries both.
    axes_to_try = []
    if metrics["width_mm"] > MAX_PLAUSIBLE_GRAIN_WIDTH_MM:
        axes_to_try.append(1)
    if metrics["length_mm"] > MAX_PLAUSIBLE_GRAIN_LENGTH_MM:
        axes_to_try.append(0)
    if not axes_to_try:
        axes_to_try = [1, 0]
    for axis in axes_to_try:
        labels = _projection_candidate(
            mask, scale_x, scale_y, axis, points, pca)
        if labels is not None:
            score = _candidate_score(labels, scale_x, scale_y, min_area_mm2)
            if score is not None:
                candidates.append((score, labels))
    # Two-line search is the expensive candidate; skip it when a
    # projection split already scores as a clean two-grain split, and
    # when the region cannot be a crossing pair: two grains have at
    # most ~2.6x the maximum plausible single-grain area between
    # them, and a crossing pair accepted by the two-line gates
    # (directions >=25 degrees apart) has a bounded PCA eigenvalue
    # ratio (<=~20 for equal grains at the 25-degree limit, less at
    # wider angles).  On the dense 1509 photo this gate kept every
    # one of the 48 successful two-line splits while skipping about
    # half of the calls; a shallow-angle (<~28 degree) equal crossing
    # pair is the known trade-off and falls back to basin splitting.
    eig_ratio = (
        float(pca[1][0] / max(pca[1][1], 1e-9)) if pca is not None else 0.0
    )
    could_cross = (
        metrics["area_mm2"] <= 2.3 * MAX_PLAUSIBLE_GRAIN_AREA_MM2
        and eig_ratio <= 16.0
    )
    if could_cross and (
        not candidates or min(c[0] for c in candidates) > 0.80
    ):
        labels = _two_line_candidate(mask, scale_x, scale_y, points, pca)
        if labels is not None:
            score = _candidate_score(labels, scale_x, scale_y, min_area_mm2)
            if score is not None:
                candidates.append((score, labels))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    # Children must actually look like grains, not merely be two halves
    # of an odd-shaped single region (e.g. a shadow band across a grain).
    # A still-implausible child will be split recursively, so it is
    # allowed a higher penalty (e.g. three parallel grains split 1 + 2).
    best_labels = candidates[0][1]
    best_slices = scipy.ndimage.find_objects(best_labels)
    child_implausible = any(
        _is_implausible_single(
            _region_metrics(
                np.where(
                    best_labels[best_slices[label - 1]] == label, 255, 0
                ).astype(np.uint8),
                scale_x, scale_y,
            )
        )
        for label in (1, 2)
    )
    if candidates[0][0] > (4.0 if child_implausible else 0.80):
        return None
    return best_labels


def _cluster_regions(
    mask: np.ndarray, scale_x: float, scale_y: float,
    seed_spacing_mm: float = CLUSTER_SEED_SPACING_MM,
) -> np.ndarray:
    """Seed-grouped assignment for large dense touching clusters.

    Distance peaks are grouped within CLUSTER_SEED_SPACING_MM (physical
    units, so resolution-invariant), one seed per group, and every
    foreground pixel is assigned to its nearest seed.
    """
    mean_scale = float(np.sqrt(scale_x * scale_y))
    padded = np.pad(mask, 2)
    distance_mm = cv2.distanceTransform(padded, cv2.DIST_L2, 5) * mean_scale
    sigma_px = 0.04 / mean_scale
    if sigma_px >= 0.3:
        distance_mm = cv2.GaussianBlur(distance_mm, (0, 0), sigma_px)
    spacing = _kernel_size(seed_spacing_mm, mean_scale)
    maxima = _local_maxima(
        distance_mm, spacing, CLUSTER_MIN_PEAK_RADIUS_MM, padded)
    # Group maxima within the seed spacing: distance-to-maxima
    # threshold is equivalent to dilating by a spacing-sized kernel
    # but far faster when the spacing is large (long-grain batches).
    dist_to_maxima = cv2.distanceTransform(
        (maxima == 0).astype(np.uint8), cv2.DIST_L2, 5
    )
    grouped = (dist_to_maxima <= spacing / 2.0).astype(np.uint8)
    group_count, group_labels = cv2.connectedComponents(grouped, connectivity=8)
    if group_count <= 2:
        return (mask > 0).astype(np.int32)
    seeds = np.zeros_like(group_labels)
    ys, xs = np.nonzero(maxima)
    groups = group_labels[ys, xs]
    keep = groups > 0
    ys, xs, groups = ys[keep], xs[keep], groups[keep]
    # Highest-distance maxima pixel per group, vectorised: sort by
    # distance descending and take the first occurrence of each group.
    order = np.argsort(-distance_mm[ys, xs], kind="stable")
    _, first = np.unique(groups[order], return_index=True)
    chosen = order[first]
    seeds[ys[chosen], xs[chosen]] = groups[chosen]
    seeds = _compact_labels(seeds)
    labels = _assign_to_seeds(seeds, padded, scale_x, scale_y)
    return labels[2:-2, 2:-2]


def _strip_split(
    mask: np.ndarray, scale_x: float, scale_y: float, count: int, axis: int
) -> np.ndarray:
    """Split a region into `count` equal-area strips along a PCA axis.

    Last-resort fallback for stacked parallel grains, whose union is a
    single fat rectangle with no neck, valley or second distance peak:
    only its implausible width/area reveals the grain count.
    """
    points = _coords_mm(mask, scale_x, scale_y)
    centroid, _, axes = _pca_axes(points)
    proj = (points - centroid) @ axes[:, axis]
    thresholds = np.quantile(proj, [i / count for i in range(1, count)])
    labels = np.zeros(mask.shape, dtype=np.int32)
    ys, xs = np.nonzero(mask)
    labels[ys, xs] = np.searchsorted(thresholds, proj) + 1
    return labels


def _split_mask_recursive(
    mask: np.ndarray, scale_x: float, scale_y: float,
    min_area_mm2: float, depth: int = 0,
    cluster_seed_spacing_mm: float = CLUSTER_SEED_SPACING_MM,
    metrics: dict | None = None,
) -> np.ndarray:
    """Split one component mask into grain regions.

    Implausible-as-single regions try the gated two-grain model first
    (parallel/crossing pairs have no narrow neck for basins to find).
    A plausible single grain is basin-split only on very narrow-neck
    evidence (merge ratio 0.45), so e.g. the two arms of a crossing
    grain separated by the model are not re-split; an implausible
    region where the model fails uses the standard 0.65 ratio.
    """
    # Work on the tight bounding box: sub-regions of a large component
    # otherwise drag the full component crop through every EDT,
    # dilation and contour call in the recursion.  All operations
    # below are translation-invariant (basin/cluster pad their input,
    # so distances at the crop edge see the same background), hence
    # results are identical; labels are pasted back at the end.
    cropped, (cy0, cy1, cx0, cx1) = _bbox_crop(mask)
    if cropped.shape != mask.shape:
        sub = _split_mask_recursive(
            cropped, scale_x, scale_y, min_area_mm2, depth,
            cluster_seed_spacing_mm, metrics,
        )
        out = np.zeros(mask.shape, dtype=np.int32)
        out[cy0:cy1, cx0:cx1] = sub
        return out
    if metrics is None:
        metrics = _region_metrics(mask, scale_x, scale_y)
    implausible = _is_implausible_single(metrics)
    if metrics["area_mm2"] > CLUSTER_MIN_AREA_MM2 and depth < 6:
        labels = _cluster_regions(mask, scale_x, scale_y, cluster_seed_spacing_mm)
        if int(labels.max()) > 1:
            out = np.zeros_like(labels)
            next_label = 1
            for label, sl in enumerate(
                scipy.ndimage.find_objects(labels), 1
            ):
                if sl is None:
                    continue
                region = np.where(
                    labels[sl] == label, 255, 0).astype(np.uint8)
                region_metrics = _region_metrics(region, scale_x, scale_y)
                if _is_implausible_single(region_metrics):
                    sub_labels = _split_mask_recursive(
                        region, scale_x, scale_y, min_area_mm2, depth + 1,
                        cluster_seed_spacing_mm, region_metrics,
                    )
                    for sub_label in range(1, int(sub_labels.max()) + 1):
                        out_sl = out[sl]
                        out_sl[sub_labels == sub_label] = next_label
                        next_label += 1
                else:
                    out_sl = out[sl]
                    out_sl[labels[sl] == label] = next_label
                    next_label += 1
            return out
    if implausible and depth < 3:
        model = _try_model_split(mask, scale_x, scale_y, min_area_mm2, metrics)
        if model is not None:
            out = np.zeros(mask.shape, dtype=np.int32)
            next_label = 1
            model_slices = scipy.ndimage.find_objects(model)
            for sub in (1, 2):
                sl = model_slices[sub - 1]
                child = np.where(model[sl] == sub, 255, 0).astype(np.uint8)
                child_metrics = _region_metrics(child, scale_x, scale_y)
                if not _is_implausible_single(child_metrics):
                    # Plausible model child is terminal: the assignment
                    # boundary pinches it at the crossing/overlap point,
                    # and basin-splitting that pinch would re-split one
                    # grain into its two arms.
                    out[model == sub] = next_label
                    next_label += 1
                    continue
                child_labels = _split_mask_recursive(
                    child, scale_x, scale_y, min_area_mm2, depth + 1,
                    cluster_seed_spacing_mm, child_metrics,
                )
                for child_label in range(1, int(child_labels.max()) + 1):
                    out_sl = out[sl]
                    out_sl[child_labels == child_label] = next_label
                    next_label += 1
            return out
    merge_ratio = SPLIT_SADDLE_MERGE_RATIO if implausible else 0.45
    labels = _basin_regions(mask, scale_x, scale_y, merge_ratio=merge_ratio)
    if (
        implausible and int(labels.max()) == 1 and depth < 6
        and metrics["area_mm2"] > 18.0
    ):
        count = int(round(metrics["area_mm2"] / 8.5))
        if count >= 2:
            axis = (
                1 if metrics["width_mm"] / MAX_PLAUSIBLE_GRAIN_WIDTH_MM
                >= metrics["length_mm"] / MAX_PLAUSIBLE_GRAIN_LENGTH_MM else 0
            )
            labels = _strip_split(mask, scale_x, scale_y, count, axis)
    if depth >= 3:
        return labels
    out = np.zeros_like(labels)
    next_label = 1
    for label, sl in enumerate(scipy.ndimage.find_objects(labels), 1):
        if sl is None:
            continue
        region = np.where(labels[sl] == label, 255, 0).astype(np.uint8)
        region_metrics = _region_metrics(region, scale_x, scale_y)
        if _is_implausible_single(region_metrics):
            sub_labels = _split_mask_recursive(
                region, scale_x, scale_y, min_area_mm2, depth + 1,
                cluster_seed_spacing_mm, region_metrics,
            )
            for sub_label in range(1, int(sub_labels.max()) + 1):
                out_sl = out[sl]
                out_sl[sub_labels == sub_label] = next_label
                next_label += 1
        else:
            out_sl = out[sl]
            out_sl[labels[sl] == label] = next_label
            next_label += 1
    return out

def _relabel_connected(labels: np.ndarray) -> np.ndarray:
    """Split each label into its connected components (fragments kept)."""
    if int(labels.max()) == 0:
        return labels
    structure = np.ones((3, 3), dtype=int)
    comp, comp_count = scipy.ndimage.label(labels > 0, structure=structure)
    # A connected foreground component may span several region labels;
    # the pair (region, component) identifies each connected fragment.
    key = labels.astype(np.int64) * (comp_count + 1) + comp
    key[labels == 0] = 0
    _, inverse = np.unique(key, return_inverse=True)
    return inverse.reshape(labels.shape).astype(np.int32)


def _neighbour_borders(labels: np.ndarray, label: int) -> dict[int, int]:
    """Shared-border pixel counts between `label` and neighbouring labels."""
    borders: dict[int, int] = {}
    for a, b in ((labels[:, :-1], labels[:, 1:]), (labels[:-1, :], labels[1:, :])):
        for x, y in ((a, b), (b, a)):
            mask = (x == label) & (y > 0) & (y != label)
            if mask.any():
                values, counts = np.unique(y[mask], return_counts=True)
                for value, count in zip(values.tolist(), counts.tolist()):
                    borders[int(value)] = borders.get(int(value), 0) + int(count)
    return borders


def _all_borders(labels: np.ndarray) -> dict[tuple[int, int], int]:
    """Shared-border counts for every adjacent label pair."""
    borders: dict[tuple[int, int], int] = {}
    max_label = int(labels.max())
    for a, b in ((labels[:, :-1], labels[:, 1:]), (labels[:-1, :], labels[1:, :])):
        mask = (a > 0) & (b > 0) & (a != b)
        if not mask.any():
            continue
        lo = np.minimum(a, b)[mask].astype(np.int64)
        hi = np.maximum(a, b)[mask].astype(np.int64)
        keys, counts = np.unique(lo * (max_label + 1) + hi, return_counts=True)
        for key, count in zip(keys.tolist(), counts.tolist()):
            pair = (key // (max_label + 1), key % (max_label + 1))
            borders[pair] = borders.get(pair, 0) + int(count)
    return borders


def _compact_labels(labels: np.ndarray) -> np.ndarray:
    uniq = np.unique(labels)
    lut = np.zeros(int(labels.max()) + 1, dtype=np.int32)
    for new_label, old_label in enumerate(uniq[uniq > 0], 1):
        lut[old_label] = new_label
    return lut[labels]


def _merge_region_into(labels: np.ndarray, source: int, target: int) -> np.ndarray:
    labels = labels.copy()
    labels[labels == source] = target
    return _compact_labels(labels)


def _merge_small_regions(
    labels: np.ndarray, min_area_pixels: int
) -> tuple[np.ndarray, int]:
    """Merge sub-minimum regions into their longest-border neighbour.

    Pixels are reassigned, never deleted.  A lone small region is kept
    so validation can tally it with a reason.
    """
    merges = 0
    while int(labels.max()) > 1:
        areas = np.bincount(labels.ravel(), minlength=int(labels.max()) + 1)
        small = [i for i in range(1, len(areas)) if areas[i] < min_area_pixels]
        if not small:
            break
        borders = _all_borders(labels)
        adjacency: dict[int, dict[int, int]] = {}
        for (a, b), count in borders.items():
            adjacency.setdefault(a, {})[b] = count
            adjacency.setdefault(b, {})[a] = count
        small_set = set(small)
        # Merge every small region that has a non-small neighbour in one
        # pass; fall back to the smallest region otherwise.
        mapping: dict[int, int] = {}
        for source in small:
            neighbours = adjacency.get(source, {})
            big = {k: v for k, v in neighbours.items() if k not in small_set}
            if big:
                mapping[source] = max(big, key=lambda k: big[k])
        if not mapping:
            source = min(small, key=lambda i: areas[i])
            neighbours = adjacency.get(source, {})
            if neighbours:
                target = max(neighbours, key=lambda k: neighbours[k])
            else:
                ys, xs = np.nonzero(labels == source)
                center = np.array([xs.mean(), ys.mean()])
                target, best = None, None
                for label in range(1, len(areas)):
                    if label == source:
                        continue
                    ys, xs = np.nonzero(labels == label)
                    dist = float(np.hypot(xs.mean() - center[0], ys.mean() - center[1]))
                    if best is None or dist < best:
                        target, best = label, dist
            mapping = {source: target}
        lut = np.arange(int(labels.max()) + 1, dtype=np.int32)
        for source, target in mapping.items():
            lut[source] = target
        labels = _compact_labels(lut[labels])
        merges += len(mapping)
    return labels, merges



def _merge_fragments(
    labels: np.ndarray, scale_x: float, scale_y: float
) -> tuple[np.ndarray, int]:
    """Merge adjacent fragments that jointly form one plausible grain.

    Dense-cluster assignment can cut one long grain into two shorter,
    wider-looking segments (real-photo failure: median L/B 2.7 vs true
    4.47, count inflated).  A pair merges only when the union is a
    plausible single grain (area/length/width within the generous
    MAX_PLAUSIBLE_* limits, L/B at least 3.0) AND the union is more
    grain-like than either part (higher L/B than the worse part by a
    margin, longer than both parts).  Parallel pairs fail the width
    gate, end-to-end pairs fail the length gate, crossing pairs fail
    the L/B gate, so genuine neighbours are not merged.  Best-scoring
    pair first; repeats until no pair qualifies.
    """
    merges = 0
    # Metric cache persists across merges: only the merged-into label
    # changes pixel set, so only its entry is invalidated.  Labels are
    # not renumbered until the end (sparse labels are fine for
    # borders/slices), which keeps cache keys stable.
    metrics: dict[int, dict] = {}
    union_metrics: dict[tuple[int, int], dict] = {}
    # Borders/slices are maintained incrementally across merges
    # instead of rescanning the whole component crop each time.
    borders = _all_borders(labels)
    slices = list(scipy.ndimage.find_objects(labels))
    while borders:

        def region_metrics(label: int) -> dict:
            if label not in metrics:
                sl = slices[label - 1]
                region = np.where(labels[sl] == label, 255, 0).astype(np.uint8)
                metrics[label] = _region_metrics(
                    region, scale_x, scale_y, need_solidity=True)
            return metrics[label]

        best = None  # (score, a, b)
        for (a, b), border in borders.items():
            ma, mb = region_metrics(a), region_metrics(b)
            # Fragments of one grain share a substantial cut border.
            if border * min(scale_x, scale_y) < 0.35:
                continue
            if ma["area_mm2"] + mb["area_mm2"] > MAX_PLAUSIBLE_GRAIN_AREA_MM2 * 1.20:
                continue
            lb_a = ma["length_mm"] / max(ma["width_mm"], 1e-6)
            lb_b = mb["length_mm"] / max(mb["width_mm"], 1e-6)
            # At least one part must look like a fragment (short/low L/B);
            # two already-grain-like neighbours stay separate.
            if min(lb_a, lb_b) >= 3.8 and min(ma["length_mm"], mb["length_mm"]) >= 5.0:
                continue
            sl_a, sl_b = slices[a - 1], slices[b - 1]
            y0 = min(sl_a[0].start, sl_b[0].start); y1 = max(sl_a[0].stop, sl_b[0].stop)
            x0 = min(sl_a[1].start, sl_b[1].start); x1 = max(sl_a[1].stop, sl_b[1].stop)
            pair = (a, b) if a < b else (b, a)
            mu = union_metrics.get(pair)
            if mu is None:
                union = np.where(
                    (labels[y0:y1, x0:x1] == a)
                    | (labels[y0:y1, x0:x1] == b),
                    255, 0,
                ).astype(np.uint8)
                mu = _region_metrics(
                    union, scale_x, scale_y, need_solidity=True)
                union_metrics[pair] = mu
            if mu["length_mm"] > MAX_PLAUSIBLE_GRAIN_LENGTH_MM + 1.0:
                continue
            if mu["width_mm"] > MAX_PLAUSIBLE_GRAIN_WIDTH_MM + 0.15:
                continue
            lb_u = mu["length_mm"] / max(mu["width_mm"], 1e-6)
            if lb_u < 2.9 or lb_u < min(lb_a, lb_b) + 0.60:
                continue
            if mu["length_mm"] < max(ma["length_mm"], mb["length_mm"]) * 1.08:
                continue
            if mu["solidity"] < 0.60:
                continue
            score = lb_u - min(lb_a, lb_b)
            if best is None or score > best[0]:
                best = (score, a, b)
        if best is None:
            break
        _, a, b = best
        labels = labels.copy()
        labels[labels == b] = a
        metrics.pop(a, None)
        metrics.pop(b, None)
        union_metrics = {
            pair: mu for pair, mu in union_metrics.items()
            if a not in pair and b not in pair
        }
        sl_a, sl_b = slices[a - 1], slices[b - 1]
        slices[a - 1] = (
            slice(min(sl_a[0].start, sl_b[0].start),
                  max(sl_a[0].stop, sl_b[0].stop)),
            slice(min(sl_a[1].start, sl_b[1].start),
                  max(sl_a[1].stop, sl_b[1].stop)),
        )
        slices[b - 1] = None
        new_borders: dict[tuple[int, int], int] = {}
        for (x, y), count in borders.items():
            if x == b:
                x = a
            if y == b:
                y = a
            if x == y:
                continue
            pair = (x, y) if x < y else (y, x)
            new_borders[pair] = new_borders.get(pair, 0) + count
        borders = new_borders
        merges += 1
        if merges > 2000:
            break
    return _compact_labels(labels), merges


def _split_touching_grains(
    image_bgr: np.ndarray,
    foreground: np.ndarray,
    seed_spacing: int | None = None,
    min_distance: float = 3.0,
    min_area: int | None = None,
    return_rejections: bool = False,
    mm_per_pixel: float | tuple[float, float] | None = None,
) -> list[np.ndarray] | tuple[list[np.ndarray], int]:
    """Split touching foreground grains (P1 basin-merge splitter).

    Kept for backward compatibility.  `seed_spacing` / `min_distance`
    are deprecated pixel parameters and are ignored: parameters now
    derive from `mm_per_pixel` (fallback DEFAULT_FALLBACK_SCALE).
    Returns contours covering every foreground pixel of every component
    large enough to keep; the optional second value counts small regions
    merged into neighbours (pixels reassigned, not dropped).
    """
    scale_x, scale_y, _, _ = _resolve_scale(mm_per_pixel)
    if min_area is None:
        min_area = MIN_GRAIN_AREA
    min_area_mm2 = min_area * scale_x * scale_y
    contours: list[np.ndarray] = []
    merged_small = 0
    count, comp_labels, stats, _ = cv2.connectedComponentsWithStats(
        (foreground > 0).astype(np.uint8), connectivity=8
    )
    for component in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[component])
        comp = np.where(comp_labels[y:y + h, x:x + w] == component, 255, 0).astype(np.uint8)
        labels = _split_mask_recursive(comp, scale_x, scale_y, min_area_mm2)
        labels = _relabel_connected(labels)
        labels, merges = _merge_small_regions(labels, min_area)
        labels, _ = _merge_fragments(labels, scale_x, scale_y)
        merged_small += merges
        for label in range(1, int(labels.max()) + 1):
            region = (labels == label).astype(np.uint8) * 255
            contour = _region_contour(region, offset=(x, y))
            if contour is not None:
                contours.append(contour)
    if return_rejections:
        return contours, merged_small
    return contours


def segment_grains(
    image_bgr: np.ndarray,
    ignore_calibration_card: bool = True,
    split_touching: bool = False,
    *,
    mm_per_pixel: float | tuple[float, float] | None = None,
    min_grain_area_mm2: float | None = None,
    min_grain_width_mm: float | None = None,
    max_lb_ratio: float | None = None,
    min_solidity: float | None = None,
    return_diagnostics: bool = False,
    tray_mode: str | None = "auto",
) -> list[np.ndarray] | tuple[list[np.ndarray], dict]:
    """Find grain contours, ordered from left to right.

    Border policy: components touching an image edge (or the ignored
    calibration-card boundary) are partial grains; they are excluded
    and tallied as "border_partial" instead of counted or dropped
    silently.  This applies identically to blue/dark trays and to
    split/no-split modes.
    """
    if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("image_bgr must be a three-channel BGR image")

    height, width = image_bgr.shape[:2]
    card_start = min(CARD_IGNORE_X, width) if ignore_calibration_card else width
    scale_x, scale_y, mean_scale, is_calibrated = _resolve_scale(mm_per_pixel)

    # Normalize thresholds at the boundary
    if min_grain_area_mm2 is not None and (min_grain_area_mm2 <= 0 or not np.isfinite(min_grain_area_mm2)):
        min_grain_area_mm2 = MIN_GRAIN_AREA_MM2
    effective_min_mm2 = min_grain_area_mm2 if min_grain_area_mm2 is not None else MIN_GRAIN_AREA_MM2
    if min_grain_width_mm is not None and (min_grain_width_mm < 0 or not np.isfinite(min_grain_width_mm)):
        min_grain_width_mm = MIN_GRAIN_WIDTH_MM
    effective_min_w_mm = min_grain_width_mm if (min_grain_width_mm is not None and min_grain_width_mm > 0) else MIN_GRAIN_WIDTH_MM
    if max_lb_ratio is not None and (max_lb_ratio <= 0 or not np.isfinite(max_lb_ratio)):
        max_lb_ratio = MAX_PLAUSIBLE_LB_RATIO
    effective_max_lb = max_lb_ratio if (max_lb_ratio is not None and max_lb_ratio > 0) else MAX_PLAUSIBLE_LB_RATIO
    if min_solidity is not None and (min_solidity < 0 or not np.isfinite(min_solidity)):
        min_solidity = MIN_CONTOUR_SOLIDITY
    effective_min_solidity = min_solidity if min_solidity is not None else MIN_CONTOUR_SOLIDITY

    min_area_pixels, _ = calculate_min_pixel_area(
        mm_per_pixel, effective_min_mm2, image_shape=(height, width)
    )

    # --- Foreground mask (blue tray vs dark tray), card cropped for both ---
    # Explicit tray_mode wins over the whole-image median heuristic, which
    # a dense grain frame can flip.
    is_blue_tray, tray_mode_norm, tray_mode_source = _resolve_tray(
        image_bgr, tray_mode
    )
    if is_blue_tray:
        b, _, r = cv2.split(image_bgr)
        diff = b.astype(np.int16) - r.astype(np.int16)
        bg_diff = float(np.median(diff))
        mask = (diff < (bg_diff - 34.5)).astype(np.uint8) * 255
    else:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        blur_x = _kernel_size(BLUR_DIAMETER_MM, scale_x)
        blur_y = _kernel_size(BLUR_DIAMETER_MM, scale_y)
        blurred = (
            cv2.GaussianBlur(gray, (blur_x, blur_y), 0)
            if blur_x > 1 or blur_y > 1 else gray
        )
        # Local-background (top-hat) estimate from the exact AgriVisio.zip
        # version: suppress uneven tray glare / blank-area reflections
        # without affecting grains.
        small_w = max(16, width // 4)
        small_h = max(16, height // 4)
        gray_small = cv2.resize(blurred, (small_w, small_h), interpolation=cv2.INTER_AREA)
        bg_k = max(15, (min(small_w, small_h) // 5) | 1)
        bg_small = cv2.morphologyEx(
            gray_small,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bg_k, bg_k)),
        )
        local_bg = cv2.resize(bg_small, (width, height), interpolation=cv2.INTER_LINEAR)
        tophat = cv2.subtract(blurred, local_bg)

        otsu_threshold, _ = cv2.threshold(
            blurred[:, :card_start], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        _, left_mask = cv2.threshold(
            blurred[:, :card_start],
            max(otsu_threshold, MIN_THRESHOLD_BRIGHTNESS),
            255,
            cv2.THRESH_BINARY,
        )
        mask = np.zeros((height, width), dtype=np.uint8)
        mask[:, :card_start] = left_mask
        # Reject dim blank-area specular glare that lacks sharp local
        # contrast above the tray (exact-version behaviour, preserved).
        mask[(tophat < 18) & (blurred < max(otsu_threshold, MIN_THRESHOLD_BRIGHTNESS) + 25)] = 0
        if split_touching:
            # Strong-evidence glare removal only (see GLARE_* constants);
            # closing + hole-fill below repairs any band it cuts.
            b, _, r = cv2.split(image_bgr)
            tray_glare = (
                (b.astype(np.int16) - r.astype(np.int16) > GLARE_MIN_BLUE_EXCESS)
                & (r < GLARE_MAX_RED)
            )
            mask[tray_glare] = 0
    if card_start < width:
        mask[:, card_start:] = 0
    foreground = _prepare_foreground(mask, scale_x, scale_y)
    if card_start < width:
        foreground[:, card_start:] = 0

    # Adaptive cluster seed spacing: long-grain varieties (e.g. 1509
    # basmati, ~8.5 mm) get multiple cluster seeds per grain at the
    # default 2.1 mm spacing and are cut into segments.  Estimate the
    # batch's grain length from isolated plausible-single components
    # and scale the spacing with it; fall back to the default when
    # there are too few isolated grains to estimate from (dense
    # synthetic scenes keep the tuned default).
    cluster_seed_spacing_mm = CLUSTER_SEED_SPACING_MM
    estimated_grain_length_mm = None
    if split_touching:
        _n, _lab, _stats, _ = cv2.connectedComponentsWithStats(
            (foreground > 0).astype(np.uint8), connectivity=8
        )
        single_lengths = []
        for _comp in range(1, _n):
            _x, _y, _w, _h, _area = (int(v) for v in _stats[_comp])
            if _area < min_area_pixels:
                continue
            _mask = np.where(
                _lab[_y:_y + _h, _x:_x + _w] == _comp, 255, 0
            ).astype(np.uint8)
            _m = _region_metrics(_mask, scale_x, scale_y, need_solidity=True)
            if (
                4.0 <= _m["area_mm2"] <= MAX_PLAUSIBLE_GRAIN_AREA_MM2 * 1.25
                and 4.0 <= _m["length_mm"] <= 11.0
                and 1.0 <= _m["width_mm"] <= 2.8
                and _m["length_mm"] / max(_m["width_mm"], 1e-6) >= 2.5
                and _m["solidity"] >= 0.75
            ):
                single_lengths.append(_m["length_mm"])
        if len(single_lengths) >= 25:
            estimated_grain_length_mm = float(np.median(single_lengths))
            cluster_seed_spacing_mm = float(
                min(4.0, max(CLUSTER_SEED_SPACING_MM,
                             0.50 * estimated_grain_length_mm))
            )

    # --- Per-component splitting with full accounting ---
    breakdown: dict[str, int] = {}
    contours: list[np.ndarray] = []
    border_partial = 0
    assigned_pixels = 0
    prefilter_min_area = max(1, int(min_area_pixels * 0.70))
    comp_count, comp_labels, stats, _ = cv2.connectedComponentsWithStats(
        (foreground > 0).astype(np.uint8), connectivity=8
    )
    for component in range(1, comp_count):
        x, y, w, h, area = (int(v) for v in stats[component])
        if area < prefilter_min_area:
            breakdown["below_min_pixel_area_or_card"] = (
                breakdown.get("below_min_pixel_area_or_card", 0) + 1
            )
            continue
        comp = np.where(
            comp_labels[y:y + h, x:x + w] == component, 255, 0
        ).astype(np.uint8)
        assigned_pixels += int(cv2.countNonZero(comp))
        if split_touching:
            labels = _split_mask_recursive(comp, scale_x, scale_y, effective_min_mm2, cluster_seed_spacing_mm=cluster_seed_spacing_mm)
            labels = _relabel_connected(labels)
        else:
            labels = (comp > 0).astype(np.int32)

        # Border policy at region level: a partial grain touching an
        # image edge (or the ignored card boundary) is excluded and
        # tallied; interior regions of a border-touching cluster are
        # still counted.
        slices = scipy.ndimage.find_objects(labels)
        border_labels = []
        for label, sl in enumerate(slices, 1):
            if sl is None:
                continue
            gx0, gx1 = x + sl[1].start, x + sl[1].stop - 1
            gy0, gy1 = y + sl[0].start, y + sl[0].stop - 1
            if (
                gx0 == 0 or gy0 == 0 or gx1 >= width - 1 or gy1 >= height - 1
                or (ignore_calibration_card and card_start < width
                    and gx1 >= card_start - 1)
            ):
                border_labels.append(label)
        if border_labels:
            border_partial += len(border_labels)
            breakdown["border_partial"] = (
                breakdown.get("border_partial", 0) + len(border_labels)
            )
            labels = np.where(np.isin(labels, border_labels), 0, labels)
            labels = _compact_labels(labels.astype(np.int32))
            if int(labels.max()) == 0:
                continue
        if split_touching:
            labels, _ = _merge_small_regions(labels, min_area_pixels)
            labels, _ = _merge_fragments(labels, scale_x, scale_y)

        # Merge-back: an invalid small region joins its best neighbour
        # when the union is still plausible as one grain, instead of
        # being deleted and shrinking the neighbour.
        while int(labels.max()) > 1:
            counts = np.bincount(labels.ravel(), minlength=int(labels.max()) + 1)
            areas = {label: int(counts[label]) for label in range(1, len(counts))}
            median_area = float(np.median(list(areas.values())))
            merged_any = False
            for label in sorted(areas, key=lambda item: areas[item]):
                if areas[label] > 0.6 * median_area:
                    continue
                region = (labels == label).astype(np.uint8) * 255
                contour = _region_contour(region, offset=(x, y))
                if contour is None:
                    continue
                valid, reason, _ = validate_grain_contour(
                    contour, mm_per_pixel=mm_per_pixel,
                    min_grain_area_mm2=effective_min_mm2,
                    min_grain_width_mm=effective_min_w_mm,
                    max_lb_ratio=effective_max_lb,
                    min_solidity=effective_min_solidity,
                    is_blue_tray=is_blue_tray,
                )
                if valid or reason not in (
                    "below_min_area", "too_thin", "low_solidity", "near_zero_width",
                ):
                    continue
                borders = _neighbour_borders(labels, label)
                if not borders:
                    continue
                target = max(borders, key=lambda item: borders[item])
                union = np.where(
                    (labels == label) | (labels == target), 255, 0
                ).astype(np.uint8)
                if _is_implausible_single(_region_metrics(union, scale_x, scale_y)):
                    continue
                labels = _merge_region_into(labels, label, target)
                merged_any = True
                break
            if not merged_any:
                break

        for label, sl in enumerate(scipy.ndimage.find_objects(labels), 1):
            if sl is None:
                continue
            region = np.where(labels[sl] == label, 255, 0).astype(np.uint8)
            if cv2.countNonZero(region) == 0:
                continue
            contour = _region_contour(
                region, offset=(x + sl[1].start, y + sl[0].start)
            )
            if contour is None:
                breakdown["degenerate_contour"] = (
                    breakdown.get("degenerate_contour", 0) + 1
                )
                continue
            valid, reason, _ = validate_grain_contour(
                contour, mm_per_pixel=mm_per_pixel,
                min_grain_area_mm2=effective_min_mm2,
                min_grain_width_mm=effective_min_w_mm,
                max_lb_ratio=effective_max_lb,
                min_solidity=effective_min_solidity,
                is_blue_tray=is_blue_tray,
            )
            if valid:
                contours.append(contour)
            else:
                breakdown[reason] = breakdown.get(reason, 0) + 1

    sorted_contours = sorted(
        contours, key=lambda contour: cv2.minAreaRect(contour)[0][0]
    )
    if return_diagnostics:
        diag = {
            "min_grain_area_mm2": effective_min_mm2,
            "effective_min_pixel_area": min_area_pixels,
            "watershed_min_pixel_area": min_area_pixels,
            "mm_per_pixel": mm_per_pixel,
            "is_calibrated": is_calibrated,
            "contours_rejected": int(sum(breakdown.values())),
            "contours_retained": len(sorted_contours),
            "rejection_breakdown": breakdown,
            "border_partial_count": border_partial,
            "components_total": int(comp_count - 1),
            "foreground_pixels": int(cv2.countNonZero(foreground)),
            "assigned_pixels": int(assigned_pixels),
            "is_blue_tray": bool(is_blue_tray),
            "tray_mode": tray_mode_norm,
            "tray_mode_source": tray_mode_source,
            "cluster_seed_spacing_mm": cluster_seed_spacing_mm,
            "estimated_grain_length_mm": estimated_grain_length_mm,
        }
        return sorted_contours, diag
    return sorted_contours

def measure_grain(
    contour: np.ndarray,
    image: np.ndarray,
    mm_per_pixel: float | tuple[float, float] | None,
    tray_mode: str | None = "auto",
) -> dict:
    """Measure one contour and return dimensions, colour, and shape features.

    ``mm_per_pixel=None`` measures estimated mm at assumed 0.12 mm/px.
    Single-grain chalk uses within-grain contrast (chalk_basis says so);
    batch analysis uses the batch cream reference instead.
    """
    is_blue_tray, _, _ = _resolve_tray(image, tray_mode)
    measurement, _ = _measure_grain_details(
        contour, image, mm_per_pixel, is_blue_tray=is_blue_tray
    )
    return measurement


@lru_cache(maxsize=1)
def _load_model() -> dict:
    """Load and cache the trained classifier once per process after strict integrity verification.

    Never falls back to an unvalidated hidden classifier. Fails closed if the artifact
    is missing, corrupted, or fails checksum verification.
    """
    manifest = verify_model_integrity(MODEL_PATH, MANIFEST_PATH)
    try:
        bundle = joblib.load(MODEL_PATH)
    except Exception as exc:
        raise ModelIntegrityError(f"Failed to deserialize verified classifier artifact {MODEL_PATH}: {exc}")

    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ModelIntegrityError(f"Classifier bundle at {MODEL_PATH} is malformed or invalid.")

    if bundle.get("feature_names") != list(FEATURE_NAMES):
        raise ValueError(f"Classifier features do not match expected schema: {FEATURE_NAMES}")

    model = bundle["model"]
    if not hasattr(model, "feature_importances_"):
        raise ModelIntegrityError(f"Model object in {MODEL_PATH} lacks feature_importances_.")
    if hasattr(model, "n_jobs"):
        model.n_jobs = 1  # Force single-process inference on desktop to prevent loky multiprocessing deadlocks

    importance_order = np.argsort(model.feature_importances_)[::-1][:2]
    bundle["top_features"] = [
        FEATURE_LABELS[FEATURE_NAMES[index]] for index in importance_order
    ]
    bundle["manifest"] = manifest
    return bundle


def _reason(
    label: str,
    measurement: dict,
    batch_median: float,
    model=None,
    important_features: list[str] | None = None,
) -> str:
    if measurement.get("measurement_basis") == "estimated_uncalibrated":
        ratio = measurement["length_mm"] / batch_median * 100 if batch_median else 0.0
        return (
            f"{label.capitalize()}: estimated length "
            f"~{measurement['length_mm']:.1f} mm is {ratio:.0f}% of batch "
            f"median ~{batch_median:.1f} mm. Uncalibrated image: "
            "millimetres are estimates at an assumed scale of "
            "0.12 mm/px; calibrate with a physical reference or verified "
            "scanner DPI for accurate mm."
        )
    ratio = measurement["length_mm"] / batch_median * 100 if batch_median else 0.0
    if important_features is None:
        if model is not None and hasattr(model, "feature_importances_"):
            importance_order = np.argsort(model.feature_importances_)[::-1][:2]
            important_features = [
                FEATURE_LABELS[FEATURE_NAMES[index]] for index in importance_order
            ]
        else:
            important_features = ["grain length", "grain width"]
    return (
        f"{label.capitalize()}: length {measurement['length_mm']:.1f} mm is "
        f"{ratio:.0f}% of batch median {batch_median:.1f} mm; key model "
        f"signals: {important_features[0]} and {important_features[1]}."
    )


def _analyze_image(
    image_path: str,
    mm_per_pixel: float | tuple[float, float] | None,
    output_dir: str,
    ignore_calibration_card: bool,
    split_touching: bool,
    min_grain_area_mm2: float | None = None,
    min_grain_width_mm: float | None = None,
    max_lb_ratio: float | None = None,
    min_solidity: float | None = None,
    tray_mode: str | None = "auto",
    expected_length_mm: float | None = None,
) -> dict:
    """Segment, measure, classify, and annotate grains in an image.

    ``mm_per_pixel=None`` means uncalibrated: grains are counted and
    measured in estimated millimetres at the assumed scale
    DEFAULT_FALLBACK_SCALE (0.12 mm/px), labelled by scale-invariant
    rules, and the classifier model is never loaded (its mm features
    would be wrong-scale).
    """
    tray_mode = validate_tray_mode(tray_mode)
    expected_length_mm = validate_expected_length_mm(expected_length_mm)
    is_calibrated = mm_per_pixel is not None
    if is_calibrated:
        # Normalise to a validated (scale_x, scale_y) pair; a scalar stays
        # scalar-shaped for diagnostics by collapsing equal components.
        scale_x, scale_y = validate_scale(mm_per_pixel)  # type: ignore[arg-type]
        mm_per_pixel = scale_x if scale_x == scale_y else (scale_x, scale_y)
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not read grain image: {image_path}")

    # Resolve normalized thresholds upfront once for both segmentation and classification
    effective_min_mm2 = (
        min_grain_area_mm2
        if (min_grain_area_mm2 is not None and min_grain_area_mm2 > 0 and np.isfinite(min_grain_area_mm2))
        else MIN_GRAIN_AREA_MM2
    )
    effective_min_w = (
        min_grain_width_mm
        if (min_grain_width_mm is not None and min_grain_width_mm > 0 and np.isfinite(min_grain_width_mm))
        else MIN_GRAIN_WIDTH_MM
    )
    effective_max_lb = (
        max_lb_ratio
        if (max_lb_ratio is not None and max_lb_ratio > 0 and np.isfinite(max_lb_ratio))
        else MAX_PLAUSIBLE_LB_RATIO
    )
    effective_min_solidity = (
        min_solidity
        if (min_solidity is not None and min_solidity >= 0 and np.isfinite(min_solidity))
        else MIN_CONTOUR_SOLIDITY
    )

    contours, diag = segment_grains(
        image,
        mm_per_pixel=mm_per_pixel,
        min_grain_area_mm2=effective_min_mm2,
        min_grain_width_mm=effective_min_w,
        max_lb_ratio=effective_max_lb,
        min_solidity=effective_min_solidity,
        ignore_calibration_card=ignore_calibration_card,
        split_touching=split_touching,
        return_diagnostics=True,
        tray_mode=tray_mode,
    )
    LOGGER.info(
        "Grain segmentation diagnostics: %d retained, %d rejected (effective_min_pixels=%d, %.2f mm², breakdown=%s)",
        diag["contours_retained"],
        diag["contours_rejected"],
        diag["effective_min_pixel_area"],
        diag["min_grain_area_mm2"],
        diag.get("rejection_breakdown", {}),
    )
    is_blue_tray = bool(diag["is_blue_tray"])

    # Two-pass: batch cream reference first, then per-grain chalk.
    raw_details, chalk_basis = _measure_batch_details(
        contours, image, mm_per_pixel, is_blue_tray=is_blue_tray
    )

    # Use contour validator physical-limit decision with unrounded measurements,
    # ensuring grains admitted by contour validation are not rejected due to rounded values
    details = [
        (m, s)
        for m, s, c in raw_details
        if validate_grain_contour(
            c,
            mm_per_pixel=mm_per_pixel,
            min_grain_area_mm2=effective_min_mm2,
            min_grain_width_mm=effective_min_w,
            max_lb_ratio=effective_max_lb,
            min_solidity=effective_min_solidity,
            is_blue_tray=is_blue_tray,
        )[0]
    ]
    # Batch median in mm (estimated mm when uncalibrated); the broken
    # rule (75% of median) is scale-invariant either way.
    lengths = [measurement["length_mm"] for measurement, _ in details]
    batch_median = float(np.median(lengths)) if lengths else 0.0
    annotated = image.copy()
    grains = []

    if details:
        if is_calibrated:
            bundle = _load_model()
            model = bundle["model"]
            top_features = bundle.get("top_features")
            features = [
                feature_vector(measurement, saturation)
                for measurement, saturation in details
            ]
            probabilities = model.predict_proba(features)
            classes = list(model.classes_)
        else:
            # Assumed scale -> wrong-scale mm features -> classifier must not run.
            model = None
            top_features = None
            probabilities = [None] * len(details)
            classes = []
        for grain_id, ((measurement, grain_sat), row_probabilities) in enumerate(
            zip(details, probabilities), start=1
        ):
            # Broken threshold matches 75% whole-grain agronomic standard.
            # A supplied expected whole-grain length (variety reference)
            # wins over the batch median, which a mostly-broken batch
            # would drag down.  The 2.50 mm floor only applies to the
            # median-based calibrated rule.  Uncalibrated batches keep the
            # median rule (expected mm is not comparable at assumed scale).
            if is_calibrated and expected_length_mm is not None:
                broken_threshold = 0.75 * expected_length_mm
            elif is_calibrated:
                broken_threshold = max(2.50, batch_median * 0.75) if batch_median else 5.50
            else:
                broken_threshold = batch_median * 0.75
            # Chalky threshold matches IRRI/USDA standard (>= 20% chalkiness)
            chalk_threshold = 0.20
            discolor_threshold = 155.0
            mean_intensity = float(np.mean(measurement["mean_rgb"]))
            mean_r, mean_g, mean_b = measurement["mean_rgb"]

            # Multi-label defect flags, computed independently so
            # co-occurring defects are not hidden by the primary label.
            # Primary-label precedence below is unchanged:
            # discolored > chalky > broken > good.
            ml_label = None
            ml_conf = 0.0
            if is_calibrated and not is_blue_tray:
                best_index = int(np.argmax(row_probabilities))
                ml_label = str(classes[best_index])
                ml_conf = float(row_probabilities[best_index])
            physically_discolored = (
                (mean_intensity < 155.0)
                or (mean_r > mean_b + 50 and mean_g < 190)
                or (grain_sat > 58.0 and mean_r > mean_b + 38)
            )
            if is_blue_tray:
                discolored_flag = (
                    mean_intensity < discolor_threshold
                    or (mean_r > mean_b + 40)
                )
            elif ml_label is not None:
                discolored_flag = physically_discolored or (
                    ml_label == "discolored"
                    and (mean_intensity < 170.0 or mean_r > mean_b + 45 or grain_sat > 52.0)
                )
            else:
                discolored_flag = physically_discolored
            length_for_broken = measurement["length_mm"]
            flags = {
                "chalky": bool(
                    measurement["chalk_fraction"] >= chalk_threshold
                ),
                "broken": bool(length_for_broken < broken_threshold),
                "discolored": bool(discolored_flag),
            }

            if not is_calibrated:
                # Scale-invariant rules only; confidence capped because
                # mm size is estimated and the classifier is not run.
                if flags["discolored"]:
                    label = "discolored"
                    confidence = 0.80
                    reason_text = _reason(label, measurement, batch_median)
                elif measurement["chalk_fraction"] >= chalk_threshold:
                    label = "chalky"
                    confidence = 0.80
                    reason_text = (
                        f"Chalky kernel ({measurement['chalk_fraction']*100:.1f}% >= "
                        f"{chalk_threshold*100:.0f}% chalkiness). "
                        + _reason(label, measurement, batch_median)
                    )
                elif measurement["length_mm"] < broken_threshold:
                    label = "broken"
                    confidence = 0.80
                    reason_text = (
                        f"Broken grain estimated length "
                        f"~{measurement['length_mm']:.2f} mm "
                        f"(< 75% of batch median ~{batch_median:.2f} mm). "
                        + _reason(label, measurement, batch_median)
                    )
                else:
                    label = "good"
                    confidence = 0.78
                    reason_text = _reason(label, measurement, batch_median)
            elif is_blue_tray:
                if flags["discolored"]:
                    label = "discolored"
                    confidence = 0.92
                    reason_text = (
                        f"Discolored / damaged kernel (mean RGB {mean_intensity:.1f} < {discolor_threshold} or yellow/brown stain)."
                    )
                elif measurement["chalk_fraction"] >= chalk_threshold:
                    label = "chalky"
                    confidence = 0.94
                    reason_text = (
                        f"Chalky kernel ({measurement['chalk_fraction']*100:.1f}% >= {chalk_threshold*100:.0f}% chalkiness)."
                    )
                elif measurement["length_mm"] < broken_threshold:
                    label = "broken"
                    confidence = 0.95
                    reason_text = (
                        f"Broken grain length {measurement['length_mm']:.2f} mm (< {broken_threshold:.2f} mm)."
                    )
                else:
                    label = "good"
                    confidence = 0.96
                    reason_text = (
                        f"Whole grain with normal translucency and length {measurement['length_mm']:.2f} mm."
                    )
            else:
                # Adhere strictly to agronomic grading standards (IRRI / USDA / ISO 7301):
                # 1. Discoloration / microbial stain (guard healthy
                # warm-cream grains from white-balance false positives;
                # preserved from the exact AgriVisio.zip version)
                if flags["discolored"]:
                    label = "discolored"
                    confidence = ml_conf if ml_label == "discolored" else 0.91
                    reason_text = _reason(
                        label, measurement, batch_median, model, top_features
                    )
                # 2. Chalky kernel standard: >= 20% chalkiness
                elif measurement["chalk_fraction"] >= chalk_threshold:
                    label = "chalky"
                    confidence = max(
                        ml_conf,
                        min(0.98, 0.85 + float(measurement["chalk_fraction"]) * 0.15),
                    )
                    reason_text = (
                        f"Chalky kernel ({measurement['chalk_fraction']*100:.1f}% >= {chalk_threshold*100:.0f}% chalkiness threshold)."
                    )
                # 3. Broken grain: length < 75% of batch median or model prediction
                elif measurement["length_mm"] < broken_threshold or ml_label == "broken":
                    label = "broken"
                    confidence = ml_conf if ml_label == "broken" else 0.95
                    reason_text = (
                        f"Broken grain length {measurement['length_mm']:.2f} mm (< {broken_threshold:.2f} mm)."
                    )
                # 4. Sound whole grain
                else:
                    label = "good"
                    confidence = ml_conf if ml_label == "good" else 0.94
                    reason_text = _reason(
                        "good", measurement, batch_median, model, top_features
                    )

            # Slender aspect-ratio handling (Step 3 & Step 4)
            if measurement["lb_ratio"] > HIGH_ASPECT_RATIO_FLAG_THRESHOLD:
                if measurement["lb_ratio"] > 6.0:
                    confidence = min(confidence, 0.58)
                reason_text += (
                    f" Note: highly slender grain (L/B {measurement['lb_ratio']:.2f} > {HIGH_ASPECT_RATIO_FLAG_THRESHOLD})."
                )

            grain = {
                "id": grain_id,
                **measurement,
                "label": label,
                "flags": flags,
                "confidence": round(confidence, 4),
                "low_confidence": confidence < LOW_CONFIDENCE_THRESHOLD,
                "reason": reason_text,
            }
            grains.append(grain)

            x, y, box_width, box_height = measurement["bbox"]
            color = LABEL_COLORS_BGR[label]
            cv2.rectangle(
                annotated,
                (x, y),
                (x + box_width, y + box_height),
                color,
                2,
            )
            cv2.putText(
                annotated,
                str(grain_id),
                (x, max(18, y - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    annotated_path = output_path / "annotated.jpg"
    if not cv2.imwrite(str(annotated_path), annotated):
        raise OSError(f"Could not write annotated image to {annotated_path}")
    return {
        "annotated_image_path": str(annotated_path),
        "grains": grains,
        "diagnostics": diag,
        "is_blue_tray": bool(is_blue_tray),
        "tray_mode": tray_mode,
        "tray_mode_source": diag.get("tray_mode_source", "auto"),
        "chalk_basis": chalk_basis,
        "expected_length_mm": expected_length_mm,
    }


def analyze_image(
    image_path: str,
    mm_per_pixel: float | tuple[float, float] | None,
    output_dir: str,
    min_grain_area_mm2: float | None = None,
    min_grain_width_mm: float | None = None,
    max_lb_ratio: float | None = None,
    min_solidity: float | None = None,
    tray_mode: str | None = "auto",
    expected_length_mm: float | None = None,
) -> dict:
    """Analyze a simulated scene while excluding its calibration card.

    Simulated scenes have a known scale, so mm_per_pixel is required.
    """
    if mm_per_pixel is None:
        raise ValueError(
            "analyze_image requires a calibrated mm_per_pixel scale; "
            "use analyze_uploaded_image(..., None, ...) for uncalibrated "
            "estimated-mm analysis."
        )
    return _analyze_image(
        image_path,
        mm_per_pixel,
        output_dir,
        ignore_calibration_card=True,
        split_touching=False,
        min_grain_area_mm2=min_grain_area_mm2,
        min_grain_width_mm=min_grain_width_mm,
        max_lb_ratio=max_lb_ratio,
        min_solidity=min_solidity,
        tray_mode=tray_mode,
        expected_length_mm=expected_length_mm,
    )


def analyze_uploaded_image(
    image_path: str,
    mm_per_pixel: float | tuple[float, float] | None,
    output_dir: str,
    min_grain_area_mm2: float | None = None,
    min_grain_width_mm: float | None = None,
    max_lb_ratio: float | None = None,
    min_solidity: float | None = None,
    tray_mode: str | None = "auto",
    expected_length_mm: float | None = None,
) -> dict:
    """Analyze a full uploaded photo and split touching grains.

    ``mm_per_pixel=None`` means uncalibrated: millimetres are estimates
    at the assumed scale 0.12 mm/px (measurement_basis=
    "estimated_uncalibrated" on every grain).
    """
    return _analyze_image(
        image_path,
        mm_per_pixel,
        output_dir,
        ignore_calibration_card=False,
        split_touching=True,
        min_grain_area_mm2=min_grain_area_mm2,
        min_grain_width_mm=min_grain_width_mm,
        max_lb_ratio=max_lb_ratio,
        min_solidity=min_solidity,
        tray_mode=tray_mode,
        expected_length_mm=expected_length_mm,
    )


def compute_batch_summary(
    grains: list[dict],
    counts: dict[str, int] | None = None,
    percent: dict[str, float] | None = None,
    total: int | None = None,
    labels: list[str] | tuple[str, ...] = ("good", "broken", "chalky", "discolored"),
    max_plausible_lb_ratio: float = MAX_PLAUSIBLE_LB_RATIO,
    min_grain_width_mm: float = MIN_GRAIN_WIDTH_MM,
) -> dict[str, Any]:
    """
    Compute robust batch summary statistics protecting against extreme aspect ratio outliers.

    Ensures:
    - Extreme aspect-ratio outliers (lb_ratio > 8.0 or width < 0.50 mm) do not distort batch means.
    - Admitted boundary-compensated fragments (using effective width) are included in morphometrics.
    - Floating-point display rounding of L/B ratio does not discard borderline admitted grains.
    - Empty or invalid batches do not raise ZeroDivisionError or produce NaN.
    - Uncalibrated grains carry estimated mm at the assumed scale, so
      mm means are present; pixel means are reported alongside.
    """
    if counts is None:
        counts = {
            label: sum(grain.get("label") == label for grain in grains)
            for label in labels
        }
    total_grains = total if total is not None else len(grains)
    if percent is None:
        percent = {
            label: round(count / total_grains * 100, 1) if total_grains else 0.0
            for label, count in counts.items()
        }

    # Filter grain measurements for morphometrics, admitting boundary-compensated fragments
    # while excluding extreme non-grain artifacts (e.g. scratches, hairs)
    valid_grains = [
        g
        for g in grains
        if (
            g.get("length_mm") is not None
            and g.get("width_mm") is not None
            and g.get("lb_ratio") is not None
            and np.isfinite(g.get("lb_ratio", 0.0))
            and np.isfinite(g.get("length_mm", 0.0))
            and np.isfinite(g.get("width_mm", 0.0))
            and g.get("length_mm", 0.0) > 0.0
            and g.get("width_mm", 0.0) > 0.0
            and (
                g.get("effective_width_mm")
                if g.get("effective_width_mm") is not None
                else g.get("width_mm", 0.0)
            ) >= min_grain_width_mm
            and 0.5 <= g.get("unrounded_lb_ratio", g.get("lb_ratio", 0.0)) <= (max_plausible_lb_ratio + 0.005)
        )
    ]

    # Pixel morphometrics (present for calibrated and uncalibrated grains)
    valid_px_grains = [
        g
        for g in grains
        if (
            g.get("length_px") is not None
            and g.get("width_px") is not None
            and g.get("lb_ratio") is not None
            and np.isfinite(g.get("length_px", 0.0))
            and np.isfinite(g.get("width_px", 0.0))
            and np.isfinite(g.get("lb_ratio", 0.0))
            and g.get("length_px", 0.0) > 0.0
            and g.get("width_px", 0.0) > 0.0
            and 0.5 <= g.get("unrounded_lb_ratio", g.get("lb_ratio", 0.0)) <= (max_plausible_lb_ratio + 0.005)
        )
    ]

    valid_lengths = [float(g["length_mm"]) for g in valid_grains]
    valid_widths = [float(g["width_mm"]) for g in valid_grains]
    valid_lengths_px = [float(g["length_px"]) for g in valid_px_grains]
    valid_widths_px = [float(g["width_px"]) for g in valid_px_grains]
    # L/B is scale-invariant, so uncalibrated grains still contribute.
    lb_source = valid_grains if valid_grains else valid_px_grains
    valid_lb_ratios = [float(g["lb_ratio"]) for g in lb_source]

    # Calculate robust summary statistics. mm means are None when no
    # calibrated grain exists; they are never filled from a guessed scale.
    mean_length = round(float(np.mean(valid_lengths)), 2) if valid_lengths else None
    if len(valid_lengths) > 1:
        std_length = round(float(np.std(valid_lengths, ddof=0)), 2)
    elif valid_lengths:
        std_length = 0.0
    else:
        std_length = None
    mean_width = round(float(np.mean(valid_widths)), 2) if valid_widths else None
    mean_length_px = (
        round(float(np.mean(valid_lengths_px)), 2) if valid_lengths_px else None
    )
    if len(valid_lengths_px) > 1:
        std_length_px = round(float(np.std(valid_lengths_px, ddof=0)), 2)
    elif valid_lengths_px:
        std_length_px = 0.0
    else:
        std_length_px = None
    mean_width_px = (
        round(float(np.mean(valid_widths_px)), 2) if valid_widths_px else None
    )
    mean_lb = round(float(np.mean(valid_lb_ratios)), 2) if valid_lb_ratios else 0.0

    # Multi-label flag counts (a grain can count under several flags);
    # primary-label counts above are unchanged.  Older grains without
    # flags fall back to their primary label.
    flag_counts = {
        flag: sum(
            bool(grain.get("flags", {}).get(flag, grain.get("label") == flag))
            for grain in grains
        )
        for flag in ("chalky", "broken", "discolored")
    }

    confidences = [
        float(g["confidence"])
        for g in grains
        if g.get("confidence") is not None and np.isfinite(g["confidence"])
    ]
    mean_confidence = round(float(np.mean(confidences)), 3) if confidences else 0.0
    low_confidence_count = sum(bool(g.get("low_confidence")) for g in grains)

    return {
        "total_grains": total_grains,
        "counts": counts,
        "flag_counts": flag_counts,
        "percent": percent,
        "mean_length_mm": mean_length,
        "std_length_mm": std_length,
        "mean_width_mm": mean_width,
        "mean_length_px": mean_length_px,
        "std_length_px": std_length_px,
        "mean_width_px": mean_width_px,
        "mean_lb_ratio": mean_lb,
        "mean_confidence": mean_confidence,
        "low_confidence_count": low_confidence_count,
    }