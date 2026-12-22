"""Hardware scanner integration for AgriVisio (WIA / Flatbed scanner)."""

from __future__ import annotations

import io
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any, Tuple

import cv2
import numpy as np
from PIL import Image

from backend.grain_analysis import validate_scale

LOGGER = logging.getLogger("agrivisio_hardware_scanner")

# Plausible flatbed-scanner resolution range. Metadata or explicit DPI
# outside it is treated as unverifiable, never as a calibration.
MIN_SCANNER_DPI = 25.0
MAX_SCANNER_DPI = 12000.0
# Editor-default metadata densities: image editors stamp 72/96 DPI on
# files that were never near a scanner, so they prove nothing about scale.
EDITOR_DEFAULT_DPI = (72.0, 96.0)


def extract_dpi_from_image(
    raw_bytes: bytes | None = None,
    file_path: str | Path | None = None,
) -> tuple[float, float] | None:
    """Extract and validate horizontal and vertical DPI from image metadata.

    Supports EXIF (tags 0x011A, 0x011B, 0x0128), JFIF density, and standard image formats
    (JPEG, PNG, TIFF). Validates that DPI values are positive, finite numbers within
    plausible scanner bounds (25 to 12000 DPI). Rejects missing, zero, negative,
    corrupted, or editor-default (exactly 72/96 DPI on both axes) metadata by
    returning None: editor defaults are stamped on files that were never scanned
    and cannot calibrate millimetre measurements.
    """
    if raw_bytes is None and file_path is None:
        return None

    try:
        if raw_bytes is not None:
            im = Image.open(io.BytesIO(raw_bytes))
        else:
            im = Image.open(str(file_path))

        xdpi = None
        ydpi = None
        img_format = getattr(im, "format", "")

        # 1. Check explicit JFIF density (standard for JPEGs)
        jfif_density = im.info.get("jfif_density")
        jfif_unit = im.info.get("jfif_unit")
        if jfif_density and len(jfif_density) == 2:
            try:
                jx, jy = float(jfif_density[0]), float(jfif_density[1])
                if np.isfinite(jx) and np.isfinite(jy) and jx > 0 and jy > 0:
                    if jfif_unit == 1:  # dots per inch
                        xdpi, ydpi = jx, jy
                    elif jfif_unit == 2:  # dots per cm -> convert to inches
                        xdpi, ydpi = jx * 2.54, jy * 2.54
            except (ValueError, TypeError):
                pass

        # 2. Check explicit EXIF tags (0x011A=XResolution, 0x011B=YResolution, 0x0128=ResolutionUnit)
        # Also runs when JFIF only carried an editor default, so a real
        # EXIF scanner resolution is not masked by a stamped 72/96.
        if xdpi is None or ydpi is None or (
            xdpi in EDITOR_DEFAULT_DPI and ydpi in EDITOR_DEFAULT_DPI
        ):
            try:
                exif = im.getexif()
                if exif and (0x011A in exif and 0x011B in exif):
                    x_res = exif.get(0x011A)
                    y_res = exif.get(0x011B)
                    unit = exif.get(0x0128, 2)  # default 2 = inches
                    if x_res is not None and y_res is not None:
                        ex_x = float(x_res[0] / x_res[1] if isinstance(x_res, tuple) else x_res)
                        ex_y = float(y_res[0] / y_res[1] if isinstance(y_res, tuple) else y_res)
                        if np.isfinite(ex_x) and np.isfinite(ex_y) and ex_x > 0 and ex_y > 0:
                            if unit == 2:  # inches
                                xdpi, ydpi = ex_x, ex_y
                            elif unit == 3:  # cm -> inches
                                xdpi, ydpi = ex_x * 2.54, ex_y * 2.54
            except Exception:
                pass

        # 3. For non-JPEG formats (e.g. PNG with pHYs chunk, TIFF), check standard PIL info DPI
        # For JPEG, Pillow synthesizes a fake default (72, 72) when EXIF has no resolution tags;
        # thus JPEG must only be accepted if backed by explicit JFIF density or EXIF resolution.
        if (xdpi is None or ydpi is None) and img_format != "JPEG":
            dpi_info = im.info.get("dpi")
            if dpi_info and len(dpi_info) == 2:
                try:
                    rx, ry = float(dpi_info[0]), float(dpi_info[1])
                    if np.isfinite(rx) and np.isfinite(ry) and rx > 0 and ry > 0:
                        xdpi, ydpi = rx, ry
                except (ValueError, TypeError):
                    pass

        if xdpi is None or ydpi is None:
            return None

        # Hardware plausibility check: scanners operate between 25 and 12000 DPI
        if not (MIN_SCANNER_DPI <= xdpi <= MAX_SCANNER_DPI
                and MIN_SCANNER_DPI <= ydpi <= MAX_SCANNER_DPI):
            return None

        # Editor-default density on both axes is not scanner provenance.
        if xdpi in EDITOR_DEFAULT_DPI and ydpi in EDITOR_DEFAULT_DPI:
            return None

        # Round near-integers (e.g. PNG 299.9994 -> 300.0)
        final_x = round(xdpi) if abs(xdpi - round(xdpi)) < 0.05 else round(xdpi, 2)
        final_y = round(ydpi) if abs(ydpi - round(ydpi)) < 0.05 else round(ydpi, 2)
        return float(final_x), float(final_y)

    except Exception:
        return None


def calculate_scanner_scale(
    dpi_x: float,
    dpi_y: float | None = None,
    current_shape: tuple[int, int] | None = None,
    original_shape: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Calculate the physical scale (mm/pixel) and metadata for scanner DPI.

    Handles isotropic, anisotropic, and resized scanner images.
    """
    if dpi_y is None:
        dpi_y = dpi_x

    if dpi_x <= 0 or dpi_y <= 0 or not np.isfinite(dpi_x) or not np.isfinite(dpi_y):
        raise ValueError("Scanner DPI must be a positive finite number.")
    if not (MIN_SCANNER_DPI <= dpi_x <= MAX_SCANNER_DPI
            and MIN_SCANNER_DPI <= dpi_y <= MAX_SCANNER_DPI):
        raise ValueError(
            f"Scanner DPI must be between {MIN_SCANNER_DPI:g} and "
            f"{MAX_SCANNER_DPI:g}; got {dpi_x:g}x{dpi_y:g}. "
            "Check for a unit mistake."
        )

    eff_dpi_x = float(dpi_x)
    eff_dpi_y = float(dpi_y)

    # Adjust effective DPI if image was resized after acquisition
    if original_shape is not None and current_shape is not None:
        h_orig, w_orig = original_shape[:2]
        h_curr, w_curr = current_shape[:2]
        if w_orig > 0 and h_orig > 0:
            eff_dpi_x = eff_dpi_x * (float(w_curr) / float(w_orig))
            eff_dpi_y = eff_dpi_y * (float(h_curr) / float(h_orig))

    scale_x = 25.4 / eff_dpi_x
    scale_y = 25.4 / eff_dpi_y

    is_anisotropic = abs(eff_dpi_x - eff_dpi_y) >= 0.5

    if not is_anisotropic:
        confirmed_dpi = round(eff_dpi_x, 1)
        if 298.0 <= confirmed_dpi <= 302.0:
            reference_type = "FLATBED_SCANNER_300DPI"
            scanner_dpi: Any = 300
            scale_val: Any = round(25.4 / confirmed_dpi, 5)
        elif 596.0 <= confirmed_dpi <= 604.0:
            reference_type = "FLATBED_SCANNER_600DPI"
            scanner_dpi = 600
            scale_val = round(25.4 / confirmed_dpi, 5)
        elif 148.0 <= confirmed_dpi <= 152.0:
            reference_type = "FLATBED_SCANNER_150DPI"
            scanner_dpi = 150
            scale_val = round(25.4 / confirmed_dpi, 5)
        else:
            reference_type = f"FLATBED_SCANNER_{int(round(confirmed_dpi))}DPI"
            scanner_dpi = int(round(confirmed_dpi))
            scale_val = round(scale_x, 5)

        return {
            "calibration_status": "CALIBRATED",
            "calibration_reference_type": reference_type,
            "mm_per_pixel": scale_val,
            "scale_x": scale_x,
            "scale_y": scale_y,
            "scanner_dpi": scanner_dpi,
            "is_anisotropic": False,
        }
    else:
        # Anisotropic scaling: horizontal and vertical DPI differ
        dpi_x_int = int(round(eff_dpi_x))
        dpi_y_int = int(round(eff_dpi_y))
        reference_type = f"FLATBED_SCANNER_ANISOTROPIC_{dpi_x_int}x{dpi_y_int}DPI"
        scanner_dpi = (dpi_x_int, dpi_y_int)
        scale_val = (round(scale_x, 5), round(scale_y, 5))

        return {
            "calibration_status": "CALIBRATED",
            "calibration_reference_type": reference_type,
            "mm_per_pixel": scale_val,
            "scale_x": scale_x,
            "scale_y": scale_y,
            "scanner_dpi": scanner_dpi,
            "is_anisotropic": True,
        }


def resolve_scanner_calibration(
    raw_bytes: bytes | None = None,
    image: np.ndarray | None = None,
    explicit_dpi: float | tuple[float, float] | None = None,
    explicit_scale: float | None = None,
    original_shape: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Resolve physical calibration for flatbed scanner scans.

    If 300 DPI (or another valid DPI) is confirmed from image metadata or scanner driver,
    returns CALIBRATED with verified scale. If scanner resolution cannot be verified,
    returns UNCALIBRATED with mm_per_pixel=None; downstream reports
    estimated millimetres at the assumed scale 0.12 mm/px, marked as
    estimates (never dressed up as calibrated).
    """
    # 1. Direct explicit scale override (if caller supplied calibrated mm_per_pixel)
    if explicit_scale is not None:
        try:
            scale_x, scale_y = validate_scale(explicit_scale)
            return {
                "calibration_status": "CALIBRATED",
                "calibration_reference_type": "DIRECT_SCALE_INPUT",
                "mm_per_pixel": round(scale_x, 5),
                "scale_x": scale_x,
                "scale_y": scale_y,
                "scanner_dpi": None,
                "is_anisotropic": scale_x != scale_y,
            }
        except (ValueError, TypeError):
            pass

    # 2. Explicit DPI provided by hardware driver or API parameter
    if explicit_dpi is not None:
        try:
            if isinstance(explicit_dpi, (tuple, list)) and len(explicit_dpi) == 2:
                dx, dy = float(explicit_dpi[0]), float(explicit_dpi[1])
                if dx > 0 and dy > 0 and np.isfinite(dx) and np.isfinite(dy):
                    current_shape = image.shape[:2] if image is not None else None
                    return calculate_scanner_scale(dx, dy, current_shape, original_shape)
            else:
                d = float(explicit_dpi)  # type: ignore
                if d > 0 and np.isfinite(d):
                    current_shape = image.shape[:2] if image is not None else None
                    return calculate_scanner_scale(d, d, current_shape, original_shape)
        except (ValueError, TypeError):
            pass

    # 3. Detect DPI embedded in raw image bytes metadata
    if raw_bytes:
        detected_dpi = extract_dpi_from_image(raw_bytes=raw_bytes)
        if detected_dpi is not None:
            dx, dy = detected_dpi
            current_shape = image.shape[:2] if image is not None else None
            return calculate_scanner_scale(dx, dy, current_shape, original_shape)

    # 4. Scanner resolution cannot be verified -> no verified scale;
    # downstream reports estimated mm at the assumed 0.12 mm/px.
    return {
        "calibration_status": "UNCALIBRATED",
        "calibration_reference_type": "DEFAULT_ESTIMATE",
        "mm_per_pixel": None,
        "scale_x": None,
        "scale_y": None,
        "scanner_dpi": None,
        "is_anisotropic": False,
    }


class ScannerError(Exception):
    """Base exception for hardware scanning operations."""
    pass


class ScannerNotFoundError(ScannerError):
    """Raised when no compatible hardware scanner is detected."""
    pass


class ScannerOperationError(ScannerError):
    """Raised when the scanner operation encounters a driver or hardware fault."""
    pass


class ScannerTimeoutError(ScannerError):
    """Raised when the scanner operation times out."""
    pass


class HardwareScanUnsupportedError(ScannerError):
    """Raised when direct hardware scanning is unsupported in the current platform or environment."""
    pass


_last_wia_readback_dpi: tuple[float, float] | None = None


class ScannedImagePath(str):
    """String path subclass holding scan-associated WIA readback DPI metadata."""
    readback_dpi: Tuple[float, float] | None = None


# --- P8: scanner discovery + remembered preference -------------------------
DEVICE_ID_RE = re.compile(r"^[A-Za-z0-9{}._\\:\-]{1,256}$")

def validate_scanner_device_id(device_id):
    """Return a safe WIA device id or raise ValueError (no PS injection)."""
    if device_id is None:
        return None
    value = str(device_id).strip()
    if not DEVICE_ID_RE.match(value):
        raise ValueError("Invalid scanner device id.")
    return value

def scanner_preferences_path() -> Path:
    override = os.getenv("AGRIVISIO_SCANNER_PREFS", "").strip()
    if override:
        return Path(override)
    return Path(__file__).resolve().parent.parent / "data" / "scanner_preferences.json"

def load_scanner_preferences(path=None) -> dict:
    target = Path(path) if path else scanner_preferences_path()
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except Exception:
        return {"devices": {}, "preferred_device_id": None}
    devices = data.get("devices") if isinstance(data, dict) else {}
    if not isinstance(devices, dict):
        devices = {}
    clean = {}
    for device_id, entry in devices.items():
        try:
            clean_id = validate_scanner_device_id(device_id)
        except ValueError:
            continue
        if isinstance(entry, dict) and entry.get("choice") in ("accepted", "declined"):
            clean[clean_id] = {"choice": entry["choice"], "name": str(entry.get("name") or "")[:160]}
    preferred = data.get("preferred_device_id") if isinstance(data, dict) else None
    try:
        preferred = validate_scanner_device_id(preferred) if preferred else None
    except ValueError:
        preferred = None
    if preferred not in clean or clean.get(preferred, {}).get("choice") != "accepted":
        preferred = next((k for k,v in clean.items() if v["choice"] == "accepted"), None)
    return {"devices": clean, "preferred_device_id": preferred}

def save_scanner_preferences(preferences, path=None) -> dict:
    target = Path(path) if path else scanner_preferences_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(preferences, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(target)
    return preferences

def set_scanner_preference(device_id, choice, name="", path=None) -> dict:
    clean_id = validate_scanner_device_id(device_id)
    if choice not in ("accepted", "declined"):
        raise ValueError("Scanner choice must be accepted or declined.")
    prefs = load_scanner_preferences(path)
    prefs["devices"][clean_id] = {"choice": choice, "name": str(name or "")[:160]}
    if choice == "accepted":
        prefs["preferred_device_id"] = clean_id
    elif prefs.get("preferred_device_id") == clean_id:
        prefs["preferred_device_id"] = next((k for k,v in prefs["devices"].items() if v["choice"] == "accepted"), None)
    return save_scanner_preferences(prefs, path)

def reset_scanner_preferences(path=None) -> dict:
    return save_scanner_preferences({"devices": {}, "preferred_device_id": None}, path)

def resolve_scanner_action(devices, preferences) -> dict:
    """Decide UI action: use preferred, prompt once, or fallback."""
    connected = [d for d in devices if d.get("id")]
    prefs = preferences or {"devices": {}, "preferred_device_id": None}
    preferred = prefs.get("preferred_device_id")
    if preferred and any(d["id"] == preferred for d in connected):
        return {"action": "use", "device_id": preferred, "prompt_devices": []}
    unknown = [d for d in connected if d["id"] not in prefs.get("devices", {})]
    if unknown:
        return {"action": "prompt", "device_id": None, "prompt_devices": unknown}
    accepted_connected = [d for d in connected if prefs.get("devices", {}).get(d["id"], {}).get("choice") == "accepted"]
    if accepted_connected:
        return {"action": "use", "device_id": accepted_connected[0]["id"], "prompt_devices": []}
    return {"action": "fallback", "device_id": None, "prompt_devices": []}

def parse_scanner_discovery_output(stdout: str) -> list[dict]:
    devices = []
    for line in (stdout or "").splitlines():
        line = line.strip()
        if not line.startswith("SCANNER_JSON:"):
            continue
        try:
            raw = json.loads(line[len("SCANNER_JSON:"):])
        except Exception:
            continue
        if isinstance(raw, dict):
            raw = [raw]
        if not isinstance(raw, list):
            continue
        for item in raw:
            if not isinstance(item, dict):
                continue
            try:
                device_id = validate_scanner_device_id(item.get("id") or item.get("DeviceID"))
            except ValueError:
                continue
            if int(item.get("type", item.get("Type", 1)) or 1) != 1:
                continue
            devices.append({
                "id": device_id,
                "name": str(item.get("name") or item.get("Name") or "Flatbed scanner")[:160],
                "description": str(item.get("description") or item.get("Description") or "")[:240],
                "manufacturer": str(item.get("manufacturer") or item.get("Manufacturer") or "")[:160],
                "type": 1,
                "status": "connected",
            })
    # De-duplicate while preserving order.
    seen=set(); out=[]
    for d in devices:
        if d["id"] not in seen:
            seen.add(d["id"]); out.append(d)
    return out

def discover_scanners(timeout: float = 15.0) -> dict:
    """List connected WIA flatbed scanners without acquiring an image."""
    if not is_hardware_scan_supported():
        return {"supported": False, "devices": [], "status": "unsupported",
                "detail": "Direct hardware scanning requires a local Windows environment with an attached WIA-compatible scanner."}
    ps_script = r"""
$ErrorActionPreference = 'Stop'
$deviceManager = New-Object -ComObject WIA.DeviceManager
$out = @()
foreach ($dev in $deviceManager.DeviceInfos) {
    if ($dev.Type -ne 1) { continue }
    $props = @{}
    foreach ($prop in $dev.Properties) {
        try { $props[[string]$prop.Name] = [string]$prop.Value } catch {}
    }
    $out += [ordered]@{
        id = [string]$dev.DeviceID
        name = [string]$props['Name']
        description = [string]$props['Description']
        manufacturer = [string]$props['Manufacturer']
        type = [int]$dev.Type
    }
}
Write-Output ("SCANNER_JSON:" + (ConvertTo-Json -InputObject @($out) -Compress))
"""
    try:
        result = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", "& { " + ps_script + " }"],
            capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {"supported": True, "devices": [], "status": "timeout", "detail": "Scanner discovery timed out."}
    except Exception as exc:
        return {"supported": True, "devices": [], "status": "error", "detail": f"Scanner discovery failed: {exc}"}
    if result.returncode != 0:
        return {"supported": True, "devices": [], "status": "error",
                "detail": (result.stderr.strip() or result.stdout.strip() or "Scanner discovery failed.")[:300]}
    devices = parse_scanner_discovery_output(result.stdout)
    return {"supported": True, "devices": devices,
            "status": "connected" if devices else "not_found",
            "detail": "Scanner detected." if devices else "No flatbed scanner detected."}

def scanner_status(timeout: float = 15.0) -> dict:
    discovery = discover_scanners(timeout=timeout)
    prefs = load_scanner_preferences()
    resolution = resolve_scanner_action(discovery["devices"], prefs)
    return {**discovery, "preferences": prefs, **resolution}


def is_hardware_scan_supported() -> bool:
    """Check if the current host environment supports direct WIA hardware scanning."""
    if sys.platform != "win32":
        return False
    flag = os.getenv("AGRIVISIO_HARDWARE_SCAN_ENABLED", "1").strip().lower()
    return flag not in ("0", "false", "no", "disabled")


def _try_scan_wia(timeout: float = 90.0, device_id: str | None = None) -> str:
    """Attempt to acquire an image from a WIA-compatible scanner (Epson / Flatbed).

    Returns path to temporary scanned image carrying scan-associated readback DPI.
    Caller is responsible for cleaning up the temporary file.
    """
    if not is_hardware_scan_supported():
        raise HardwareScanUnsupportedError(
            "Direct hardware scanning is only supported on Windows with WIA device support."
        )

    device_id = validate_scanner_device_id(device_id)
    scan_id = uuid.uuid4().hex
    temp_path = os.path.abspath(os.path.join(tempfile.gettempdir(), f"agrivisio_hw_{scan_id}.jpg"))

    ps_script = """
param([string]$outputPath)
if ([string]::IsNullOrWhiteSpace($outputPath)) {
    $outputPath = $env:AGRIVISIO_SCAN_OUTPUT
}
if ([string]::IsNullOrWhiteSpace($outputPath)) {
    Write-Error "Invalid output path"
    exit 1
}
Add-Type -AssemblyName System.Runtime.InteropServices
$deviceManager = New-Object -ComObject WIA.DeviceManager
$devices = $deviceManager.DeviceInfos
if ($devices.Count -eq 0) {
    Write-Error "No scanner found"
    exit 1
}
$scanner = $null
$wantedId = $env:AGRIVISIO_SCANNER_DEVICE_ID
for ($i = 1; $i -le $devices.Count; $i++) {
    $dev = $devices.Item($i)
    if ($dev.Type -ne 1) { continue }
    if ([string]::IsNullOrWhiteSpace($wantedId) -or [string]$dev.DeviceID -eq $wantedId) {
        $scanner = $dev
        break
    }
}
if ($scanner -eq $null) {
    Write-Error "No scanner found"
    exit 1
}
$device = $scanner.Connect()
$item = $device.Items.Item(1)

foreach ($prop in $item.Properties) {
    if ($prop.PropertyID -eq 6147) { $prop.Value = 300 }
    if ($prop.PropertyID -eq 6148) { $prop.Value = 300 }
    if ($prop.PropertyID -eq 6146) { $prop.Value = 1 }
}

$imageFile = $item.Transfer("{B96B3CAE-0728-11D3-9D7B-0000F81EF32E}")
if (Test-Path $outputPath) { Remove-Item $outputPath -Force }
$imageFile.SaveFile($outputPath)

$actualXRes = $null
$actualYRes = $null
foreach ($prop in $item.Properties) {
    if ($prop.PropertyID -eq 6147) { $actualXRes = [int]$prop.Value }
    if ($prop.PropertyID -eq 6148) { $actualYRes = [int]$prop.Value }
}
if ($null -ne $actualXRes -and $null -ne $actualYRes) {
    Write-Output "SCAN_OK:XRES=${actualXRes}:YRES=${actualYRes}"
} else {
    Write-Output "SCAN_OK:XRES=UNKNOWN:YRES=UNKNOWN"
}
"""
    env = os.environ.copy()
    env["AGRIVISIO_SCAN_OUTPUT"] = temp_path
    if device_id:
        env["AGRIVISIO_SCANNER_DEVICE_ID"] = device_id
    try:
        result = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", "& { " + ps_script + " }"],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
    except subprocess.TimeoutExpired as exc:
        LOGGER.error("Hardware scan timed out after %s seconds.", timeout)
        if os.path.isfile(temp_path):
            try:
                os.unlink(temp_path)
            except OSError:
                pass
        raise ScannerTimeoutError(f"Scanner acquisition timed out after {timeout} seconds.") from exc
    except Exception as exc:
        LOGGER.error("Failed to execute scanner PowerShell process: %s", exc)
        if os.path.isfile(temp_path):
            try:
                os.unlink(temp_path)
            except OSError:
                pass
        raise ScannerOperationError(f"Scanner process execution failed: {exc}") from exc

    scan_readback_dpi: Tuple[float, float] | None = None
    for line in result.stdout.splitlines():
        line = line.strip()
        if "SCAN_OK:XRES=" in line:
            import re
            m = re.search(r"SCAN_OK:XRES=(\d+):YRES=(\d+)", line)
            if m:
                scan_readback_dpi = (float(m.group(1)), float(m.group(2)))

    global _last_wia_readback_dpi
    _last_wia_readback_dpi = scan_readback_dpi

    if result.returncode != 0:
        if os.path.isfile(temp_path):
            try:
                os.unlink(temp_path)
            except OSError:
                pass
        combined_output = f"{result.stdout} {result.stderr}".strip()
        if "No scanner found" in combined_output or "0 devices" in combined_output:
            raise ScannerNotFoundError("No scanner found. Please verify that the flatbed scanner is powered on and connected.")
        raise ScannerOperationError(f"Scanner hardware error: {result.stderr.strip() or result.stdout.strip()}")

    if not os.path.isfile(temp_path):
        raise ScannerNotFoundError("No scanner found or image file was not created by WIA driver.")

    result_path = ScannedImagePath(temp_path)
    result_path.readback_dpi = scan_readback_dpi
    return result_path


def acquire_hardware_scan(timeout: float = 90.0, device_id: str | None = None) -> Tuple[np.ndarray, bytes]:
    """Acquire an image from attached hardware scanner, returning (image_bgr, raw_bytes).

    Guarantees cleanup of temporary files created during acquisition. Ensures image
    bytes carry the confirmed scanner DPI metadata and standard JPEG format.
    """
    scanned_path = _try_scan_wia(timeout=timeout, device_id=device_id)
    readback_dpi = getattr(scanned_path, "readback_dpi", _last_wia_readback_dpi)
    try:
        image = cv2.imread(scanned_path)
        if image is None:
            raise ScannerOperationError("Scanner device returned an invalid or corrupt image file.")

        raw_bytes = Path(scanned_path).read_bytes()
        # If scanner returned non-JPEG (e.g. BMP), normalize to JPEG while preserving scan DPI
        is_jpeg = raw_bytes.startswith(b"\xff\xd8\xff")
        embedded_dpi = extract_dpi_from_image(raw_bytes=raw_bytes)
        if readback_dpi is not None and not (
            MIN_SCANNER_DPI <= readback_dpi[0] <= MAX_SCANNER_DPI
            and MIN_SCANNER_DPI <= readback_dpi[1] <= MAX_SCANNER_DPI
        ):
            # Implausible driver readback is unverified, not a calibration.
            readback_dpi = None
        effective_dpi = embedded_dpi or readback_dpi

        if not is_jpeg or embedded_dpi is None:
            buf = io.BytesIO()
            pil_img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            if effective_dpi is not None:
                pil_img.save(buf, format="JPEG", dpi=effective_dpi)
            else:
                pil_img.save(buf, format="JPEG")
            raw_bytes = buf.getvalue()

        return image, raw_bytes
    finally:
        try:
            if os.path.isfile(scanned_path):
                os.unlink(scanned_path)
        except OSError:
            pass
