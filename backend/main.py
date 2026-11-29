import asyncio
import hashlib
import json
import os
import re
import secrets
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from statistics import mean, pstdev
import logging
from typing import Any
from uuid import uuid4

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.calibration import calibrate
from backend.database import (
    UserRole,
    create_user,
    get_batch as read_batch,
    get_batch_audio_metadata,
    get_batch_with_owner,
    get_user_by_username,
    hash_password,
    list_batch_ids,
    list_batches,
    record_failed_login,
    record_successful_login,
    save_batch,
    save_batch_audio_metadata,
    verify_password,
)
from backend.fingerprint import compute_batch_fingerprint
from backend.grain_analysis import (
    _load_model,
    analyze_image,
    analyze_uploaded_image,
    compute_batch_summary,
)
from backend.hardware_scanner import (
    HardwareScanUnsupportedError,
    ScannerNotFoundError,
    ScannerOperationError,
    ScannerTimeoutError,
    acquire_hardware_scan,
    is_hardware_scan_supported,
    resolve_scanner_calibration,
)
from backend.privacy_filter import install_privacy_safe_logging
from backend.audio_security import (
    CorruptAudioError,
    OversizedAudioError,
    UnsupportedAudioFormatError,
    UPLOAD_MAX_AUDIO_BYTES,
    validate_audio_header,
)
from backend.simulator import make_scene
from validation.validate import compare


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
LOGGER = logging.getLogger("agrivisio")
install_privacy_safe_logging(LOGGER)
install_privacy_safe_logging(logging.getLogger())

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
DATA_DIR = PROJECT_ROOT / "data"
DATABASE_PATH = PROJECT_ROOT / "agrivisio.sqlite3"
DATA_DIR.mkdir(parents=True, exist_ok=True)
(DATA_DIR / "batches").mkdir(parents=True, exist_ok=True)

_batch_lock = threading.RLock()
LABELS = ["good", "broken", "chalky", "discolored"]
from backend.image_security import (
    CorruptImageError,
    DecompressionBombError,
    OversizedFileError,
    UnsupportedFormatError,
    UPLOAD_CONCURRENCY_SEMAPHORE,
    UPLOAD_MAX_BYTES,
    UPLOAD_MAX_PIXELS,
    validate_image_header,
)
ESTIMATED_MM_PER_PIXEL = 0.12


# Bootstrap Secret Management (R-02 / S-01 / S-02 / T-01)
_bootstrap_lock = threading.RLock()
_bootstrap_secrets: dict[str, dict[str, Any]] = {}
BOOTSTRAP_SECRET_TTL = float(os.getenv("AGRIVISIO_BOOTSTRAP_TTL", "300.0"))  # Default 300s (5m) for browser mode
_last_console_printed_secret: str | None = None


def is_ipc_worker_mode() -> bool:
    """Check if currently running inside the portless desktop IPC worker process."""
    return os.getenv("AGRIVISIO_IPC_MODE") == "1" or bool(os.getenv("AGRIVISIO_PARENT_PID"))


def print_bootstrap_banner(secret: str, ttl: float = BOOTSTRAP_SECRET_TTL, reason: str = "") -> None:
    """Print the single-use bootstrap secret and direct URL to the server console (T-01).

    In IPC worker mode, stdout is strictly reserved for JSON-lines IPC protocol to prevent
    protocol errors and token leaks into electron.log.
    """
    if is_ipc_worker_mode():
        return
    host = os.getenv("AGRIVISIO_HOST", "127.0.0.1")
    port = os.getenv("AGRIVISIO_PORT", "8000")
    url = f"http://{host}:{port}/?bootstrap={secret}"
    banner = [
        "",
        "=" * 70,
        " AGRIVISIO BROWSER AUTHENTICATION (T-01)",
        "=" * 70,
        f" One-time bootstrap secret: {secret}",
        f" Direct login URL:          {url}",
        f" Valid for {int(ttl)}s (single-use, auto-refreshed upon expiry/use).",
        "=" * 70,
        "",
    ]
    print("\n".join(banner), flush=True)
    if reason:
        LOGGER.info("Bootstrap secret refreshed (%s).", reason)
    else:
        LOGGER.info("Bootstrap secret initialized.")


def _purge_expired_secrets_locked(now: float | None = None) -> list[str]:
    """Purge expired and consumed secrets from in-memory store (Additional 3 / T-01)."""
    current = now if now is not None else time.time()
    stale_keys = [
        k for k, rec in _bootstrap_secrets.items()
        if rec.get("consumed") or (current - rec.get("created_at", 0) > rec.get("ttl", BOOTSTRAP_SECRET_TTL))
    ]
    for k in stale_keys:
        del _bootstrap_secrets[k]
    return stale_keys


def _get_active_bootstrap_secret_locked(now: float | None = None) -> tuple[str, float] | None:
    """Internal unlocked search for active secret; caller must hold _bootstrap_lock."""
    current = now if now is not None else time.time()
    _purge_expired_secrets_locked(current)
    for secret, rec in _bootstrap_secrets.items():
        if not rec.get("consumed"):
            remaining = rec.get("ttl", BOOTSTRAP_SECRET_TTL) - (current - rec.get("created_at", 0))
            if remaining > 0:
                return secret, remaining
    return None


def get_active_bootstrap_secret(now: float | None = None) -> tuple[str, float] | None:
    """Return an active unexpired, unconsumed secret and its remaining TTL, if any."""
    with _bootstrap_lock:
        return _get_active_bootstrap_secret_locked(now)


def ensure_active_bootstrap_secret(ttl: float = BOOTSTRAP_SECRET_TTL, print_console: bool = True, force_print: bool = False, reason: str = "") -> str:
    """Ensure at least one valid, unexpired bootstrap secret exists; if not, generate, register and print fresh (T-01)."""
    global _last_console_printed_secret
    now = time.time()
    with _bootstrap_lock:
        active = _get_active_bootstrap_secret_locked(now)
        if active is not None:
            secret = active[0]
        else:
            secret = secrets.token_hex(32)
            _bootstrap_secrets[secret] = {
                "created_at": now,
                "ttl": float(ttl),
                "consumed": False,
            }
    if print_console and (force_print or secret != _last_console_printed_secret):
        _last_console_printed_secret = secret
        print_bootstrap_banner(secret, ttl=ttl, reason=reason)
    return secret


def register_bootstrap_secret(secret: str, ttl: float = BOOTSTRAP_SECRET_TTL) -> None:
    """Register a one-time single-use bootstrap secret with bounded lifecycle."""
    if not secret or not isinstance(secret, str):
        return
    with _bootstrap_lock:
        _purge_expired_secrets_locked()
        _bootstrap_secrets[secret.strip()] = {
            "created_at": time.time(),
            "ttl": float(ttl),
            "consumed": False,
        }


def create_one_time_bootstrap_secret(ttl: float = BOOTSTRAP_SECRET_TTL) -> str:
    """Generate and register a one-time single-use bootstrap secret."""
    secret = secrets.token_hex(32)
    register_bootstrap_secret(secret, ttl=ttl)
    return secret


def consume_bootstrap_secret(secret: str) -> bool:
    """Validate and atomically consume a one-time bootstrap secret (S-01 / Additional 3 / T-01)."""
    if not secret or not isinstance(secret, str):
        return False
    now = time.time()
    clean_secret = secret.strip()
    consumed_ok = False
    with _bootstrap_lock:
        _purge_expired_secrets_locked(now)
        record = _bootstrap_secrets.get(clean_secret)
        if not record or record.get("consumed"):
            return False
        if now - record.get("created_at", 0) > record.get("ttl", BOOTSTRAP_SECRET_TTL):
            del _bootstrap_secrets[clean_secret]
            consumed_ok = False
        else:
            # Atomically consume and purge to prevent any replay
            record["consumed"] = True
            del _bootstrap_secrets[clean_secret]
            consumed_ok = True

    # Re-register a fresh secret whenever the current one is consumed or expired (T-01)
    if consumed_ok:
        ensure_active_bootstrap_secret(print_console=True, reason="previous secret consumed")
        return True
    else:
        ensure_active_bootstrap_secret(print_console=True, reason="previous secret expired")
        return False


# Register initial bootstrap secret from environment if present
_initial_secret = os.getenv("AGRIVISIO_BOOTSTRAP_SECRET")
if _initial_secret:
    register_bootstrap_secret(_initial_secret.strip())

# Authentication secret management
AUTH_TOKEN_FILE = DATA_DIR / ".auth_token"


def get_or_create_api_token() -> str:
    """Retrieve or generate secure authentication token (S-07)."""
    env_token = os.getenv("AGRIVISIO_API_TOKEN")
    if env_token:
        return env_token.strip()
    path = AUTH_TOKEN_FILE
    if path.is_file():
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
        try:
            stored = path.read_text(encoding="utf-8").strip()
            if stored:
                return stored
        except OSError:
            pass
    token = secrets.token_hex(32)
    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(token, encoding="utf-8")
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
    except OSError:
        pass
    return token


# In-memory store for active authenticated user sessions (Token -> Session Info)
_user_sessions: dict[str, dict[str, Any]] = {}


def get_current_user_context(
    request: Request,
    x_agrivisio_token: str | None = None,
    authorization: str | None = None,
) -> dict:
    """Retrieve full authenticated user context (user_id, username, role)."""
    expected = get_or_create_api_token()
    token_hdr = x_agrivisio_token if isinstance(x_agrivisio_token, str) else request.headers.get("x-agrivisio-token")
    auth_hdr = authorization if isinstance(authorization, str) else request.headers.get("authorization")
    cookie_token = request.cookies.get("agrivisio_session")

    provided = None
    if token_hdr and isinstance(token_hdr, str):
        provided = token_hdr.strip()
    elif auth_hdr and isinstance(auth_hdr, str) and auth_hdr.startswith("Bearer "):
        provided = auth_hdr[len("Bearer "):].strip()
    elif cookie_token and isinstance(cookie_token, str):
        provided = cookie_token.strip()

    if not provided:
        raise HTTPException(
            status_code=401,
            detail="Unauthorized: Valid authentication token required. Provide X-AgriVisio-Token, Bearer token, or session cookie.",
        )

    # Master API token check (granted admin role)
    if secrets.compare_digest(provided, expected):
        return {
            "user_id": "master_admin",
            "username": "admin",
            "role": UserRole.ADMIN.value,
            "token": expected,
        }

    # Session token check
    session = _user_sessions.get(provided)
    if session:
        return {**session, "token": provided}

    raise HTTPException(
        status_code=401,
        detail="Unauthorized: Valid authentication token required. Provide X-AgriVisio-Token, Bearer token, or session cookie.",
    )


def require_role(*allowed_roles: str):
    """Dependency enforcing Role-Based Access Control (RBAC)."""
    def _role_checker(user_ctx: dict = Depends(get_current_user_context)) -> dict:
        role = user_ctx.get("role")
        if role not in allowed_roles:
            raise HTTPException(
                status_code=403,
                detail=f"Forbidden: Action requires one of roles {allowed_roles}, your role is '{role}'.",
            )
        return user_ctx
    return _role_checker


async def verify_api_token(
    request: Request,
    x_agrivisio_token: str | None = Header(None, alias="X-AgriVisio-Token"),
    authorization: str | None = Header(None),
) -> str:
    """Verify local API token on protected operations.

    Query-token (?token=...) authentication is strictly removed (R-02).
    Only header tokens (X-AgriVisio-Token / Bearer) or HttpOnly session cookie accepted.
    Enforces strict CSRF validation for mutating requests when cookie-authenticated.
    """
    ctx = get_current_user_context(request, x_agrivisio_token, authorization)

    # CSRF verification for cookie-authenticated mutating requests (POST, PUT, DELETE, PATCH)
    if request.method in ("POST", "PUT", "DELETE", "PATCH") and not (
        x_agrivisio_token or (authorization and authorization.startswith("Bearer "))
    ):
        origin = request.headers.get("origin")
        referer = request.headers.get("referer")
        csrf_header = request.headers.get("x-agrivisio-csrf")

        is_safe_origin = False
        if origin:
            if origin in trusted_origins or origin.startswith("http://127.0.0.1:") or origin.startswith("http://localhost:"):
                is_safe_origin = True
        elif referer:
            from urllib.parse import urlparse
            ref_parsed = urlparse(referer)
            ref_origin = f"{ref_parsed.scheme}://{ref_parsed.netloc}"
            if ref_origin in trusted_origins or ref_origin.startswith("http://127.0.0.1:") or ref_origin.startswith("http://localhost:"):
                is_safe_origin = True
        elif csrf_header:
            is_safe_origin = True

        if not is_safe_origin:
            raise HTTPException(
                status_code=403,
                detail="CSRF verification failed: Untrusted Origin or missing CSRF token on mutating request.",
            )

    return ctx["token"]


# General API Rate Limiting
_rate_limit_lock = threading.Lock()
_rate_limit_records: dict[str, list[float]] = {}
RATE_LIMIT_MAX_REQUESTS = 60
RATE_LIMIT_WINDOW_SECONDS = 60.0


def check_rate_limit(request: Request) -> None:
    client_ip = request.client.host if request.client else "127.0.0.1"
    now = time.time()
    with _rate_limit_lock:
        cutoff = now - RATE_LIMIT_WINDOW_SECONDS
        if len(_rate_limit_records) > 500:
            stale_ips = [ip for ip, rec in _rate_limit_records.items() if not rec or rec[-1] <= cutoff]
            for ip in stale_ips:
                del _rate_limit_records[ip]

        history = _rate_limit_records.get(client_ip, [])
        history = [t for t in history if t > cutoff]
        if len(history) >= RATE_LIMIT_MAX_REQUESTS:
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded: maximum {RATE_LIMIT_MAX_REQUESTS} requests per minute.",
            )
        history.append(now)
        _rate_limit_records[client_ip] = history


# Strict Login / Authentication Rate Limiting (Brute-force prevention)
_login_rate_limit_lock = threading.Lock()
_login_rate_limit_records: dict[str, list[float]] = {}
LOGIN_MAX_FAILED_ATTEMPTS = 5
LOGIN_RATE_WINDOW_SECONDS = 300.0  # 5 minutes


def check_login_rate_limit(request: Request, identifier: str = "") -> None:
    """Check if client is currently locked out due to exceeding maximum failed attempts."""
    client_ip = request.client.host if request.client else "127.0.0.1"
    key = f"{client_ip}:{identifier.strip()}" if identifier else client_ip
    now = time.time()
    with _login_rate_limit_lock:
        cutoff = now - LOGIN_RATE_WINDOW_SECONDS
        history = [t for t in _login_rate_limit_records.get(key, []) if t > cutoff]
        if len(history) >= LOGIN_MAX_FAILED_ATTEMPTS:
            raise HTTPException(
                status_code=429,
                detail="Too many authentication attempts. Rate limit exceeded: maximum 5 attempts per 5 minutes.",
            )


def record_failed_login_attempt(request: Request, identifier: str = "") -> None:
    """Record a failed authentication attempt against the sliding window."""
    client_ip = request.client.host if request.client else "127.0.0.1"
    key = f"{client_ip}:{identifier.strip()}" if identifier else client_ip
    now = time.time()
    with _login_rate_limit_lock:
        cutoff = now - LOGIN_RATE_WINDOW_SECONDS
        history = [t for t in _login_rate_limit_records.get(key, []) if t > cutoff]
        history.append(now)
        _login_rate_limit_records[key] = history


def reset_rate_limits() -> None:
    """Reset in-memory rate limiters (used for tests and admin resets)."""
    with _rate_limit_lock:
        _rate_limit_records.clear()
    with _login_rate_limit_lock:
        _login_rate_limit_records.clear()
    with _voice_rate_limit_lock:
        _voice_rate_limit_records.clear()


# Strict Voice / Audio Upload Rate Limiting
_voice_rate_limit_lock = threading.Lock()
_voice_rate_limit_records: dict[str, list[float]] = {}
VOICE_MAX_REQUESTS = 10
VOICE_RATE_WINDOW_SECONDS = 60.0


def check_voice_rate_limit(request: Request) -> None:
    """Strict rate limiter for voice note and audio processing (max 10 requests per minute)."""
    client_ip = request.client.host if request.client else "127.0.0.1"
    now = time.time()
    with _voice_rate_limit_lock:
        cutoff = now - VOICE_RATE_WINDOW_SECONDS
        history = [t for t in _voice_rate_limit_records.get(client_ip, []) if t > cutoff]
        if len(history) >= VOICE_MAX_REQUESTS:
            raise HTTPException(
                status_code=429,
                detail="Voice rate limit exceeded: maximum 10 voice requests per minute.",
            )
        history.append(now)
        _voice_rate_limit_records[client_ip] = history


class ScanRequest(BaseModel):
    lighting: str = Field(pattern="^(ring_light|daylight|tube_light)$")
    n_grains: int = Field(ge=8, le=200)
    seed: int | None = Field(default=None, ge=0, le=2**63 - 1)
    sample_name: str = Field(min_length=1, max_length=80)
    variety: str = Field(min_length=1, max_length=80)


class ScanHardwareRequest(BaseModel):
    lighting: str = Field(default="ring_light", pattern="^(ring_light|daylight|tube_light)$")
    sample_name: str = Field(min_length=1, max_length=80)
    variety: str = Field(min_length=1, max_length=80)
    calibration_mm_per_pixel: float | None = Field(default=None, gt=0, le=100.0)
    dpi: int | float | None = Field(default=None, gt=0, le=9600)


def _next_batch_id() -> str:
    """Defensively generate next batch ID, handling non-integer folders safely."""
    date_part = datetime.now().strftime("%Y%m%d")
    prefix = f"AV-{date_part}-"
    with _batch_lock:
        existing = set()
        if DATA_DIR.is_dir():
            for p in DATA_DIR.glob(f"{prefix}*"):
                if p.is_dir():
                    existing.add(p.name)
            batches_dir = DATA_DIR / "batches"
            if batches_dir.is_dir():
                for p in batches_dir.glob(f"{prefix}*"):
                    if p.is_dir():
                        existing.add(p.name)
        if DATABASE_PATH.is_file():
            try:
                existing.update(list_batch_ids(DATABASE_PATH, prefix))
            except Exception:
                pass

        sequences = []
        for name in existing:
            if not name.startswith(prefix):
                continue
            suffix = name[len(prefix):]
            if suffix.isdigit():
                sequences.append(int(suffix))
        sequence = max(sequences, default=0) + 1
        return f"{prefix}{sequence:03d}"


def _create_batch_directory() -> tuple[str, Path]:
    """Collision-safe batch directory creation."""
    with _batch_lock:
        for _ in range(50):
            batch_id = _next_batch_id()
            batch_dir = DATA_DIR / "batches" / batch_id
            if not batch_dir.exists():
                batch_dir.mkdir(parents=True, exist_ok=False)
                return batch_id, batch_dir
        batch_id = f"AV-{datetime.now().strftime('%Y%m%d')}-{uuid4().hex[:6]}"
        batch_dir = DATA_DIR / "batches" / batch_id
        batch_dir.mkdir(parents=True, exist_ok=True)
        return batch_id, batch_dir


def _mock_grains(ground_truth: dict) -> list[dict]:
    grains = []
    for source in ground_truth["grains"]:
        length = float(source["true_length_mm"])
        width = float(source["true_width_mm"])
        label = source["label"]
        low_confidence = source["id"] % 37 == 0
        center_x, center_y = source["center"]
        box_width = length / 0.12
        box_height = width / 0.12
        grains.append(
            {
                "id": source["id"],
                "bbox": [
                    round(center_x - box_width / 2, 1),
                    round(center_y - box_height / 2, 1),
                    round(box_width, 1),
                    round(box_height, 1),
                ],
                "center": [center_x, center_y],
                "length_mm": length,
                "width_mm": width,
                "lb_ratio": round(length / max(width, 0.01), 2),
                "mean_rgb": [228, 221, 201],
                "chalk_fraction": 0.65 if label == "chalky" else 0.04,
                "label": label,
                "confidence": 0.58 if low_confidence else 0.96,
                "low_confidence": low_confidence,
                "reason": "SIMULATED MOCK DATA — Not a genuine physical measurement.",
            }
        )
    return grains


def is_mock_mode_enabled() -> bool:
    """Determine if mock mode is explicitly and safely permitted.

    Mock mode is strictly OFF by default (R-07). It is only permitted when
    AGRIVISIO_ENV=development is explicitly configured AND MOCK=1.
    If AGRIVISIO_ENV=production, mock mode is strictly prohibited.
    """
    env = os.getenv("AGRIVISIO_ENV", "").strip().lower()
    mock_flag = os.getenv("MOCK", "0").strip().lower()
    if mock_flag in ("1", "true", "yes"):
        if env == "production":
            raise HTTPException(
                status_code=403,
                detail="Security Violation: Mock simulation mode is strictly prohibited in production environments.",
            )
        if env != "development":
            raise HTTPException(
                status_code=403,
                detail="Mock simulation mode requires explicit development environment (set AGRIVISIO_ENV=development and MOCK=1).",
            )
        return True
    return False

def _make_mock_batch(request: ScanRequest) -> dict:
    # Enforce strict mock mode guard (R-07)
    if not is_mock_mode_enabled():
        raise HTTPException(
            status_code=403,
            detail="Mock simulation mode requires explicit development environment (set AGRIVISIO_ENV=development and MOCK=1).",
        )

    batch_id, batch_dir = _create_batch_directory()
    scene = make_scene(
        seed=(
            request.seed
            if request.seed is not None
            else int(uuid4().int % 2_000_000_000)
        ),
        n_grains=request.n_grains,
        lighting=request.lighting,
        out_dir=str(batch_dir),
    )
    truth = json.loads(
        Path(scene["ground_truth_path"]).read_text(encoding="utf-8")
    )
    calibrated = calibrate(
        scene["photo_path"],
        scene["card_patches"],
        scene["card_true_rgb"],
        str(batch_dir / "calibrated.jpg"),
    )
    annotated = cv2.imread(calibrated["corrected_path"])
    grains = _mock_grains(truth)
    label_colors = {
        "good": (80, 170, 90),
        "broken": (45, 145, 220),
        "chalky": (210, 135, 85),
        "discolored": (90, 95, 205),
    }
    for grain in grains:
        x, y = (int(value) for value in grain["center"])
        cv2.circle(annotated, (x, y), 20, label_colors[grain["label"]], 3)
    cv2.imwrite(str(batch_dir / "annotated.jpg"), annotated)

    counts = {
        label: sum(grain["label"] == label for grain in grains)
        for label in LABELS
    }
    low_confidence_count = sum(bool(grain["low_confidence"]) for grain in grains)
    mean_confidence = mean(grain["confidence"] for grain in grains) if grains else 0
    total = len(grains)
    lengths = [grain["length_mm"] for grain in grains]
    widths = [grain["width_mm"] for grain in grains]
    percent = {
        label: round(count / total * 100, 1) if total else 0
        for label, count in counts.items()
    }
    base_url = f"/files/batches/{batch_id}"

    summary = compute_batch_summary(
        grains,
        counts=counts,
        percent=percent,
        total=total,
    )

    calibration_meta = {
        "calibration_status": "SIMULATED",
        "mm_per_pixel": ESTIMATED_MM_PER_PIXEL,
        "patch_error_before": calibrated["patch_error_before"],
        "patch_error_after": calibrated["patch_error_after"],
    }

    fingerprint = compute_batch_fingerprint(
        counts=counts,
        summary=summary,
        calibration=calibration_meta,
        labels=LABELS,
    )

    batch = {
        "batch_id": batch_id,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "sample_name": request.sample_name.strip(),
        "variety": request.variety.strip(),
        "lighting": request.lighting,
        "simulated": True,
        "is_mock": True,
        "measurement_status": "SIMULATED",
        "watermark": "MOCK DATA — NOT A REAL MEASUREMENT",
        "images": {
            "raw": f"{base_url}/photo.jpg",
            "calibrated": f"{base_url}/calibrated.jpg",
            "annotated": f"{base_url}/annotated.jpg",
        },
        "calibration": calibration_meta,
        "grains": grains,
        "summary": summary,
        "fingerprint": fingerprint,
        "validation": {
            "accuracy": None,
            "per_class": {
                label: {"precision": None, "recall": None}
                for label in LABELS
            },
            "confusion_matrix": [[0 for _ in LABELS] for _ in LABELS],
            "labels": LABELS,
            "length_mae_mm": None,
            "note": "MOCK DATA — NOT A REAL MEASUREMENT",
        },
    }
    try:
        save_batch(batch, DATABASE_PATH)
    except Exception:
        import shutil
        shutil.rmtree(batch_dir, ignore_errors=True)
        raise

    try:
        (batch_dir / "batch.json").write_text(json.dumps(batch, indent=2), encoding="utf-8")
    except Exception as write_err:
        LOGGER.warning("Could not write recovery batch.json for %s: %s", batch_id, write_err)

    return batch


def _make_real_batch(request: ScanRequest) -> dict:
    batch_id, batch_dir = _create_batch_directory()
    scene = make_scene(
        seed=(
            request.seed
            if request.seed is not None
            else int(uuid4().int % 2_000_000_000)
        ),
        n_grains=request.n_grains,
        lighting=request.lighting,
        out_dir=str(batch_dir),
    )
    calibrated = calibrate(
        scene["photo_path"],
        scene["card_patches"],
        scene["card_true_rgb"],
        str(batch_dir / "calibrated.jpg"),
    )
    analysis = analyze_image(
        calibrated["corrected_path"],
        scene["mm_per_pixel"],
        str(batch_dir),
    )
    validation = compare(scene["ground_truth_path"], analysis["grains"])

    grains = analysis["grains"]
    counts = {
        label: sum(grain["label"] == label for grain in grains)
        for label in LABELS
    }
    total = len(grains)
    lengths = [grain["length_mm"] for grain in grains]
    widths = [grain["width_mm"] for grain in grains]
    percent = {
        label: round(count / total * 100, 1) if total else 0
        for label, count in counts.items()
    }
    base_url = f"/files/batches/{batch_id}"
    public_image_urls = {
        "raw": f"{base_url}/photo.jpg",
        "calibrated": f"{base_url}/calibrated.jpg",
        "annotated": f"{base_url}/annotated.jpg",
    }

    summary = compute_batch_summary(
        grains,
        counts=counts,
        percent=percent,
        total=total,
    )

    calibration_meta = {
        "calibration_status": "CHAMBER_CALIBRATED",
        "mm_per_pixel": round(scene["mm_per_pixel"], 5),
        "calibration_reference_type": "12_PATCH_COLOR_TARGET",
        "patch_error_before": calibrated["patch_error_before"],
        "patch_error_after": calibrated["patch_error_after"],
    }

    photo_bytes = Path(scene["photo_path"]).read_bytes() if Path(scene["photo_path"]).is_file() else None
    fingerprint = compute_batch_fingerprint(
        counts=counts,
        summary=summary,
        calibration=calibration_meta,
        image_bytes=photo_bytes,
        labels=LABELS,
    )

    batch = {
        "batch_id": batch_id,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "sample_name": request.sample_name.strip(),
        "variety": request.variety.strip(),
        "lighting": request.lighting,
        "simulated": True,
        "is_mock": False,
        "measurement_status": "SIMULATED_CHAMBER",
        "images": public_image_urls,
        "calibration": calibration_meta,
        "grains": grains,
        "summary": summary,
        "fingerprint": fingerprint,
        "validation": validation,
    }
    try:
        save_batch(batch, DATABASE_PATH)
    except Exception:
        import shutil
        shutil.rmtree(batch_dir, ignore_errors=True)
        raise

    try:
        (batch_dir / "batch.json").write_text(json.dumps(batch, indent=2), encoding="utf-8")
    except Exception as write_err:
        LOGGER.warning("Could not write recovery batch.json for %s: %s", batch_id, write_err)

    return batch


def _make_uploaded_batch(
    image: np.ndarray,
    sample_name: str,
    variety: str,
    lighting: str,
    raw_bytes: bytes | None = None,
    calibration_mm_per_pixel: float | tuple[float, float] | None = None,
    reference_length_mm: float | None = None,
    reference_pixels: float | None = None,
    calibration_status: str | None = None,
    reference_type: str | None = None,
    scanner_dpi: int | float | tuple[float, float] | None = None,
    source_type: str = "UPLOADED_IMAGE",
) -> dict:
    """Analyze an uploaded photo using physical calibration workflow (F-06)."""
    # Validate effective calibration before creating batch directory or writing files (CR Finding 24)
    if calibration_mm_per_pixel is not None:
        if isinstance(calibration_mm_per_pixel, (tuple, list)):
            if len(calibration_mm_per_pixel) != 2:
                raise ValueError("calibration_mm_per_pixel must contain exactly 2 positive finite numbers.")
            for s in calibration_mm_per_pixel:
                if not isinstance(s, (int, float)) or s <= 0 or not np.isfinite(s):
                    raise ValueError("calibration_mm_per_pixel components must be positive finite numbers.")
            pixel_area = float(calibration_mm_per_pixel[0]) * float(calibration_mm_per_pixel[1])
        elif isinstance(calibration_mm_per_pixel, (int, float)):
            s = float(calibration_mm_per_pixel)
            if s <= 0 or not np.isfinite(s):
                raise ValueError("calibration_mm_per_pixel must be a positive finite number.")
            pixel_area = s * s
        else:
            raise ValueError(f"Invalid type for calibration_mm_per_pixel: {type(calibration_mm_per_pixel).__name__}")

        if pixel_area <= 0 or not np.isfinite(pixel_area) or pixel_area < 1e-12:
            raise ValueError("calibration_mm_per_pixel produces an unusable or non-finite pixel area resolution.")

    if reference_length_mm is not None or reference_pixels is not None:
        if reference_length_mm is None or reference_pixels is None:
            raise ValueError("Both reference_length_mm and reference_pixels must be provided together.")
        if reference_length_mm <= 0 or not np.isfinite(reference_length_mm):
            raise ValueError("reference_length_mm must be a positive finite number.")
        if reference_pixels <= 0 or not np.isfinite(reference_pixels):
            raise ValueError("reference_pixels must be a positive finite number.")
        ref_scale = reference_length_mm / reference_pixels
        ref_area = ref_scale * ref_scale
        if ref_area <= 0 or not np.isfinite(ref_area) or ref_area < 1e-12:
            raise ValueError("Physical reference calibration produces an unusable or non-finite pixel area resolution.")

    batch_id, batch_dir = _create_batch_directory()
    legacy_dir = DATA_DIR / batch_id
    try:
        ext = ".jpg"
        if raw_bytes:
            if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
                ext = ".png"
            elif len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
                ext = ".webp"
        raw_filename = f"uploaded-photo{ext}"
        calibrated_filename = f"calibrated{ext}"
        raw_path = batch_dir / raw_filename
        calibrated_path = batch_dir / calibrated_filename
        if raw_bytes is not None:
            raw_path.write_bytes(raw_bytes)
            calibrated_path.write_bytes(raw_bytes)
        else:
            if not cv2.imwrite(str(raw_path), image) or not cv2.imwrite(str(calibrated_path), image):
                raise OSError("The uploaded photo could not be saved.")

        # Physical Calibration Workflow:
        # Completely remove tray color and sample/variety name guessing
        status = "UNCALIBRATED"
        ref_type = "NONE"
        ref_length = None

        if (reference_length_mm is not None and reference_pixels is None) or (
            reference_length_mm is None and reference_pixels is not None
        ):
            raise ValueError(
                "Both reference_length_mm and reference_pixels must be provided together for physical reference calibration."
            )

        if reference_length_mm is not None and reference_pixels is not None:
            if reference_length_mm <= 0 or reference_pixels <= 0 or not np.isfinite(reference_length_mm) or not np.isfinite(reference_pixels):
                raise ValueError("Reference dimensions must be greater than zero.")
            scale_mm_per_pixel = float(reference_length_mm) / float(reference_pixels)
            status = "CALIBRATED"
            ref_type = "PHYSICAL_REFERENCE_OBJECT"
            ref_length = float(reference_length_mm)
            estimate_note = f"Calibrated with physical reference ({ref_length:.1f} mm): {scale_mm_per_pixel:.4f} mm/pixel. "
        elif calibration_status is not None and reference_type is not None:
            status = calibration_status
            ref_type = reference_type
            scale_mm_per_pixel = (
                calibration_mm_per_pixel
                if calibration_mm_per_pixel is not None
                else ESTIMATED_MM_PER_PIXEL
            )
            if status == "CALIBRATED":
                if ref_type == "FLATBED_SCANNER_300DPI":
                    estimate_note = "Calibrated flatbed scanner at 300 DPI (0.08467 mm/pixel). "
                else:
                    scale_disp = (
                        f"{scale_mm_per_pixel[0]:.4f}x{scale_mm_per_pixel[1]:.4f}"
                        if isinstance(scale_mm_per_pixel, (tuple, list))
                        else f"{scale_mm_per_pixel:.4f}"
                    )
                    estimate_note = f"Calibrated {ref_type}: {scale_disp} mm/pixel. "
            else:
                estimate_note = f"Unverified scanner resolution; assumed scale {ESTIMATED_MM_PER_PIXEL} mm/pixel (not calibrated). "
        elif calibration_mm_per_pixel is not None:
            if isinstance(calibration_mm_per_pixel, (tuple, list)):
                if len(calibration_mm_per_pixel) != 2 or any(s <= 0 or not np.isfinite(s) for s in calibration_mm_per_pixel):
                    raise ValueError("calibration_mm_per_pixel tuple/list must contain exactly 2 positive finite numbers.")
                scale_mm_per_pixel = (float(calibration_mm_per_pixel[0]), float(calibration_mm_per_pixel[1]))
                scale_disp = f"{scale_mm_per_pixel[0]:.4f}x{scale_mm_per_pixel[1]:.4f}"
            else:
                if calibration_mm_per_pixel <= 0 or not np.isfinite(calibration_mm_per_pixel):
                    raise ValueError("calibration_mm_per_pixel must be greater than zero.")
                scale_mm_per_pixel = float(calibration_mm_per_pixel)
                scale_disp = f"{scale_mm_per_pixel:.4f}"
            status = "CALIBRATED"
            ref_type = "DIRECT_SCALE_INPUT"
            estimate_note = f"Calibrated scale: {scale_disp} mm/pixel. "
        else:
            scale_mm_per_pixel = ESTIMATED_MM_PER_PIXEL
            status = "UNCALIBRATED"
            ref_type = "DEFAULT_ESTIMATE"
            estimate_note = "Estimated size; assumed scale 0.12 mm/pixel (not calibrated). "

        analysis = analyze_uploaded_image(str(calibrated_path), scale_mm_per_pixel, str(batch_dir))
        grains = analysis["grains"]
        for grain in grains:
            grain["reason"] = estimate_note + grain["reason"]

        counts = {
            label: sum(grain["label"] == label for grain in grains)
            for label in LABELS
        }
        total = len(grains)
        lengths = [grain["length_mm"] for grain in grains]
        widths = [grain["width_mm"] for grain in grains]
        percent = {
            label: round(count / total * 100, 1) if total else 0
            for label, count in counts.items()
        }
        base_url = f"/files/batches/{batch_id}"

        summary = compute_batch_summary(
            grains,
            counts=counts,
            percent=percent,
            total=total,
        )

        if isinstance(scale_mm_per_pixel, (tuple, list)):
            meta_scale = float((scale_mm_per_pixel[0] + scale_mm_per_pixel[1]) / 2.0)
        else:
            meta_scale = float(scale_mm_per_pixel)

        calibration_meta = {
            "calibration_status": status,
            "mm_per_pixel": meta_scale,
            "calibration_reference_type": ref_type,
            "calibration_reference_length_mm": ref_length,
            "calibration_timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
            "measurement_source": source_type,
            "source_type": source_type,
            "scanner_dpi": scanner_dpi,
            "patch_error_before": None,
            "patch_error_after": None,
        }
        if isinstance(scale_mm_per_pixel, (tuple, list)):
            calibration_meta["mm_per_pixel_x"] = float(scale_mm_per_pixel[0])
            calibration_meta["mm_per_pixel_y"] = float(scale_mm_per_pixel[1])

        fingerprint = compute_batch_fingerprint(
            counts=counts,
            summary=summary,
            calibration=calibration_meta,
            image_bytes=raw_bytes,
            labels=LABELS,
        )

        batch = {
            "batch_id": batch_id,
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "sample_name": sample_name.strip(),
            "variety": variety.strip(),
            "lighting": lighting,
            "simulated": False,  # Uploaded real photographs are NOT simulated
            "is_mock": False,
            "measurement_status": "REAL_IMAGE_MEASUREMENT",
            "images": {
                "raw": f"{base_url}/{raw_filename}",
                "calibrated": f"{base_url}/{calibrated_filename}",
                "annotated": f"{base_url}/annotated.jpg",
            },
            "calibration": calibration_meta,
            "grains": grains,
            "summary": summary,
            "fingerprint": fingerprint,
            "validation": {
                "accuracy": None,
                "per_class": {
                    label: {"precision": None, "recall": None}
                    for label in LABELS
                },
                "confusion_matrix": [[0 for _ in LABELS] for _ in LABELS],
                "labels": LABELS,
                "length_mae_mm": None,
            },
        }
        # Persist to database first; only make eligible for disk recovery after persistence succeeds
        save_batch(batch, DATABASE_PATH)
    except Exception:
        import shutil
        shutil.rmtree(batch_dir, ignore_errors=True)
        shutil.rmtree(legacy_dir, ignore_errors=True)
        raise

    # Write to standardized batch directory only after database persistence succeeds
    try:
        (batch_dir / "batch.json").write_text(json.dumps(batch, indent=2), encoding="utf-8")
        # Backward compatibility: write copy to DATA_DIR / batch_id
        legacy_dir.mkdir(parents=True, exist_ok=True)
        (legacy_dir / "batch.json").write_text(json.dumps(batch, indent=2), encoding="utf-8")
    except Exception as write_err:
        LOGGER.warning("Could not write recovery batch.json for %s: %s", batch_id, write_err)

    return batch


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        _load_model()
    except Exception:
        pass

    # Print a fresh, one-time bootstrap URL or secret to server console at startup (T-01)
    ensure_active_bootstrap_secret(print_console=True, reason="server startup")

    # Validate custom CORS configuration at startup (S-06)
    raw_cors = os.getenv("AGRIVISIO_ALLOWED_ORIGINS")
    if raw_cors:
        active_origins = parse_and_validate_allowed_origins(raw_cors)
        for middleware in getattr(app, "user_middleware", []):
            if getattr(middleware, "cls", None) == CORSMiddleware:
                middleware.options["allow_origins"] = active_origins
        current = getattr(app, "middleware_stack", None)
        while current is not None:
            if isinstance(current, CORSMiddleware):
                current.allow_origins = active_origins
                if hasattr(current, "compile_allow_origins"):
                    current.compile_allow_origins(origins=active_origins)
                break
            current = getattr(current, "app", None)

    stop_event = asyncio.Event()

    async def _auto_refresh_loop():
        while not stop_event.is_set():
            try:
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=2.0)
                    break
                except asyncio.TimeoutError:
                    pass
                if stop_event.is_set():
                    break
                active = get_active_bootstrap_secret()
                if active is None:
                    ensure_active_bootstrap_secret(print_console=True, reason="previous secret expired")
            except asyncio.CancelledError:
                break
            except Exception:
                pass

    loop_task = asyncio.create_task(_auto_refresh_loop())
    try:
        yield
    finally:
        stop_event.set()
        loop_task.cancel()
        try:
            await loop_task
        except (asyncio.CancelledError, Exception):
            pass


app = FastAPI(title="AgriVisio - Precision Optical Grain Assessment", lifespan=lifespan)

# Restrict CORS to trusted local origins (S-06)
DEFAULT_TRUSTED_ORIGINS = [
    "http://127.0.0.1:8000",
    "http://localhost:8000",
    "http://127.0.0.1",
    "http://localhost",
    "app://agrivisio",
]


def parse_and_validate_allowed_origins(raw_origins: str | None = None) -> list[str]:
    """Parse, validate, and filter custom CORS origins from AGRIVISIO_ALLOWED_ORIGINS (S-06).

    - Outright rejects wildcard '*' or any wildcard patterns to prevent arbitrary cross-origin access.
    - Drops empty values and duplicate origins.
    - Fails loudly with logging when invalid or wildcard values are supplied.
    """
    raw = raw_origins if raw_origins is not None else os.getenv("AGRIVISIO_ALLOWED_ORIGINS", "")
    trusted = list(DEFAULT_TRUSTED_ORIGINS)
    seen = set(trusted)

    if raw:
        for item in raw.split(","):
            clean = item.strip()
            if not clean:
                continue
            if clean == "*" or "*" in clean:
                LOGGER.error(
                    "CORS configuration error: rejected wildcard origin '%s' in AGRIVISIO_ALLOWED_ORIGINS. "
                    "Wildcard CORS origins are strictly prohibited to prevent cross-origin data theft.",
                    clean,
                )
                continue
            if not (clean.startswith("http://") or clean.startswith("https://") or clean.startswith("app://")):
                LOGGER.error(
                    "CORS configuration error: rejected invalid origin '%s' in AGRIVISIO_ALLOWED_ORIGINS. "
                    "Origins must specify protocol (http://, https://, or app://).",
                    clean,
                )
                continue
            if clean in seen:
                LOGGER.info("Dropped duplicate CORS origin: %s", clean)
                continue
            seen.add(clean)
            trusted.append(clean)
            LOGGER.info("Configured custom CORS allowed origin: %s", clean)
    return trusted


trusted_origins = parse_and_validate_allowed_origins()

app.add_middleware(
    CORSMiddleware,
    allow_origins=trusted_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.middleware("http")
async def enforce_request_body_size_limit(request: Request, call_next):
    """
    Enforces upload byte limit before multipart body parsing and temporary disk spooling.
    Deployment / Ingress Note: Reverse proxies (e.g. Nginx client_max_body_size 10M, Caddy, Cloudflare)
    must also enforce a 10 MB request limit at the edge to protect network bandwidth before traffic reaches ASGI.
    """
    max_body_bytes = UPLOAD_MAX_BYTES + 65536
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > max_body_bytes:
                return JSONResponse(
                    status_code=413,
                    content={"detail": "Photo must be 10 MB or smaller."},
                )
        except (ValueError, TypeError):
            pass

    if request.url.path in ("/api/batches/upload", "/api/scan", "/api/scan/upload"):
        bytes_received = 0
        original_receive = request.receive

        async def limited_receive():
            nonlocal bytes_received
            message = await original_receive()
            if message.get("type") == "http.request":
                body = message.get("body", b"")
                bytes_received += len(body)
                if bytes_received > max_body_bytes:
                    raise HTTPException(status_code=413, detail="Photo must be 10 MB or smaller.")
            return message

        request._receive = limited_receive

    return await call_next(request)


@app.middleware("http")
async def add_security_and_session_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "SAMEORIGIN"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["X-XSS-Protection"] = "1; mode=block"
    response.headers["Permissions-Policy"] = "geolocation=(), microphone=(), camera=(), payment=(), usb=()"
    response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
    response.headers["Cross-Origin-Resource-Policy"] = "same-origin"

    if request.url.scheme == "https" or os.getenv("AGRIVISIO_ENFORCE_HTTPS") == "1":
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"

    path = request.url.path
    if path in ("/docs", "/redoc", "/openapi.json"):
        # Swagger UI and ReDoc require CDN assets for interactive documentation UI
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
            "worker-src 'self' blob:; "
            "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net https://fonts.googleapis.com; "
            "font-src 'self' https://fonts.gstatic.com data:; "
            "img-src 'self' data: blob: https://fastapi.tiangolo.com; "
            "connect-src 'self' http://127.0.0.1:* http://localhost:*; "
            "object-src 'none'; "
            "base-uri 'self'; "
            "frame-ancestors 'none';"
        )
    else:
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "script-src 'self' 'unsafe-inline'; "
            "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
            "font-src 'self' https://fonts.gstatic.com data:; "
            "img-src 'self' data: blob:; "
            "connect-src 'self' http://127.0.0.1:* http://localhost:*; "
            "object-src 'none'; "
            "base-uri 'self'; "
            "frame-ancestors 'none';"
        )
    if path == "/" or path.endswith((".html", ".css", ".js")):
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
        # S-01: Static resource requests must NEVER issue authentication cookies or grant sessions.
    return response


_last_heartbeat_time = time.time()
_has_received_heartbeat = False


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "service": "AgriVisio Precision Optical Grain Assessment"}


class BootstrapRequest(BaseModel):
    bootstrap_secret: str = Field(min_length=16, max_length=128)


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.@-]{1,64}$")
    password: str = Field(min_length=8, max_length=128)


@app.post("/api/auth/login")
def login(req: LoginRequest, request: Request, response: Response):
    """Authenticate with username and bcrypt-hashed password, with lockouts and rate limits."""
    check_login_rate_limit(request, req.username)

    user = get_user_by_username(req.username, DATABASE_PATH)
    if not user:
        record_failed_login_attempt(request, req.username)
        raise HTTPException(status_code=401, detail="Invalid username or password.")

    # Check account lockout
    now = time.time()
    if user.get("locked_until", 0) > now:
        remaining_secs = int(user["locked_until"] - now)
        raise HTTPException(
            status_code=423,
            detail=f"Account locked due to multiple failed login attempts. Try again in {remaining_secs}s.",
        )

    if not verify_password(req.password, user["password_hash"]):
        record_failed_login_attempt(request, req.username)
        attempts, locked = record_failed_login(req.username, DATABASE_PATH)
        if locked:
            raise HTTPException(
                status_code=423,
                detail="Account locked due to 5 consecutive failed login attempts. Try again in 300s.",
            )
        raise HTTPException(status_code=401, detail="Invalid username or password.")

    record_successful_login(req.username, DATABASE_PATH)
    session_token = secrets.token_hex(32)
    _user_sessions[session_token] = {
        "user_id": user["user_id"],
        "username": user["username"],
        "role": user["role"],
        "created_at": time.time(),
    }

    is_secure = request.url.scheme == "https" or os.getenv("AGRIVISIO_ENFORCE_HTTPS") == "1"
    response.set_cookie(
        key="agrivisio_session",
        value=session_token,
        httponly=True,
        samesite="lax",
        secure=is_secure,
        path="/",
        max_age=86400,
    )
    return {
        "status": "authenticated",
        "username": user["username"],
        "role": user["role"],
        "session_token": session_token,
    }


@app.post("/api/auth/bootstrap")
def exchange_bootstrap_secret(req: BootstrapRequest, request: Request, response: Response):
    """Exchange a single-use bootstrap secret for an authenticated session (R-02).

    Prevents arbitrary loopback callers from obtaining tokens. Secret expires in 300s
    and cannot be reused. Enforces strict login rate limits on failed attempts.
    """
    check_login_rate_limit(request, "bootstrap")
    secret = req.bootstrap_secret.strip()
    if not consume_bootstrap_secret(secret):
        record_failed_login_attempt(request, "bootstrap")
        raise HTTPException(
            status_code=401,
            detail="Invalid, expired, or previously consumed bootstrap secret.",
        )

    token = get_or_create_api_token()
    is_secure = request.url.scheme == "https" or os.getenv("AGRIVISIO_ENFORCE_HTTPS") == "1"
    response.set_cookie(
        key="agrivisio_session",
        value=token,
        httponly=True,
        samesite="lax",
        secure=is_secure,
        path="/",
        max_age=86400,
    )
    # S-01 / S-02: Never disclose the master token in HTTP response bodies
    return {"status": "authenticated"}


@app.get("/api/auth/status")
def auth_status(request: Request):
    """Check whether the current caller possesses a valid authenticated session (T-01)."""
    expected = get_or_create_api_token()
    cookie_token = request.cookies.get("agrivisio_session")
    if cookie_token and secrets.compare_digest(cookie_token.strip(), expected):
        return {"authenticated": True}
    token_header = request.headers.get("x-agrivisio-token")
    if token_header and secrets.compare_digest(token_header.strip(), expected):
        return {"authenticated": True}
    auth_header = request.headers.get("authorization")
    if auth_header and auth_header.startswith("Bearer "):
        if secrets.compare_digest(auth_header[7:].strip(), expected):
            return {"authenticated": True}
    return {"authenticated": False}


@app.post("/api/auth/logout")
def logout(response: Response):
    """Terminate the authenticated session and clear the session cookie (R-02)."""
    response.delete_cookie(
        key="agrivisio_session",
        path="/",
        httponly=True,
        samesite="lax",
    )
    return {"status": "logged_out"}


@app.post("/api/heartbeat")
def record_heartbeat(request: Request):
    check_rate_limit(request)
    global _last_heartbeat_time, _has_received_heartbeat
    _last_heartbeat_time = time.time()
    _has_received_heartbeat = True
    return {"status": "alive"}


@app.get("/api/heartbeat/status")
def get_heartbeat_status(request: Request):
    check_rate_limit(request)
    seconds_since = round(time.time() - _last_heartbeat_time, 2)
    is_active = _has_received_heartbeat and (seconds_since < 30.0)
    return {
        "active": is_active,
        "seconds_since_last": seconds_since,
    }


@app.post("/api/scan")
def scan(
    request_data: ScanRequest,
    req: Request,
    auth: str = Depends(verify_api_token),
):
    check_rate_limit(req)
    try:
        if is_mock_mode_enabled():
            return _make_mock_batch(request_data)
        return _make_real_batch(request_data)
    except HTTPException:
        raise
    except Exception as exc:
        LOGGER.exception("Scan processing error: %s", exc)
        return JSONResponse(
            status_code=500,
            content={
                "error": "scan_failed",
                "detail": "The scan could not be completed. Please try again.",
            },
        )


@app.post("/api/scan/upload")
async def scan_uploaded_photo(
    req: Request,
    image: UploadFile = File(...),
    sample_name: str = Form(...),
    variety: str = Form(...),
    lighting: str = Form(...),
    calibration_mm_per_pixel: float | None = Form(None),
    reference_length_mm: float | None = Form(None),
    reference_pixels: float | None = Form(None),
    auth: str = Depends(verify_api_token),
):
    check_rate_limit(req)
    if not sample_name.strip() or len(sample_name.strip()) > 80:
        raise HTTPException(
            status_code=422, detail="Sample name must contain 1 to 80 characters."
        )
    if not variety.strip() or len(variety.strip()) > 80:
        raise HTTPException(
            status_code=422, detail="Rice variety must contain 1 to 80 characters."
        )
    if lighting not in {"ring_light", "daylight", "tube_light"}:
        raise HTTPException(status_code=422, detail="Unknown lighting profile.")

    if (reference_length_mm is not None and reference_pixels is None) or (
        reference_length_mm is None and reference_pixels is not None
    ):
        raise HTTPException(
            status_code=422,
            detail="Both reference_length_mm and reference_pixels must be provided together for physical reference calibration.",
        )
    if reference_length_mm is not None and reference_pixels is not None:
        if (
            reference_length_mm <= 0
            or reference_length_mm > 10000.0
            or reference_pixels <= 0
            or reference_pixels > 100000.0
            or not np.isfinite(reference_length_mm)
            or not np.isfinite(reference_pixels)
        ):
            raise HTTPException(
                status_code=422,
                detail="Reference dimensions must be greater than zero and within valid physical bounds (max 10000 mm / 100000 px).",
            )
        ref_scale = reference_length_mm / reference_pixels
        ref_area = ref_scale * ref_scale
        if not np.isfinite(ref_scale) or not np.isfinite(ref_area) or ref_area < 1e-12:
            raise HTTPException(
                status_code=422, detail="Reference dimensions produce an unusable pixel area resolution."
            )
    if calibration_mm_per_pixel is not None:
        cal_area = calibration_mm_per_pixel * calibration_mm_per_pixel
        if (
            calibration_mm_per_pixel <= 0
            or calibration_mm_per_pixel > 100.0
            or not np.isfinite(calibration_mm_per_pixel)
            or not np.isfinite(cal_area)
            or cal_area < 1e-12
        ):
            raise HTTPException(
                status_code=422, detail="calibration_mm_per_pixel must be a usable positive finite number (max 100.0)."
            )

    await UPLOAD_CONCURRENCY_SEMAPHORE.acquire()
    worker_started = False
    try:
        contents = await image.read(UPLOAD_MAX_BYTES + 1)
        if len(contents) > UPLOAD_MAX_BYTES:
            raise HTTPException(
                status_code=413, detail="Photo must be 10 MB or smaller."
            )

        # Pre-decode header validation and decompression bomb protection (Prompt 4)
        try:
            width, height, img_fmt = validate_image_header(
                contents, max_bytes=UPLOAD_MAX_BYTES, max_pixels=UPLOAD_MAX_PIXELS
            )
        except OversizedFileError as exc:
            raise HTTPException(status_code=413, detail="Photo must be 10 MB or smaller.") from exc
        except DecompressionBombError as exc:
            raise HTTPException(
                status_code=413, detail="Photo dimensions must be 20 megapixels or smaller."
            ) from exc
        except (UnsupportedFormatError, CorruptImageError) as exc:
            raise HTTPException(
                status_code=422, detail="Choose a valid JPEG, PNG, or WebP photo."
            ) from exc

        # Safe decoding and analysis under concurrency semaphore outside the event loop
        def _worker_task() -> dict:
            decoded = cv2.imdecode(np.frombuffer(contents, dtype=np.uint8), cv2.IMREAD_COLOR)
            if decoded is None:
                raise HTTPException(
                    status_code=422, detail="Choose a valid JPEG, PNG, or WebP photo."
                )

            return _make_uploaded_batch(
                decoded,
                sample_name,
                variety,
                lighting,
                raw_bytes=contents,
                calibration_mm_per_pixel=calibration_mm_per_pixel,
                reference_length_mm=reference_length_mm,
                reference_pixels=reference_pixels,
            )

        loop = asyncio.get_running_loop()
        future = loop.run_in_executor(None, _worker_task)
        worker_started = True

        def _on_worker_done(f):
            try:
                # Consume any exception if request was cancelled and no longer awaiting result
                f.exception()
            except Exception:
                pass
            finally:
                UPLOAD_CONCURRENCY_SEMAPHORE.release()

        # Hold permit until the executor thread finishes, including on request cancellation
        future.add_done_callback(_on_worker_done)

        return await asyncio.shield(future)
    except HTTPException:
        raise
    except Exception as exc:
        LOGGER.exception("Uploaded photo analysis error: %s", exc)
        return JSONResponse(
            status_code=500,
            content={
                "error": "scan_failed",
                "detail": "The uploaded photo could not be analyzed. Please check the image and try again.",
            },
        )
    finally:
        if not worker_started:
            UPLOAD_CONCURRENCY_SEMAPHORE.release()
        await image.close()


@app.post("/api/scan/hardware")
def scan_hardware(
    request_data: ScanHardwareRequest,
    req: Request,
    auth: str = Depends(verify_api_token),
):
    """Acquire photo from attached flatbed scanner and perform grain assessment."""
    check_rate_limit(req)

    clean_sample_name = request_data.sample_name.strip()
    clean_variety = request_data.variety.strip()
    if not clean_sample_name or len(clean_sample_name) > 80:
        raise HTTPException(status_code=422, detail="Sample name must contain 1 to 80 characters.")
    if not clean_variety or len(clean_variety) > 80:
        raise HTTPException(status_code=422, detail="Rice variety must contain 1 to 80 characters.")

    # Platform & environment support check
    if not is_hardware_scan_supported():
        return JSONResponse(
            status_code=501,
            content={
                "error": "hardware_scan_unsupported",
                "detail": "Direct hardware scanning requires a local Windows environment with an attached WIA-compatible scanner.",
            },
        )

    # Remote access guard: reject non-loopback hardware scan triggers
    client_host = req.client.host if req.client else "127.0.0.1"
    if client_host not in ("127.0.0.1", "::1", "localhost", "testclient"):
        return JSONResponse(
            status_code=403,
            content={
                "error": "hardware_scan_forbidden",
                "detail": "Hardware scanner acquisition is only permitted from local connections.",
            },
        )

    if request_data.calibration_mm_per_pixel is not None:
        cal_scale = request_data.calibration_mm_per_pixel
        cal_area = cal_scale * cal_scale
        if cal_scale <= 0 or not np.isfinite(cal_scale) or not np.isfinite(cal_area) or cal_area < 1e-12:
            raise HTTPException(
                status_code=422,
                detail="calibration_mm_per_pixel must be a usable positive finite number.",
            )

    try:
        image, raw_bytes = acquire_hardware_scan()
        calib = resolve_scanner_calibration(
            raw_bytes=raw_bytes,
            image=image,
            explicit_dpi=request_data.dpi,
            explicit_scale=request_data.calibration_mm_per_pixel,
        )
        return _make_uploaded_batch(
            image,
            clean_sample_name,
            clean_variety,
            request_data.lighting,
            raw_bytes=raw_bytes,
            calibration_mm_per_pixel=calib["mm_per_pixel"],
            calibration_status=calib["calibration_status"],
            reference_type=calib["calibration_reference_type"],
            scanner_dpi=calib["scanner_dpi"],
            source_type="FLATBED_SCANNER",
        )
    except ScannerNotFoundError as exc:
        LOGGER.warning("Hardware scanner acquisition failed: %s", exc)
        return JSONResponse(
            status_code=404,
            content={
                "error": "scanner_not_found",
                "detail": "No scanner detected. Connect a scanner or upload a photo instead.",
            },
        )
    except ScannerTimeoutError as exc:
        LOGGER.warning("Hardware scanner acquisition timed out: %s", exc)
        return JSONResponse(
            status_code=504,
            content={
                "error": "scan_timeout",
                "detail": "Scanner operation timed out. Please check the scanner and try again.",
            },
        )
    except ScannerOperationError as exc:
        LOGGER.error("Hardware scanner operation error: %s", exc)
        return JSONResponse(
            status_code=500,
            content={
                "error": "scan_failed",
                "detail": "Scanner operation failed. Please check the scanner connection and try again.",
            },
        )
    except Exception as exc:
        LOGGER.exception("Unexpected error during hardware scan: %s", exc)
        return JSONResponse(
            status_code=500,
            content={
                "error": "scan_failed",
                "detail": "The scan could not be completed. Please try again.",
            },
        )


def _get_sorted_batch_list() -> list[dict]:
    results = {}
    try:
        db_batches = list_batches(DATABASE_PATH)
    except Exception:
        db_batches = []
    for batch in db_batches:
        if isinstance(batch, dict) and batch.get("batch_id") and batch.get("created_at") is not None:
            results[batch["batch_id"]] = batch

    legacy_directory = DATA_DIR / "batches"
    disk_paths = list(legacy_directory.glob("AV-*/batch.json")) + list(legacy_directory.glob("AS-*/batch.json"))
    for path in disk_paths:
        # Skip reading and parsing recovery copies if this batch ID is already loaded from SQLite
        if path.parent.name in results:
            continue
        try:
            batch = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(batch, dict):
                continue
            b_id = batch.get("batch_id")
            c_at = batch.get("created_at")
            if not isinstance(b_id, str) or not b_id.strip():
                LOGGER.warning("Skipping recovery file %s with invalid batch_id: %r", path, b_id)
                continue
            if not isinstance(c_at, str) or not c_at.strip():
                LOGGER.warning("Skipping recovery file %s with invalid created_at: %r", path, c_at)
                continue
            results.setdefault(b_id, batch)
        except (OSError, json.JSONDecodeError, KeyError, UnicodeDecodeError) as err:
            LOGGER.warning("Skipping unreadable recovery file %s: %s", path, err)
            continue
    return sorted(
        results.values(),
        key=lambda b: (str(b.get("created_at")) if isinstance(b, dict) and b.get("created_at") is not None else ""),
        reverse=True,
    )


@app.get("/api/batches")
def batches(
    page: int | None = Query(None, ge=1),
    page_size: int | None = Query(None, ge=1, le=100),
    auth: Any = Depends(verify_api_token),
) -> Any:
    all_batches = _get_sorted_batch_list()
    is_p_int = isinstance(page, int)
    is_ps_int = isinstance(page_size, int)
    if is_p_int or is_ps_int:
        p = page if is_p_int else 1
        ps = page_size if is_ps_int else 20
        start = (p - 1) * ps
        end = start + ps
        return {
            "items": all_batches[start:end],
            "total": len(all_batches),
            "page": p,
            "page_size": ps,
            "total_pages": (len(all_batches) + ps - 1) // ps if all_batches else 1,
        }
    return all_batches[:100]


@app.get("/api/batches/{batch_id}")
def get_batch(
    batch_id: str,
    request: Request = None,
    auth: Any = Depends(verify_api_token),
) -> dict:
    if (
        not re.match(r"^[A-Za-z0-9_-]{1,128}$", batch_id)
        or Path(batch_id).name != batch_id
        or "/" in batch_id
        or "\\" in batch_id
        or ".." in batch_id
    ):
        raise HTTPException(status_code=404, detail="Batch not found")

    batch, owner = get_batch_with_owner(batch_id, DATABASE_PATH)
    if batch is None:
        path = DATA_DIR / "batches" / batch_id / "batch.json"
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    batch = data
                    owner = "admin"
            except (OSError, json.JSONDecodeError, KeyError):
                pass
        if batch is None:
            legacy_path = DATA_DIR / batch_id / "batch.json"
            if legacy_path.is_file():
                try:
                    data = json.loads(legacy_path.read_text(encoding="utf-8"))
                    if isinstance(data, dict):
                        batch = data
                        owner = "admin"
                except (OSError, json.JSONDecodeError, KeyError):
                    pass

    if batch is None or not isinstance(batch, dict) or not batch.get("batch_id"):
        raise HTTPException(status_code=404, detail="Batch not found")

    # IDOR Defense: Admin can access all batches; non-admin can only access own or admin public batches
    if request is not None:
        try:
            user_ctx = get_current_user_context(request)
            if user_ctx.get("role") != UserRole.ADMIN.value:
                if owner != "admin" and owner != user_ctx.get("username"):
                    raise HTTPException(
                        status_code=403,
                        detail="Forbidden: IDOR protection prevented access to batch belonging to another user.",
                    )
        except HTTPException as e:
            if e.status_code == 403:
                raise

    return batch


@app.get("/api/batches/{batch_id}/export")
def export_batch(
    batch_id: str,
    request: Request = None,
    auth: Any = Depends(verify_api_token),
):
    batch = get_batch(batch_id, request=request, auth=auth)
    if batch.get("is_mock"):
        raise HTTPException(
            status_code=400,
            detail="Mock batches cannot be exported as genuine grading certificates or measurement reports.",
        )
    safe_batch_id = "".join(c for c in batch_id if c.isalnum() or c in "-_")
    return JSONResponse(
        content=batch,
        headers={"Content-Disposition": f'attachment; filename="AgriVisio-Report-{safe_batch_id}.json"'},
    )


@app.post("/api/batches/{batch_id}/audio")
async def upload_batch_audio(
    batch_id: str,
    req: Request,
    audio: UploadFile = File(...),
    auth: Any = Depends(verify_api_token),
):
    """Attach an authenticated voice note to a batch sample, validating audio magic header and size."""
    check_voice_rate_limit(req)
    if (
        not re.match(r"^[A-Za-z0-9_-]{1,128}$", batch_id)
        or Path(batch_id).name != batch_id
        or "/" in batch_id
        or "\\" in batch_id
        or ".." in batch_id
    ):
        raise HTTPException(status_code=404, detail="Batch not found")

    user_ctx = get_current_user_context(req)
    if user_ctx.get("role") not in (UserRole.ADMIN.value, UserRole.OPERATOR.value):
        raise HTTPException(
            status_code=403,
            detail="Forbidden: Voice note uploads require admin or operator role.",
        )

    # Verify batch exists and IDOR permission
    get_batch(batch_id, request=req, auth=auth)

    try:
        raw_bytes = await audio.read(UPLOAD_MAX_AUDIO_BYTES + 1)
        if len(raw_bytes) > UPLOAD_MAX_AUDIO_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Audio file must be {UPLOAD_MAX_AUDIO_BYTES // (1024 * 1024)} MB or smaller.",
            )

        fmt, mime_type = validate_audio_header(raw_bytes, max_bytes=UPLOAD_MAX_AUDIO_BYTES)

        batch_dir = DATA_DIR / "batches" / batch_id
        batch_dir.mkdir(parents=True, exist_ok=True)
        filename = f"voice_note.{fmt.lower()}"
        audio_path = batch_dir / filename
        audio_path.write_bytes(raw_bytes)

        save_batch_audio_metadata(
            batch_id=batch_id,
            filename=filename,
            mime_type=mime_type,
            fmt=fmt,
            byte_size=len(raw_bytes),
            uploaded_by=user_ctx.get("username", "admin"),
            database_path=DATABASE_PATH,
        )

        return {
            "status": "audio_saved",
            "batch_id": batch_id,
            "format": fmt,
            "mime_type": mime_type,
            "byte_size": len(raw_bytes),
            "filename": filename,
        }
    except (OversizedAudioError, HTTPException):
        raise
    except UnsupportedAudioFormatError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except CorruptAudioError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        LOGGER.exception("Audio upload processing error: %s", exc)
        raise HTTPException(status_code=500, detail="Could not process audio voice note.")
    finally:
        await audio.close()


@app.get("/api/batches/{batch_id}/audio")
def get_batch_audio(
    batch_id: str,
    req: Request,
    auth: Any = Depends(verify_api_token),
):
    """Retrieve attached audio voice note for a batch sample."""
    if (
        not re.match(r"^[A-Za-z0-9_-]{1,128}$", batch_id)
        or Path(batch_id).name != batch_id
        or "/" in batch_id
        or "\\" in batch_id
        or ".." in batch_id
    ):
        raise HTTPException(status_code=404, detail="Batch not found")

    get_batch(batch_id, request=req, auth=auth)
    meta = get_batch_audio_metadata(batch_id, DATABASE_PATH)
    if not meta:
        raise HTTPException(status_code=404, detail="No audio voice note found for this batch.")

    audio_path = DATA_DIR / "batches" / batch_id / meta["filename"]
    if not audio_path.is_file():
        raise HTTPException(status_code=404, detail="Audio file not found on disk.")

    headers = {
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
        "Cache-Control": "private, max-age=86400",
    }
    return FileResponse(audio_path, media_type=meta["mime_type"], headers=headers)


class ProtectedDataFilesApp(StaticFiles):
    """Secure, authenticated, narrowly scoped file-serving app (R-01)."""

    ALLOWED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".json")
    BLOCKED_EXTENSIONS = (
        ".sqlite3", ".db", ".auth_token", ".py", ".pyc", ".joblib",
        ".env", ".key", ".pem", ".log", ".bat", ".cmd", ".ps1", ".sh",
        ".webm", ".mp4", ".exe", ".dll", ".ini",
    )

    def __init__(self, directory: Path):
        super().__init__(directory=str(directory), check_dir=False)

    async def get_response(self, path: str, scope):
        import urllib.parse
        from starlette.requests import Request

        # 1. Authenticate every /files request (R-01)
        req = Request(scope)
        expected = get_or_create_api_token()
        token_header = req.headers.get("x-agrivisio-token")
        auth_header = req.headers.get("authorization")
        cookie_token = req.cookies.get("agrivisio_session")

        authenticated = False
        if token_header and secrets.compare_digest(token_header.strip(), expected):
            authenticated = True
        elif auth_header and auth_header.startswith("Bearer "):
            bearer = auth_header[7:].strip()
            if secrets.compare_digest(bearer, expected):
                authenticated = True
        elif cookie_token and secrets.compare_digest(cookie_token.strip(), expected):
            authenticated = True

        if not authenticated:
            return Response("Unauthorized", status_code=401)

        # Dynamically follow DATA_DIR
        self.directory = str(DATA_DIR)

        raw_url_path = req.url.path
        decoded = urllib.parse.unquote(path)

        # 2. Strict traversal & encoding checks
        if (
            ".." in raw_url_path
            or "\0" in decoded
            or "\0" in path
        ):
            return Response("Access Denied", status_code=403)

        norm_parts = [p for p in decoded.replace("\\", "/").split("/") if p and p != "."]
        if any(p == ".." or p.startswith("..") or ":" in p for p in norm_parts):
            return Response("Access Denied", status_code=403)

        lower = decoded.lower()
        if lower.endswith(self.BLOCKED_EXTENSIONS):
            return Response("Access Denied", status_code=403)

        # 3. Narrow scoping (Additional 2): only allow valid batch files (.jpg, .jpeg, .png, .webp, .json)
        if not lower.endswith(self.ALLOWED_EXTENSIONS):
            return Response("Not Found", status_code=404)

        # Enforce strict batch directory scope: batches/<valid-batch-id>/... or legacy AV-.../AS-.../...
        is_scoped = False
        if norm_parts[0] == "batches" and len(norm_parts) >= 3:
            batch_id = norm_parts[1]
            if re.match(r"^[\w-]+$", batch_id):
                is_scoped = True
        elif (norm_parts[0].startswith("AV-") or norm_parts[0].startswith("AS-")) and len(norm_parts) >= 2:
            batch_id = norm_parts[0]
            if re.match(r"^(AV|AS)-[\w-]+$", batch_id):
                is_scoped = True

        if not is_scoped:
            return Response("Access Denied: Unscoped batch file access", status_code=403)

        # 4. Containment and symlink escape verification
        base_dir = Path(self.directory).resolve()
        try:
            target_path = (base_dir / Path(*norm_parts)).resolve()
        except Exception:
            return Response("Access Denied", status_code=403)

        if not str(target_path).startswith(str(base_dir) + os.path.sep) and target_path != base_dir:
            return Response("Access Denied", status_code=403)

        if not target_path.is_file():
            return Response("Not Found", status_code=404)

        ext = target_path.suffix.lower()
        media_type = {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".webp": "image/webp",
            ".json": "application/json",
        }.get(ext, "application/octet-stream")

        headers = {
            "X-Content-Type-Options": "nosniff",
            "X-Frame-Options": "DENY",
            "Cache-Control": "private, max-age=86400",
        }
        return FileResponse(target_path, media_type=media_type, headers=headers)


@app.exception_handler(StarletteHTTPException)
async def custom_http_exception_handler(request: Request, exc: StarletteHTTPException):
    accept = request.headers.get("accept", "")
    if "text/html" in accept and exc.status_code == 404:
        error_html = FRONTEND_DIR / "error.html"
        if error_html.is_file():
            return FileResponse(error_html, status_code=404, media_type="text/html", headers=exc.headers)
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail},
        headers=exc.headers,
    )


app.mount("/files", ProtectedDataFilesApp(directory=DATA_DIR), name="files")
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")


def get_api_token() -> str:
    """Helper for testing and local integration."""
    return get_or_create_api_token()
