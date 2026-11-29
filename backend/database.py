"""SQLite store for completed scan batches, user credentials, and security audit logs."""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Generator
from uuid import uuid4

import bcrypt


class UserRole(str, Enum):
    """Standardized Role-Based Access Control (RBAC) roles."""
    ADMIN = "admin"
    OPERATOR = "operator"
    VIEWER = "viewer"


def hash_password(plain_password: str) -> str:
    """Hash a password using bcrypt with 12 salt rounds."""
    if not plain_password or not isinstance(plain_password, str):
        raise ValueError("Password must be a non-empty string.")
    salt = bcrypt.gensalt(rounds=12)
    return bcrypt.hashpw(plain_password.encode("utf-8"), salt).decode("utf-8")


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a plain password against a bcrypt hash in constant time."""
    if not plain_password or not hashed_password:
        return False
    try:
        return bcrypt.checkpw(plain_password.encode("utf-8"), hashed_password.encode("utf-8"))
    except Exception:
        return False


@contextmanager
def _connect(database_path: Path) -> Generator[sqlite3.Connection, None, None]:
    database_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database_path, timeout=10)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA journal_mode=WAL;")
        connection.execute("PRAGMA synchronous=NORMAL;")
        # 1. Batches table
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS batches (
                batch_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                batch_json TEXT NOT NULL,
                owner_id TEXT DEFAULT 'admin'
            )
            """
            # Note: SQLite CREATE TABLE handles new tables. If existing, add owner_id column if missing.
        )
        try:
            connection.execute("ALTER TABLE batches ADD COLUMN owner_id TEXT DEFAULT 'admin';")
        except sqlite3.OperationalError:
            pass  # Column already exists

        # 2. Users table (bcrypt passwords, roles, failed attempts & lockouts)
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                user_id TEXT PRIMARY KEY,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL,
                created_at TEXT NOT NULL,
                last_login TEXT,
                failed_login_attempts INTEGER DEFAULT 0,
                locked_until REAL DEFAULT 0
            )
            """
        )

        # 3. Audio / Voice Notes table for sample grading commentary
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS batch_audio (
                batch_id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                mime_type TEXT NOT NULL,
                format TEXT NOT NULL,
                byte_size INTEGER NOT NULL,
                uploaded_at TEXT NOT NULL,
                uploaded_by TEXT
            )
            """
        )

        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def save_batch(batch: dict, database_path: Path, owner_id: str = "admin") -> None:
    """Insert or replace one complete batch record using parameterized SQL."""
    with _connect(database_path) as connection:
        connection.execute(
            """
            INSERT OR REPLACE INTO batches (batch_id, created_at, batch_json, owner_id)
            VALUES (?, ?, ?, ?)
            """,
            (
                batch["batch_id"],
                batch["created_at"],
                json.dumps(batch, separators=(",", ":")),
                owner_id,
            ),
        )


def get_batch(batch_id: str, database_path: Path) -> dict | None:
    """Read a batch by its public identifier using parameterized SQL."""
    if not database_path.is_file():
        return None
    with _connect(database_path) as connection:
        row = connection.execute(
            "SELECT batch_json FROM batches WHERE batch_id = ?", (batch_id,)
        ).fetchone()
    if not row:
        return None
    try:
        data = json.loads(row["batch_json"])
        return data if isinstance(data, dict) else None
    except (json.JSONDecodeError, TypeError):
        return None


def get_batch_with_owner(batch_id: str, database_path: Path) -> tuple[dict | None, str]:
    """Read a batch and its owner identifier for IDOR verification."""
    if not database_path.is_file():
        return None, "admin"
    with _connect(database_path) as connection:
        row = connection.execute(
            "SELECT batch_json, owner_id FROM batches WHERE batch_id = ?", (batch_id,)
        ).fetchone()
    if not row:
        return None, "admin"
    try:
        data = json.loads(row["batch_json"])
        owner = row["owner_id"] or "admin"
        return (data if isinstance(data, dict) else None), owner
    except (json.JSONDecodeError, TypeError):
        return None, "admin"


def list_batches(database_path: Path, owner_id: str | None = None) -> list[dict]:
    """Return saved batches newest first, safely ignoring any corrupt records."""
    if not database_path.is_file():
        return []
    with _connect(database_path) as connection:
        if owner_id:
            rows = connection.execute(
                "SELECT batch_json FROM batches WHERE owner_id = ? ORDER BY created_at DESC, batch_id DESC",
                (owner_id,),
            ).fetchall()
        else:
            rows = connection.execute(
                "SELECT batch_json FROM batches ORDER BY created_at DESC, batch_id DESC"
            ).fetchall()
    results = []
    for row in rows:
        try:
            parsed = json.loads(row["batch_json"])
            if isinstance(parsed, dict):
                results.append(parsed)
        except (json.JSONDecodeError, TypeError, KeyError):
            continue
    return results


def list_batch_ids(database_path: Path, prefix: str = "") -> list[str]:
    """Return matching batch ids with strict LIKE wildcard escaping to prevent pattern injection."""
    if not database_path.is_file():
        return []
    with _connect(database_path) as connection:
        if prefix:
            # Escape backslashes, percent signs, and underscores to prevent LIKE pattern injection
            escaped_prefix = prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            rows = connection.execute(
                "SELECT batch_id FROM batches WHERE batch_id LIKE ? ESCAPE '\\'", (f"{escaped_prefix}%",)
            ).fetchall()
        else:
            rows = connection.execute("SELECT batch_id FROM batches").fetchall()
    return [row["batch_id"] for row in rows]


# --- USER & ROLE-BASED ACCESS CONTROL (RBAC) STORE ---

def create_user(
    username: str,
    plain_password: str,
    role: str | UserRole = UserRole.OPERATOR,
    database_path: Path = Path("agrivisio.sqlite3"),
) -> dict:
    """Create a new user with bcrypt-hashed password and role."""
    clean_username = username.strip()
    role_val = role.value if isinstance(role, UserRole) else str(role).strip().lower()
    if role_val not in ("admin", "operator", "viewer"):
        raise ValueError(f"Invalid role '{role_val}'. Must be admin, operator, or viewer.")

    pwd_hash = hash_password(plain_password)
    user_id = f"USR-{uuid4().hex[:12]}"
    now = datetime.now().astimezone().isoformat(timespec="seconds")

    with _connect(database_path) as connection:
        connection.execute(
            """
            INSERT INTO users (user_id, username, password_hash, role, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (user_id, clean_username, pwd_hash, role_val, now),
        )
    return {
        "user_id": user_id,
        "username": clean_username,
        "role": role_val,
        "created_at": now,
    }


def get_user_by_username(username: str, database_path: Path) -> dict | None:
    """Retrieve user record by username using parameterized SQL."""
    if not database_path.is_file():
        return None
    with _connect(database_path) as connection:
        row = connection.execute(
            "SELECT user_id, username, password_hash, role, created_at, last_login, failed_login_attempts, locked_until FROM users WHERE username = ?",
            (username.strip(),),
        ).fetchone()
    if not row:
        return None
    return dict(row)


def record_failed_login(username: str, database_path: Path, max_attempts: int = 5, lockout_seconds: float = 300.0) -> tuple[int, bool]:
    """Increment failed login attempts and apply lockout if max_attempts reached.

    Returns tuple of (current_failed_attempts, is_locked).
    """
    clean_username = username.strip()
    now = time.time()
    with _connect(database_path) as connection:
        row = connection.execute(
            "SELECT failed_login_attempts, locked_until FROM users WHERE username = ?",
            (clean_username,),
        ).fetchone()
        if not row:
            return 0, False

        attempts = row["failed_login_attempts"] + 1
        is_locked = False
        locked_until = row["locked_until"]

        if attempts >= max_attempts:
            is_locked = True
            locked_until = now + lockout_seconds

        connection.execute(
            "UPDATE users SET failed_login_attempts = ?, locked_until = ? WHERE username = ?",
            (attempts, locked_until, clean_username),
        )
    return attempts, is_locked


def record_successful_login(username: str, database_path: Path) -> None:
    """Reset failed attempts and update last login timestamp."""
    clean_username = username.strip()
    now_iso = datetime.now().astimezone().isoformat(timespec="seconds")
    with _connect(database_path) as connection:
        connection.execute(
            "UPDATE users SET failed_login_attempts = 0, locked_until = 0, last_login = ? WHERE username = ?",
            (now_iso, clean_username),
        )


def save_batch_audio_metadata(
    batch_id: str,
    filename: str,
    mime_type: str,
    fmt: str,
    byte_size: int,
    uploaded_by: str,
    database_path: Path,
) -> None:
    """Record batch audio voice note metadata using parameterized SQL."""
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    with _connect(database_path) as connection:
        connection.execute(
            """
            INSERT OR REPLACE INTO batch_audio (batch_id, filename, mime_type, format, byte_size, uploaded_at, uploaded_by)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (batch_id, filename, mime_type, fmt, byte_size, now, uploaded_by),
        )


def get_batch_audio_metadata(batch_id: str, database_path: Path) -> dict | None:
    """Retrieve audio metadata for a batch."""
    if not database_path.is_file():
        return None
    with _connect(database_path) as connection:
        row = connection.execute(
            "SELECT batch_id, filename, mime_type, format, byte_size, uploaded_at, uploaded_by FROM batch_audio WHERE batch_id = ?",
            (batch_id,),
        ).fetchone()
    return dict(row) if row else None
