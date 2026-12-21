"""AgriVisio Windows Launcher & Installer Build Script."""

from __future__ import annotations

import hashlib
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
CSC_EXE = Path(r"C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe")

EXCLUDE_PREFIXES = (
    ".venv/",
    "backend/python/",
    "electron/dist/",
    "electron/node_modules/",
    "data/",
    "training/logs/",
    "training/checkpoints/",
    "training/reports/",
    "training/exports/",
    "training/backups/",
    ".pytest_cache/",
    ".git/",
)

EXCLUDE_NAMES = {
    "agrivisio.sqlite3",
    "agrivisio.sqlite3-shm",
    "agrivisio.sqlite3-wal",
    "AgriVisioSetup.exe",
    "electron_err.log",
    "electron_out.log",
    "debug.log",
    ".auth_token",
}

SENSITIVE_RE = re.compile(r"(^\.env(\..+)?$)|(.*\.(key|pem|pkcs12|pfx|cert|token)$)|(^id_rsa.*$)", re.IGNORECASE)


def should_include(rel_path: Path) -> bool:
    rel_str = str(rel_path).replace("\\", "/")
    name = rel_path.name
    if any(rel_str.startswith(prefix) for prefix in EXCLUDE_PREFIXES):
        return False
    if "__pycache__" in rel_path.parts:
        return False
    if name in EXCLUDE_NAMES or name.endswith(".pyc") or name.endswith(".log"):
        return False
    if name not in (".env.example", ".env.sample", ".env.template") and SENSITIVE_RE.match(name):
        return False
    return True


def build_launcher() -> Path:
    launcher_cs = ROOT_DIR / "launcher.cs"
    out_exe = ROOT_DIR / "AgriVisio.exe"
    icon = ROOT_DIR / "agrivisio_icon.ico"
    cmd = [
        str(CSC_EXE),
        "/nologo",
        "/target:winexe",
        f"/out:{out_exe}",
        "/reference:System.Windows.Forms.dll",
        "/reference:System.Drawing.dll",
    ]
    if icon.is_file():
        cmd.append(f"/win32icon:{icon}")
    cmd.append(str(launcher_cs))

    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Failed to compile AgriVisio.exe:\n{res.stdout}\n{res.stderr}")
    print(f"Compiled {out_exe} ({out_exe.stat().st_size / 1024:.1f} KB)")
    return out_exe


def build_setup() -> Path:
    setup_cs = ROOT_DIR / "setup_form.cs"
    out_setup = ROOT_DIR / "AgriVisioSetup.exe"
    icon = ROOT_DIR / "agrivisio_icon.ico"
    emblem = ROOT_DIR / "frontend" / "assets" / "emblem.png"

    with tempfile.TemporaryDirectory(prefix="agrivisio-build-") as tmp:
        payload_zip = Path(tmp) / "agrivisio_payload.zip"
        file_count = 0
        with zipfile.ZipFile(payload_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for item in sorted(ROOT_DIR.rglob("*")):
                if not item.is_file():
                    continue
                rel = item.relative_to(ROOT_DIR)
                if not should_include(rel):
                    continue
                zf.write(item, str(rel).replace("\\", "/"))
                file_count += 1

        h = hashlib.sha256()
        with open(payload_zip, "rb") as f:
            while chunk := f.read(65536):
                h.update(chunk)
        sha256_hex = h.hexdigest().upper()
        print(f"Created payload ZIP: {file_count} files, {payload_zip.stat().st_size / (1024*1024):.2f} MB")
        print(f"Payload SHA-256: {sha256_hex}")

        cs_text = setup_cs.read_text(encoding="utf-8")
        updated_cs, count = re.subn(
            r'ExpectedPayloadSha256\s*=\s*"[0-9a-fA-F]{64}"',
            f'ExpectedPayloadSha256 = "{sha256_hex}"',
            cs_text,
            count=1,
        )
        if count != 1:
            raise RuntimeError("Could not locate ExpectedPayloadSha256 in setup_form.cs")
        setup_cs.write_text(updated_cs, encoding="utf-8")

        cmd = [
            str(CSC_EXE),
            "/nologo",
            "/target:winexe",
            f"/out:{out_setup}",
            "/reference:System.Windows.Forms.dll",
            "/reference:System.Drawing.dll",
            "/reference:System.IO.Compression.dll",
            "/reference:System.IO.Compression.FileSystem.dll",
            f"/resource:{payload_zip},agrivisio_payload.zip",
        ]
        if emblem.is_file():
            cmd.append(f"/resource:{emblem},app_emblem.png")
        if icon.is_file():
            cmd.append(f"/win32icon:{icon}")
        cmd.append(str(setup_cs))

        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"Failed to compile AgriVisioSetup.exe:\n{res.stdout}\n{res.stderr}")
        print(f"Compiled {out_setup} ({out_setup.stat().st_size / (1024*1024):.2f} MB)")
        return out_setup


def main() -> int:
    if not CSC_EXE.is_file():
        print(f"ERROR: C# compiler not found at {CSC_EXE}", file=sys.stderr)
        return 1
    build_launcher()
    build_setup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
