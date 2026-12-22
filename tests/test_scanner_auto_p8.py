import json
from pathlib import Path

import pytest

from backend.hardware_scanner import (
    discover_scanners,
    load_scanner_preferences,
    parse_scanner_discovery_output,
    reset_scanner_preferences,
    resolve_scanner_action,
    set_scanner_preference,
    validate_scanner_device_id,
)

ROOT = Path(__file__).resolve().parent.parent
DEV1 = {"id": "{AAAA}\\0000", "name": "Epson Flatbed", "type": 1, "status": "connected"}
DEV2 = {"id": "{BBBB}\\0000", "name": "Canon Flatbed", "type": 1, "status": "connected"}


def test_discovery_parsing_filters_non_scanners_and_dedupes():
    payload = [DEV1, DEV1, {"id": "{CCCC}", "name": "Camera", "type": 2}]
    out = parse_scanner_discovery_output("noise\nSCANNER_JSON:" + json.dumps(payload))
    assert [d["id"] for d in out] == [DEV1["id"]]
    assert out[0]["status"] == "connected"


def test_device_id_validation_blocks_injection():
    assert validate_scanner_device_id("{AAAA}\\0000") == "{AAAA}\\0000"
    for bad in ['x"; Remove-Item C:\\', "$(calc)", "a b", "a\nb", "`calc`", ""]:
        with pytest.raises(ValueError):
            validate_scanner_device_id(bad)


def test_preference_ask_once_accept_decline_reset(tmp_path):
    path = tmp_path / "prefs.json"
    assert resolve_scanner_action([DEV1], load_scanner_preferences(path))["action"] == "prompt"
    prefs = set_scanner_preference(DEV1["id"], "declined", DEV1["name"], path)
    assert resolve_scanner_action([DEV1], prefs)["action"] == "fallback"
    prefs = set_scanner_preference(DEV2["id"], "accepted", DEV2["name"], path)
    action = resolve_scanner_action([DEV1, DEV2], prefs)
    assert action == {"action": "use", "device_id": DEV2["id"], "prompt_devices": []}
    # Disconnect: preferred missing -> fallback/prompt logic does not use it.
    assert resolve_scanner_action([DEV1], prefs)["action"] == "fallback"
    # Reconnect reuses saved choice.
    assert resolve_scanner_action([DEV2], load_scanner_preferences(path))["action"] == "use"
    reset_scanner_preferences(path)
    assert resolve_scanner_action([DEV2], load_scanner_preferences(path))["action"] == "prompt"


def test_discovery_unsupported_is_graceful(monkeypatch):
    monkeypatch.setattr("backend.hardware_scanner.is_hardware_scan_supported", lambda: False)
    result = discover_scanners()
    assert result["supported"] is False
    assert result["devices"] == []


def test_api_and_ipc_wiring_present():
    main = (ROOT / "backend/main.py").read_text(encoding="utf-8")
    ipc = (ROOT / "backend/ipc_worker.py").read_text(encoding="utf-8")
    app = (ROOT / "frontend/app.js").read_text(encoding="utf-8")
    html = (ROOT / "frontend/index.html").read_text(encoding="utf-8")
    assert '"/api/scanner/devices"' in main
    assert '"/api/scanner/preference"' in main
    assert '"scanner_devices"' in ipc
    assert "refreshScannerDetection(true)" in app
    assert "payload.device_id = preferredScannerId" in app
    assert 'id="scanner-auto-banner"' in html
    assert 'id="scanner-settings-reset"' in html
