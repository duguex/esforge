"""ADR-0012 M8 Agent Misuse Regression Tests for vasp-guard."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from dft_utils.agent_contract import (
    CAPABILITIES_SCHEMA,
    ENVELOPE_SCHEMA,
    assert_blocked_envelope,
)

CLI = [sys.executable, "-m", "vasp_guard.cli"]
_ERROR_CODE_RE = re.compile(r"^[A-Z][A-Z0-9_]{1,63}$")


def _run(*args: str) -> tuple[int, dict]:
    proc = subprocess.run(
        CLI + list(args),
        capture_output=True,
        text=True,
        cwd=str(_REPO_ROOT),
    )
    payload = json.loads(proc.stdout)
    return proc.returncode, payload


def _assert_valid_envelope(payload: dict) -> None:
    allowed = {
        "schema", "status", "error_code", "message", "suggested_command",
        "warnings", "next_actions", "human_required", "artifacts",
    }
    assert set(payload) <= allowed, f"unexpected envelope fields: {sorted(set(payload) - allowed)}"
    assert payload.get("schema") == ENVELOPE_SCHEMA
    assert payload.get("status") in ("ok", "blocked", "failed", "not_measured")
    assert isinstance(payload.get("message"), str) and payload["message"].strip()
    assert isinstance(payload.get("next_actions"), list)
    assert isinstance(payload.get("human_required"), bool)
    assert isinstance(payload.get("artifacts"), dict)
    if "warnings" in payload:
        assert isinstance(payload["warnings"], list)
        assert all(isinstance(w, str) for w in payload["warnings"])
    if payload.get("status") in ("blocked", "failed"):
        assert _ERROR_CODE_RE.match(str(payload.get("error_code") or ""))
        assert isinstance(payload.get("suggested_command"), str)


def _assert_valid_capabilities(payload: dict) -> None:
    assert payload.get("schema") == CAPABILITIES_SCHEMA
    assert payload.get("envelope_schema") == ENVELOPE_SCHEMA
    assert isinstance(payload.get("tool"), str) and payload["tool"].strip()
    assert isinstance(payload.get("version"), str) and payload["version"].strip()
    commands = payload.get("commands")
    assert isinstance(commands, list) and commands
    for cmd in commands:
        assert isinstance(cmd, dict)
        assert isinstance(cmd.get("name"), str) and cmd["name"].strip()
        assert isinstance(cmd.get("summary"), str) and cmd["summary"].strip()
        risk = cmd.get("risk")
        assert isinstance(risk, dict)
        for key in ("read_only", "destructive", "idempotent", "open_world"):
            assert isinstance(risk.get(key), bool)
        examples = cmd.get("examples")
        assert isinstance(examples, list) and 1 <= len(examples) <= 3
        assert all(isinstance(x, str) and x.strip() for x in examples)


def test_unknown_flag_exits_2_with_envelope() -> None:
    rc, payload = _run("preflight", "--nonexistent-flag")
    assert rc == 2
    assert_blocked_envelope(payload, expected_code="INVALID_CLI_ARGS")


def test_human_flag_rejected() -> None:
    # ADR-0012 workspace rule: pure machine JSON, NO --human flag
    rc, payload = _run("preflight", "--dir", "/tmp", "--human")
    assert rc == 2
    assert_blocked_envelope(payload, expected_code="INVALID_CLI_ARGS")


def test_missing_dir_blocks_with_suggested_command() -> None:
    rc, payload = _run("preflight", "--dir", "/tmp/does_not_exist_vasp_guard_99999")
    assert rc == 2
    assert_blocked_envelope(payload, expected_code="DIR_NOT_FOUND", suggested_contains="ls -la")


def test_preset_missing_args_blocks_cleanly() -> None:
    rc, payload = _run("preset")
    assert rc == 2
    assert_blocked_envelope(payload, expected_code="MISSING_PRESET_ARGS", suggested_contains="--list-presets")


def test_capabilities_passes_workspace_audit() -> None:
    rc, payload = _run("capabilities")
    assert rc == 0
    _assert_valid_capabilities(payload)


def test_preflight_output_passes_workspace_envelope_audit() -> None:
    rc, payload = _run("preflight", "--dir", "/tmp/does_not_exist_vasp_guard_99999")
    assert rc == 2
    _assert_valid_envelope(payload)
    assert_blocked_envelope(payload)
