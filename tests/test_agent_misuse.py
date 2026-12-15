"""Real-subprocess ADR-0012 CLI contract and agent misuse smoke tests."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ENVELOPE = "agent_tools.envelope/v2"


def run_cli(*args: str, timeout: int = 30) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "dft_utils.cli", *args],
        cwd=ROOT, capture_output=True, text=True, timeout=timeout,
    )


def payload(result: subprocess.CompletedProcess) -> dict:
    return json.loads(result.stdout)


@pytest.mark.parametrize("args", [
    ("vasp", "tag", "ENCUT", "--human"),
    ("vasp", "tag", "ENCUT", "-H"),
    ("semantic", "show", "INCAR", "--human"),
    ("compile", "--unsafe-override", "probe.timeout=1"),
    ("compile", "--unsafe-override", "probe.timeout=1", "--override-reason", " "),
])
def test_invalid_agent_misuse_is_blocked(args):
    result = run_cli(*args)
    assert result.returncode == 2, result.stdout + result.stderr
    data = payload(result)
    assert data["schema"] == ENVELOPE
    assert data["status"] == "blocked"
    assert data["error_code"] in ("INVALID_CLI_ARGS", "OVERRIDE_REASON_REQUIRED")
    assert data["suggested_command"]


def test_capabilities_and_compact():
    result = run_cli("capabilities")
    assert result.returncode == 0, result.stderr
    data = payload(result)
    assert data["schema"] == "agent_tools.capabilities/v1"
    assert data["code_mode_sdk"] == "dft_tools_api"
    assert data["examples"]
    for command in data["commands"]:
        assert set(command["risk"]) == {"read_only", "destructive", "idempotent", "open_world"}
    compact = run_cli("capabilities", "--compact")
    assert compact.returncode == 0, compact.stderr
    assert "examples" not in payload(compact)


@pytest.mark.parametrize("command", ["compile", "preflight", "audit-tree", "vasp", "omx"])
def test_schema_is_available_on_subcommands(command):
    result = run_cli(command, "--schema")
    assert result.returncode == 0, result.stderr
    data = payload(result)
    assert data["schema"] == "agent_tools.cli_schema/v1"
    assert data["command"] == command


def test_input_json_accepts_inline_and_stdin(tmp_path):
    missing = tmp_path / "missing"
    inline = run_cli("compile", "--dir", str(missing), "--input-json", '{"task":"static"}')
    assert inline.returncode == 2
    assert payload(inline)["error_code"] == "COMPILE_SPEC_INVALID"
    assert "POSCAR" in payload(inline)["message"]
    result = subprocess.run(
        [sys.executable, "-m", "dft_utils.cli", "compile", "--dir", str(missing), "--input-json", "-"],
        cwd=ROOT, input='{"task":"static"}', capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 2
    assert payload(result)["status"] == "blocked"


def test_input_json_rejects_bad_json():
    result = run_cli("compile", "--input-json", "{bad")
    assert result.returncode == 2
    assert payload(result)["error_code"] == "INVALID_INPUT_JSON"


def test_search_max_bytes_spills_and_limits():
    result = run_cli("omx", "search", "SCF", "--json", "--limit", "2", "--max-bytes", "128")
    assert result.returncode == 0, result.stdout + result.stderr
    data = payload(result)
    assert data["schema"] == ENVELOPE
    assert data["artifacts"]["spilled"] is True
    artifact = Path(data["artifacts"]["artifact_file"])
    assert artifact.is_file()
    full = json.loads(artifact.read_text())
    assert len(full["results"]) == 2


def test_audit_tree_summary_and_budget(tmp_path):
    calc = tmp_path / "calc"
    calc.mkdir()
    for name in ("INCAR", "POSCAR", "POTCAR"):
        (calc / name).write_text("test fixture\n")
    result = run_cli("audit-tree", "--root", str(tmp_path), "--detail", "summary", "--max-bytes", "128")
    assert result.returncode == 0, result.stdout + result.stderr
    data = payload(result)
    assert data["artifacts"]["spilled"] is True
    assert Path(data["artifacts"]["artifact_file"]).is_file()


@pytest.mark.parametrize("args", [("vasp", "tag", "ENCUT"), ("preflight", "--dir", "/nonexistent")])
def test_cold_start_under_500ms(args):
    start = time.perf_counter()
    result = run_cli(*args)
    elapsed_ms = (time.perf_counter() - start) * 1000
    assert result.stdout, result.stderr
    assert elapsed_ms < 500, f"cold start took {elapsed_ms:.1f} ms"
