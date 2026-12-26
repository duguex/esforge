"""Parity contract test: esforge's ADR-0012 ``agent_contract.py`` copy.

Canonical contract host: ``duguex/agent_tools`` ``tools/agent_contract.py``.
The duplicate at ``dft_utils/agent_contract.py`` is Stage 3
``CONSOLIDATE_BEFORE_RETIRE``; until a human-approved shared package retires
it, byte parity must hold so changes cannot land in only one repository.
Run ``python3 scripts/sync_agent_contract.py --apply`` after canonical updates.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
COPY_FILE = REPO_ROOT / "dft_utils" / "agent_contract.py"
SYNC_SCRIPT = REPO_ROOT / "scripts" / "sync_agent_contract.py"
CANONICAL_FILE = Path(
    os.environ.get(
        "AGENT_CONTRACT_CANONICAL",
        "/home/duguex/agent_tools/tools/agent_contract.py",
    )
)


def _git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(
        f"blob {len(data)}\0".encode("ascii") + data
    ).hexdigest()


def _run_sync(*args: str, env: dict[str, str] | None = None) -> tuple[int, dict]:
    proc = subprocess.run(
        [sys.executable, str(SYNC_SCRIPT), *args],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    payload = json.loads(proc.stdout) if proc.stdout.strip() else {}
    return proc.returncode, payload


def test_copy_matches_canonical_bytes_sha256_and_git_blob() -> None:
    if not CANONICAL_FILE.is_file():
        pytest.skip(f"canonical agent_contract.py unavailable at {CANONICAL_FILE}")
    canonical = CANONICAL_FILE.read_bytes()
    copy = COPY_FILE.read_bytes()
    assert copy == canonical
    assert hashlib.sha256(copy).hexdigest() == hashlib.sha256(canonical).hexdigest()
    assert _git_blob_sha1(copy) == _git_blob_sha1(canonical)
    assert b"agent_tools.envelope/v2" in copy


def test_sync_check_reports_in_sync() -> None:
    if not CANONICAL_FILE.is_file():
        pytest.skip(f"canonical agent_contract.py unavailable at {CANONICAL_FILE}")
    code, payload = _run_sync("--check")
    assert code == 0, payload
    assert payload["in_sync"] is True
    assert payload["applied"] is False
    assert payload["canonical"]["sha256"] == payload["destination"]["sha256"]
    assert payload["canonical"]["git_blob_sha1"] == payload["destination"]["git_blob_sha1"]


def test_sync_detects_drift_and_apply_restores_parity(tmp_path: Path) -> None:
    if not CANONICAL_FILE.is_file():
        pytest.skip(f"canonical agent_contract.py unavailable at {CANONICAL_FILE}")
    drifted = tmp_path / "canonical.py"
    drifted.write_bytes(CANONICAL_FILE.read_bytes() + b"\n# simulated drift\n")

    code, payload = _run_sync("--check", "--canonical", str(drifted))
    assert code == 1
    assert payload["in_sync"] is False
    assert payload["canonical"]["sha256"] != payload["destination"]["sha256"]

    dest = tmp_path / "agent_contract.py"
    code, payload = _run_sync(
        "--apply", "--canonical", str(drifted), "--dest", str(dest)
    )
    assert code == 0, payload
    assert payload["applied"] is True
    assert payload["in_sync"] is True
    assert dest.read_bytes() == drifted.read_bytes()
