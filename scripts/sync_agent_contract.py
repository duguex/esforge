#!/usr/bin/env python3
"""Synchronize or verify the vendored ADR-0012 ``agent_contract.py`` copy.

Canonical contract host: ``duguex/agent_tools`` ``tools/agent_contract.py``.
The copy at ``dft_utils/agent_contract.py`` must stay byte-identical so an
envelope/override/canary change cannot silently drift between repositories.

Usage:
    python3 scripts/sync_agent_contract.py --check
    python3 scripts/sync_agent_contract.py --apply
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

SCHEMA = "esforge.agent_contract_sync/v1"
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEST = REPO_ROOT / "dft_utils" / "agent_contract.py"
DEFAULT_CANONICAL = Path.home() / "agent_tools" / "tools" / "agent_contract.py"


def resolve_canonical(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).expanduser()
    env_value = os.environ.get("AGENT_CONTRACT_CANONICAL", "").strip()
    if env_value:
        return Path(env_value).expanduser()
    sibling = REPO_ROOT.parent / "tools" / "agent_contract.py"
    if sibling.is_file():
        return sibling
    return DEFAULT_CANONICAL


def file_digest(path: Path) -> dict[str, object]:
    data = path.read_bytes()
    return {
        "path": str(path),
        "size": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "git_blob_sha1": hashlib.sha1(
            f"blob {len(data)}\0".encode("ascii") + data
        ).hexdigest(),
    }


def emit(payload: dict[str, object]) -> None:
    json.dump(payload, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="verify byte parity only")
    mode.add_argument("--apply", action="store_true", help="copy canonical into destination")
    parser.add_argument("--canonical", default=None, help="canonical agent_contract.py path")
    parser.add_argument("--dest", default=None, help="destination copy path")
    args = parser.parse_args(argv)

    canonical = resolve_canonical(args.canonical)
    dest = Path(args.dest).expanduser() if args.dest else DEFAULT_DEST
    if not canonical.is_file():
        emit({
            "schema": SCHEMA,
            "error": "canonical agent_contract.py not found",
            "canonical": str(canonical),
            "destination": str(dest),
        })
        return 2
    if dest.exists() and not dest.is_file():
        emit({
            "schema": SCHEMA,
            "error": "destination is not a regular file",
            "canonical": str(canonical),
            "destination": str(dest),
        })
        return 2

    canonical_bytes = canonical.read_bytes()
    in_sync = dest.is_file() and dest.read_bytes() == canonical_bytes
    applied = False
    if args.apply and not in_sync:
        dest.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(
            prefix=f".{dest.name}.", suffix=".tmp", dir=str(dest.parent)
        )
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(canonical_bytes)
            os.replace(temp_name, dest)
        except OSError:
            try:
                os.unlink(temp_name)
            except OSError:
                pass
            raise
        applied = True
        in_sync = dest.read_bytes() == canonical_bytes

    destination_meta = (
        file_digest(dest)
        if dest.is_file()
        else {"path": str(dest), "size": None, "sha256": None, "git_blob_sha1": None}
    )
    payload: dict[str, object] = {
        "schema": SCHEMA,
        "canonical": file_digest(canonical),
        "canonical_owner": "duguex/agent_tools tools/agent_contract.py",
        "destination": destination_meta,
        "in_sync": in_sync,
        "applied": applied,
    }
    emit(payload)
    return 0 if in_sync else 1


if __name__ == "__main__":
    raise SystemExit(main())
