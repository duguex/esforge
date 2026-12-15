"""Pytest configuration for migrated vasp_guard tests."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

_DEFAULT_POT_DIRS = (
    "/mnt/shared/VASP_POT/POT_GGA_PAW_PBE_54",
    "/mnt/shared/VASP_POT/POT_GGA_PAW_PBE",
)


def _potcar_library_available() -> bool:
    candidates: list[Path] = []
    raw_multi = os.environ.get("VASP_POT_DIRS", "").strip()
    if raw_multi:
        candidates.extend(Path(p).expanduser() for p in raw_multi.split(os.pathsep) if p.strip())
    else:
        raw_single = os.environ.get("VASP_POT_DIR", "").strip()
        if raw_single:
            candidates.append(Path(raw_single).expanduser())
        else:
            candidates.extend(Path(d) for d in _DEFAULT_POT_DIRS)
    return any((c / "Si" / "POTCAR").is_file() for c in candidates)


@pytest.fixture(autouse=True)
def _require_potcar_when_marked(request: pytest.FixtureRequest) -> None:
    if request.node.get_closest_marker("requires_potcar") and not _potcar_library_available():
        pytest.skip("local VASP POTCAR library unavailable (set VASP_POT_DIRS or VASP_POT_DIR)")
