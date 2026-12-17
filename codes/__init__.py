"""Canonical thin-adapter namespace for electronic-structure codes.

Shared infrastructure (CalcIR, SQLite/FTS5+NIM search, ADR-0012 envelope,
elements table, async verify runners) lives once in :mod:`dft_utils`.
Each subpackage under ``codes/`` adapts a single calculation code:

- ``codes.vasp``    — VASP (unifies ``vasp_query`` + ``vasp_guard``)
- ``codes.openmx``  — OpenMX (``omx_tools``)
- ``codes.orca_qc`` — ORCA 7 (``orca_qc``)
"""

from __future__ import annotations

from typing import Any


def kb_search(code: str, query: str, *, limit: int = 5, max_chars: int = 400) -> list[dict[str, Any]]:
    """Unified, compact KB search across all registered code adapters."""
    key = code.strip().lower()
    if key == "openmx":
        key = "omx"
    if key == "vasp":
        from codes.vasp import search as vasp_search
        return vasp_search(query, limit=limit, max_chars=max_chars)
    if key == "omx":
        from codes.openmx import search as omx_search
        return omx_search(query, limit=limit, max_chars=max_chars)
    if key == "orca_qc":
        from codes.orca_qc import search as orca_search
        return orca_search(query, limit=limit, max_chars=max_chars)
    raise ValueError(f"Unsupported code for kb_search: {code!r}")
