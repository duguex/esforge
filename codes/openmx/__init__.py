"""Canonical OpenMX thin adapter wrapping ``omx_tools``."""

from __future__ import annotations

from typing import Any

from omx_tools import compiler, preflight
from omx_tools.plugin import plugin as PLUGIN
from omx_tools.search import _OmxFts5Backend


def search(query: str, *, limit: int = 5) -> list[dict[str, Any]]:
    """Return compact normalized OpenMX manual hits via shared SQLiteFts5Backend."""
    rows = _OmxFts5Backend().search_rows(query, limit=limit)
    return [
        {
            "id": str(r.get("sec_num") or r.get("title") or ""),
            "sec_num": str(r.get("sec_num") or ""),
            "title": str(r.get("title") or ""),
            "score": r.get("rank", 0.0),
            "source": "fts5",
        }
        for r in rows[:limit]
    ]


__all__ = ["PLUGIN", "compiler", "preflight", "search"]
