"""Canonical VASP adapter unifying ``vasp_query`` and ``vasp_guard``."""

from __future__ import annotations

from typing import Any

from vasp_guard import compiler, decompiler, preflight
from vasp_query.plugin import plugin as PLUGIN


def search(query: str, *, limit: int = 5) -> list[dict[str, Any]]:
    """Return compact normalized VASP wiki/tag hits."""
    from vasp_query._common import _search_fts5

    rows = _search_fts5(query, limit)
    out: list[dict[str, Any]] = []
    for r in rows[:limit]:
        item_id = str(r.get("id") or "")
        title = item_id.split(":", 1)[1] if ":" in item_id else item_id
        out.append({
            "id": item_id,
            "title": title,
            "score": r.get("bm25_score", r.get("rrf", 0.0)),
            "source": "fts5",
        })
    return out


__all__ = ["PLUGIN", "compiler", "decompiler", "preflight", "search"]
