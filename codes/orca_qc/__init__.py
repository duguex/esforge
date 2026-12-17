"""Canonical ORCA 7 thin adapter wrapping ``orca_qc``."""

from __future__ import annotations

from typing import Any

from orca_qc import compiler, parser, preflight
from orca_qc.plugin import plugin as PLUGIN
from orca_qc import search as _orca_search


def search(query: str, *, limit: int = 5) -> list[dict[str, Any]]:
    """Return compact normalized ORCA 7 manual hits."""
    hits = _orca_search.search_kb(query, limit=limit)
    items = hits.get("results", []) if isinstance(hits, dict) else hits
    out: list[dict[str, Any]] = []
    for item in items[:limit]:
        out.append({
            "id": str(item.get("chunk_id") or item.get("title") or ""),
            "title": str(item.get("title") or ""),
            "heading_path": str(item.get("heading_path") or ""),
            "score": item.get("score", 0.0),
            "source": "hybrid" if item.get("source") == "hybrid" else "fts5",
        })
    return out


__all__ = ["PLUGIN", "compiler", "parser", "preflight", "search"]
