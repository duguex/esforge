"""Canonical ORCA 7 thin adapter wrapping ``orca_qc``."""

from __future__ import annotations

from typing import Any

from dft_utils.search import clip_snippet
from orca_qc import compiler, parser, preflight
from orca_qc import search as _orca_search
from orca_qc.plugin import plugin as PLUGIN


def search(query: str, *, limit: int = 5, max_chars: int = 400) -> list[dict[str, Any]]:
    """Return compact normalized ORCA 7 manual hits with snippets."""
    hits = _orca_search.search_kb(query, limit=limit)
    items = hits.get("results", []) if isinstance(hits, dict) else hits
    out: list[dict[str, Any]] = []
    for item in items[:limit]:
        raw_snip = item.get("snippet") or item.get("content") or ""
        out.append({
            "id": str(item.get("chunk_id") or item.get("title") or ""),
            "title": str(item.get("title") or ""),
            "heading_path": str(item.get("heading_path") or ""),
            "score": round(float(item.get("score") or 0.0), 4),
            "source": "hybrid" if item.get("source") == "hybrid" else "fts5",
            "snippet": clip_snippet(raw_snip, max_chars),
        })
    return out


__all__ = ["PLUGIN", "compiler", "parser", "preflight", "search"]
