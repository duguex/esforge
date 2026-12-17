"""Canonical VASP adapter unifying ``vasp_query`` and ``vasp_guard``."""

from __future__ import annotations

import sqlite3
from typing import Any

from dft_utils.search import clip_snippet, make_fts5_query
from vasp_guard import compiler, decompiler, preflight
from vasp_query.plugin import plugin as PLUGIN

PLUGIN_NAME = PLUGIN.name


def search(query: str, *, limit: int = 5, max_chars: int = 400) -> list[dict[str, Any]]:
    """Return compact normalized VASP wiki/tag hits with snippets."""
    from vasp_query._common import SEARCH_DB

    fts_query = make_fts5_query(query)
    if not fts_query or not SEARCH_DB.exists():
        return []
    db = sqlite3.connect(str(SEARCH_DB))
    db.row_factory = sqlite3.Row
    try:
        rows = db.execute(
            """
            SELECT id, title, type, bm25(search_index) AS rank,
                   snippet(search_index, 2, '', '', ' … ', 40) AS snippet
            FROM search_index
            WHERE search_index MATCH ?
            ORDER BY rank
            LIMIT ?
            """,
            (fts_query, int(limit)),
        ).fetchall()
    except Exception:
        rows = []
    finally:
        db.close()
    out: list[dict[str, Any]] = []
    for r in rows[:limit]:
        item_id = str(r["id"] or "")
        title = str(r["title"] or (item_id.split(":", 1)[1] if ":" in item_id else item_id))
        out.append({
            "id": item_id,
            "title": title,
            "score": round(float(r["rank"] or 0.0), 4),
            "source": "fts5",
            "snippet": clip_snippet(r["snippet"], max_chars),
        })
    return out


__all__ = ["PLUGIN", "compiler", "decompiler", "preflight", "search"]
