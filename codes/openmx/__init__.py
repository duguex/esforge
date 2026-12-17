"""Canonical OpenMX thin adapter wrapping ``omx_tools``."""

from __future__ import annotations

import os
import sqlite3
from typing import Any

from dft_utils.search import clip_snippet, make_fts5_query
from omx_tools import compiler, preflight
from omx_tools.db_conn import DB_PATH
from omx_tools.plugin import plugin as PLUGIN


def search(query: str, *, limit: int = 5, max_chars: int = 400) -> list[dict[str, Any]]:
    """Return compact normalized OpenMX manual hits with snippets."""
    fts_query = make_fts5_query(query)
    if not fts_query or not os.path.exists(DB_PATH):
        return []
    db = sqlite3.connect(str(DB_PATH))
    db.row_factory = sqlite3.Row
    try:
        rows = db.execute(
            """
            SELECT sec_num, title, rank,
                   snippet(sections_fts, 2, '', '', ' … ', 40) AS snippet
            FROM sections_fts
            WHERE sections_fts MATCH ?
            ORDER BY rank
            LIMIT ?
            """,
            (fts_query, int(limit)),
        ).fetchall()
    except Exception:
        rows = []
    finally:
        db.close()
    return [
        {
            "id": str(r["sec_num"] or r["title"] or ""),
            "sec_num": str(r["sec_num"] or ""),
            "title": str(r["title"] or ""),
            "score": round(float(r["rank"] or 0.0), 4),
            "source": "fts5",
            "snippet": clip_snippet(r["snippet"], max_chars),
        }
        for r in rows[:limit]
    ]


__all__ = ["PLUGIN", "compiler", "preflight", "search"]
