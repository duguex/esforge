"""OpenMX thin search adapters delegating to :mod:`dft_utils.search`.

All SQLite FTS5, embedding cosine scoring, and RRF fusion live once in
:mod:`dft_utils.search`; this module supplies only OpenMX table names.
"""

from __future__ import annotations

from dft_utils import debug_log
from dft_utils.search import SQLiteEmbeddingBackend, SQLiteFts5Backend, make_fts5_query

from .db_conn import DB_PATH


class _OmxFts5Backend(SQLiteFts5Backend):
    """FTS5 signal over OpenMX ``sections_fts``."""

    def __init__(self) -> None:
        super().__init__(
            DB_PATH,
            fts_table="sections_fts",
            id_col="sec_num",
            title_col="title",
            query_fn=make_fts5_query,
            limit=30,
        )

    def search(self, query: str, top_k: int) -> list:
        hits = super().search(query, top_k)
        debug_log(f"  FTS5: {len(hits)} hits")
        return hits


class _OmxSemanticBackend(SQLiteEmbeddingBackend):
    """Semantic signal over OpenMX ``section_embeddings``."""

    def __init__(self) -> None:
        super().__init__(
            DB_PATH,
            table="section_embeddings",
            id_col="sec_num",
            title_col="title",
            emb_col="embedding",
        )

    def search(self, query: str, top_k: int) -> list:
        hits = super().search(query, top_k)
        debug_log(f"  Semantic: {len(hits)} hits")
        return hits


def _search_fts5(query: str) -> list[dict]:
    """Run FTS5 search and return ranked dict rows."""
    return _OmxFts5Backend().search_rows(query, limit=30)


def _search_semantic(query: str) -> list[dict]:
    """Run semantic search over section embeddings (gracefully degrades)."""
    return [
        {"sim": h.score, "sec_num": h.extra.get("sec_num", ""), "title": h.title}
        for h in _OmxSemanticBackend().search(query, 30)
    ]
