"""Search helpers — keyword matching, FTS5 query construction, and the
shared hybrid-search orchestrator.

``hybrid_search`` is the single fusion point used by every code adapter
(VASP, OpenMX, ...). Each code supplies :class:`SearchBackend` adapters
that return ranked hits; this module fuses them via Reciprocal Rank Fusion
and emits a canonical :class:`SearchHit` shape.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, Sequence, runtime_checkable


def match_keyword(kw: str, text: str) -> bool:
    """Match keyword against text using word-level matching."""
    if kw in text:
        return True
    words = re.findall(r'[a-z]+', kw.lower())
    if words and len(words) > 1:
        return all(w in text for w in words)
    return False


def score_keyword(kw: str, text: str) -> int:
    """Score relevance of keyword match (0-100)."""
    if kw.lower() == text.lower():
        return 100
    if kw.lower() in text.lower():
        return 50
    words = re.findall(r'[a-z]+', kw.lower())
    if words and len(words) > 1:
        matched = sum(1 for w in words if w in text.lower())
        if matched == len(words):
            return 70
        return matched * 10
    return 0


def make_fts5_query(keyword: str) -> str:
    """Build a safe FTS5 MATCH query from plain-text keyword.

    Special characters (+ - * etc.) are stripped so they are not
    interpreted as FTS5 operators.  Known compound terms are expanded
    into phrase queries for better token matching.
    Words are OR-combined for best-match BM25 ranking.
    """
    kw = keyword.lower().strip()
    if not kw:
        return ""

    # Pre-process known compound patterns (before special-char stripping)
    _PHRASES: dict[str, str] = {
        "dft+u": "hubbard",
        "dft_u": "hubbard",
    }
    for pattern, replacement in _PHRASES.items():
        kw = kw.replace(pattern, replacement)

    # Strip FTS5 special chars that act as operators
    kw = re.sub(r'[+\-*()\[\]{}^~:!<>@#?]', ' ', kw)

    # Expand compound words for FTS5 hyphenated indexing
    _COMPOUNDS: dict[str, str] = {
        "kpoint": "k point",
        "kpoints": "k point",
        "kgrid": "k grid",
        "kpath": "k path",
    }
    tokens = kw.split()
    expanded: list[str] = []
    for tok in tokens:
        if tok in _COMPOUNDS:
            expanded.append(_COMPOUNDS[tok])
        else:
            expanded.append(tok)

    if not expanded:
        return ""

    return " OR ".join(
        f'"{w}"' if " " in w else w
        for w in expanded
    )


# ── RRF fusion ────────────────────────────────────────────────────────

def rrf_merge(
    signals: list[tuple[list[dict], str, float]],
    key_fn,
    top_k: int = 10,
    rrf_k: int = 60,
) -> list[dict]:
    """Fuse multiple ranked result lists via Reciprocal Rank Fusion.

    Args:
        signals: Each entry is ``(results, source_name, weight)``.
                 Results must be ranked best-to-worst.
        key_fn:  Callable(result_dict) → hashable merge key.
        top_k:   Number of results to return.
        rrf_k:   RRF constant (higher = more weight to top ranks).

    Returns:
        List of dicts with keys: ``score``, ``source``, plus any
        keys from the first signal's result dicts.
    """
    merged: dict[str, dict] = {}

    for results, source, weight in signals:
        for rank, entry in enumerate(results):
            key = key_fn(entry)
            rrf = weight / (rrf_k + rank)
            if key in merged:
                merged[key]["score"] += rrf
                if merged[key]["source"] != source:
                    merged[key]["source"] = "hybrid"
            else:
                merged[key] = dict(entry)
                merged[key]["score"] = rrf
                merged[key]["source"] = source

    ranked = sorted(merged.values(), key=lambda x: -x["score"])[:top_k]
    for r in ranked:
        r["score"] = round(r["score"], 4)
    return ranked


# ── Shared hybrid orchestrator ────────────────────────────────────────


@dataclass(frozen=True)
class SearchHit:
    """Canonical hybrid-search result shared by every code adapter.

    ``extra`` carries code-specific fields (e.g. ``sec_num``, ``tag``,
    ``type``) without widening this interface.
    """

    id: str
    title: str
    score: float
    source: str  # "fts5"|"bm25"|"semantic"|"tag"|... or "hybrid" when fused
    extra: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class SearchBackend(Protocol):
    """A single retrieval signal (FTS5, BM25, semantic, tag-only, ...).

    ``search`` must return hits ranked best-to-worst.
    """

    name: str

    def search(self, query: str, top_k: int) -> list[SearchHit]: ...


def _hit_id(hit: SearchHit) -> str:
    return hit.id


def _hit_to_dict(hit: SearchHit) -> dict[str, Any]:
    d: dict[str, Any] = {"id": hit.id, "title": hit.title, "source": hit.source}
    d.update(hit.extra)
    return d


def hybrid_search(
    query: str,
    backends: Sequence[SearchBackend],
    top_k: int = 10,
    weights: dict[str, float] | None = None,
    key_fn: Callable[[SearchHit], Any] = _hit_id,
    rerank_results: bool = False,
) -> list[SearchHit]:
    """Fuse several ranked backends via RRF and normalize to :class:`SearchHit`.

    Args:
        query:     The user query string.
        backends:  One or more search signals, ranked best-to-worst.
        top_k:     Number of fused hits to return.
        weights:   Per-backend-name RRF weight. Defaults to 1.0 each.
        key_fn:    Merge key for a hit (defaults to ``hit.id``).
        rerank_results: Optionally apply NVIDIA NIM reranking to fused titles.
                        Missing credentials or network failures preserve RRF order.

    Each backend is polled for ``top_k * 3`` candidates, then fused through
    :func:`rrf_merge` so the highest-ranked overlapping hits rise.
    """
    weights = weights or {}
    signals: list[tuple[list[dict], str, float]] = []
    for backend in backends:
        if backend is None:
            continue
        name = backend.name
        hits = backend.search(query, top_k * 3)
        if not hits:
            continue
        signals.append(
            ([_hit_to_dict(h) for h in hits], name, weights.get(name, 1.0))
        )

    if not signals:
        return []

    fused = rrf_merge(signals, key_fn=lambda d: d.get("id", d), top_k=top_k)

    if rerank_results and len(fused) > 1:
        from dft_utils.embedding import rerank

        rankings = rerank(query, [str(item.get("title", "")) for item in fused])
        if rankings:
            # A partial/invalid ranking must never drop a fused candidate.
            order = {
                entry["index"]: rank
                for rank, entry in enumerate(rankings)
                if 0 <= entry["index"] < len(fused)
            }
            if order:
                score_by_index = {
                    entry["index"]: round(
                        1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, entry["logit"])))),
                        6,
                    )
                    for entry in rankings
                }
                for index, item in enumerate(fused):
                    item["rrf_score"] = item["score"]
                    if index in score_by_index:
                        item["score"] = score_by_index[index]
                fused = [
                    item for _, item in sorted(
                        enumerate(fused),
                        key=lambda pair: (order.get(pair[0], len(fused)), pair[0]),
                    )
                ]

    results: list[SearchHit] = []
    for item in fused:
        item_id = item.get("id", "")
        title = item.get("title", item_id)
        source = item.get("source", "hybrid")
        extra_keys = [k for k in item if k not in ("id", "title", "score", "source")]
        results.append(
            SearchHit(
                id=item_id,
                title=title,
                score=float(item["score"]),
                source=source,
                extra={k: item[k] for k in extra_keys},
            )
        )
    return results


# ── Shared SQLite KB primitives (used by all code adapters) ───────────


def fts5_quote_query(query: str) -> str:
    """Quote every Unicode token so user text is never parsed as FTS5 syntax."""
    return " OR ".join(
        f'"{token}"' for token in re.findall(r"[^\W_]+", query, re.UNICODE)
    )


def embedding_model_name(backend: str) -> str:
    """Return the canonical model identifier for a configured embedding backend."""
    from dft_utils import embedding

    return {
        "nvidia_nim": embedding.NVIDIA_EMBED_MODEL,
        "ollama": embedding.OLLAMA_MODEL,
        "sentence_transformers": "BAAI/bge-small-en-v1.5",
    }.get(backend, backend)


def embedding_identity() -> tuple[str, str]:
    """Return ``(backend, model_name)`` without issuing a network request."""
    from dft_utils import embedding

    backend = embedding._select_backend()
    return backend, embedding_model_name(backend)


class SQLiteFts5Backend:
    """Reusable FTS5 :class:`SearchBackend` for any code's SQLite manual DB."""

    name = "fts5"

    def __init__(
        self,
        db_path: str | Any,
        *,
        fts_table: str,
        id_col: str,
        title_col: str,
        extra_cols: Sequence[str] = (),
        query_fn: Callable[[str], str] = make_fts5_query,
        limit: int = 30,
    ) -> None:
        self.db_path = str(db_path)
        self.fts_table = fts_table
        self.id_col = id_col
        self.title_col = title_col
        self.extra_cols = tuple(extra_cols)
        self.query_fn = query_fn
        self.limit = int(limit)

    def search_rows(self, query: str, limit: int | None = None) -> list[dict[str, Any]]:
        import os
        import sqlite3

        if not os.path.exists(self.db_path):
            return []
        fts_query = self.query_fn(query)
        if not fts_query:
            return []
        cols = [self.id_col, self.title_col, *self.extra_cols]
        sql = (
            f"SELECT {', '.join(cols)}, rank FROM {self.fts_table} "
            f"WHERE {self.fts_table} MATCH ? ORDER BY rank LIMIT ?"
        )
        db = None
        try:
            db = sqlite3.connect(self.db_path)
            db.row_factory = sqlite3.Row
            rows = db.execute(sql, (fts_query, int(limit or self.limit))).fetchall()
            return [dict(row) for row in rows]
        except Exception:
            return []
        finally:
            if db is not None:
                db.close()

    def search(self, query: str, top_k: int) -> list[SearchHit]:
        rows = self.search_rows(query, limit=max(self.limit, top_k * 3))
        out: list[SearchHit] = []
        for row in rows[: top_k * 3]:
            key = f"{row.get(self.id_col) or ''}:{row.get(self.title_col) or ''}"
            extra = {col: row.get(col) or "" for col in self.extra_cols}
            if self.id_col not in extra:
                extra[self.id_col] = row.get(self.id_col) or ""
            out.append(
                SearchHit(
                    id=key,
                    title=str(row.get(self.title_col) or ""),
                    score=0.0,
                    source=self.name,
                    extra=extra,
                )
            )
        return out


class SQLiteEmbeddingBackend:
    """Reusable cosine-similarity :class:`SearchBackend` over SQLite BLOB vectors."""

    name = "semantic"

    def __init__(
        self,
        db_path: str | Any,
        *,
        table: str,
        id_col: str,
        title_col: str,
        emb_col: str = "embedding",
        extra_cols: Sequence[str] = (),
    ) -> None:
        self.db_path = str(db_path)
        self.table = table
        self.id_col = id_col
        self.title_col = title_col
        self.emb_col = emb_col
        self.extra_cols = tuple(extra_cols)

    def search(self, query: str, top_k: int) -> list[SearchHit]:
        import os
        import sqlite3
        import numpy as np
        from dft_utils.embedding import EmbeddingDimError, cosine_row_scores, embed

        if not os.path.exists(self.db_path):
            return []
        try:
            q = np.asarray(embed(query), dtype=np.float32)
        except EmbeddingDimError:
            raise
        except Exception:
            return []

        cols = [self.id_col, self.title_col, *self.extra_cols, self.emb_col]
        db = None
        try:
            db = sqlite3.connect(self.db_path)
            db.row_factory = sqlite3.Row
            rows = db.execute(f"SELECT {', '.join(cols)} FROM {self.table}").fetchall()
        except Exception:
            return []
        finally:
            if db is not None:
                db.close()
        if not rows:
            return []

        embs = np.stack([np.frombuffer(r[self.emb_col], dtype=np.float32) for r in rows])
        try:
            scores = cosine_row_scores(q, embs)
        except EmbeddingDimError:
            return []
        order = np.argsort(-scores)
        out: list[SearchHit] = []
        for idx in order[: top_k * 3]:
            i = int(idx)
            row = rows[i]
            key = f"{row[self.id_col] or ''}:{row[self.title_col] or ''}"
            extra = {col: row[col] or "" for col in self.extra_cols}
            if self.id_col not in extra:
                extra[self.id_col] = row[self.id_col] or ""
            out.append(
                SearchHit(
                    id=key,
                    title=str(row[self.title_col] or ""),
                    score=float(scores[i]),
                    source=self.name,
                    extra=extra,
                )
            )
        return out


def clip_snippet(text: Any, max_chars: int = 400) -> str:
    """Collapse excessive whitespace and truncate a snippet to ``max_chars``."""
    collapsed = " ".join(str(text or "").split())
    budget = max(0, int(max_chars))
    if budget == 0 or len(collapsed) <= budget:
        return collapsed
    return collapsed[: max(0, budget - 1)].rstrip() + "…"
