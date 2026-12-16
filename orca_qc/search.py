"""SQLite FTS5 knowledge base and pure-JSON CLI for ORCA 7 documentation."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any

from dft_utils.agent_contract import SelfCorrectingArgumentParser, emit_envelope, make_envelope
from dft_utils.ir import CALC_IR_SCHEMA, CalcIR

from . import compiler as orca_compiler
from . import parser as orca_parser
from . import preflight as orca_preflight

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "data" / "orca_qc_7.db"


def _connect(db_path: str | Path) -> sqlite3.Connection:
    db = sqlite3.connect(str(db_path))
    db.row_factory = sqlite3.Row
    return db


def _create_schema(db: sqlite3.Connection) -> None:
    db.executescript("""
        CREATE TABLE IF NOT EXISTS documents (
            id INTEGER PRIMARY KEY,
            path TEXT NOT NULL UNIQUE,
            sha256 TEXT NOT NULL,
            title TEXT NOT NULL DEFAULT '',
            content TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY,
            document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            ordinal INTEGER NOT NULL,
            heading_path TEXT NOT NULL,
            heading_level INTEGER NOT NULL,
            title TEXT NOT NULL,
            content TEXT NOT NULL,
            UNIQUE(document_id, ordinal)
        );
        CREATE TABLE IF NOT EXISTS chunk_embeddings (
            chunk_id INTEGER PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
            embedding BLOB NOT NULL,
            dim INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
            title, heading_path, content,
            content='chunks', content_rowid='id', tokenize='unicode61'
        );
        CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
            INSERT INTO chunks_fts(rowid, title, heading_path, content)
            VALUES (new.id, new.title, new.heading_path, new.content);
        END;
        CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
            INSERT INTO chunks_fts(chunks_fts, rowid, title, heading_path, content)
            VALUES ('delete', old.id, old.title, old.heading_path, old.content);
        END;
    """)


def _markdown_chunks(text: str) -> list[dict[str, Any]]:
    """Chunk Markdown by ATX headings, ignoring markers inside fenced code."""
    chunks: list[dict[str, Any]] = []
    stack: dict[int, str] = {}
    heading_path: list[str] = []
    heading_level = 0
    title = "ORCA 7 manual"
    body: list[str] = []
    in_fence = False

    def flush() -> None:
        content = "\n".join(body).strip()
        if content:
            chunks.append({
                "heading_path": " > ".join(heading_path), "heading_level": heading_level,
                "title": heading_path[-1] if heading_path else title, "content": content,
            })

    for line in text.splitlines():
        fence = re.match(r"^\s*(```+|~~~+)", line)
        if fence:
            in_fence = not in_fence
        match = None if in_fence else re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line)
        if match:
            flush()
            level = len(match.group(1))
            label = match.group(2).strip()
            for key in list(stack):
                if key >= level:
                    del stack[key]
            stack[level] = label
            heading_path = [stack[key] for key in sorted(stack)]
            heading_level = level
            if level == 1:
                title = label
            body = []
        else:
            body.append(line)
    flush()
    if not chunks and text.strip():
        return [{"heading_path": "", "heading_level": 0, "title": title, "content": text.strip()}]
    return chunks


def _embedding_model(backend: str) -> str:
    from dft_utils import embedding

    return {
        "nvidia_nim": embedding.NVIDIA_EMBED_MODEL,
        "ollama": embedding.OLLAMA_MODEL,
        "sentence_transformers": "BAAI/bge-small-en-v1.5",
    }.get(backend, backend)


def _embedding_identity() -> tuple[str, str]:
    """Return the currently configured backend/model without making a request."""
    from dft_utils import embedding

    backend = embedding._select_backend()
    return backend, _embedding_model(backend)


def build_kb_from_markdown(
    md_path: str | Path, db_path: str | Path = DEFAULT_DB_PATH,
    *, with_embeddings: bool = True,
) -> dict[str, Any]:
    """Build/replace the ORCA KB from a Markdown file, returning build stats.

    Building uses a temporary database and atomic replacement so a failed
    parse cannot destroy a previously usable knowledge base. Repeated builds
    are deterministic and do not accumulate duplicate chunks. Embeddings are
    generated lazily in bounded batches; pass ``with_embeddings=False`` for a
    fast offline FTS5-only build.
    """
    md_path, db_path = Path(md_path), Path(db_path)
    text = md_path.read_text(encoding="utf-8")
    chunks = _markdown_chunks(text)
    digest = hashlib.sha256(md_path.read_bytes()).hexdigest()
    title = chunks[0]["title"] if chunks else md_path.stem
    db_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = db_path.with_name(db_path.name + f".tmp-{os.getpid()}")
    temporary.unlink(missing_ok=True)
    db = _connect(temporary)
    try:
        _create_schema(db)
        with db:
            cursor = db.execute(
                "INSERT INTO documents(path, sha256, title, content) VALUES (?, ?, ?, ?)",
                (str(md_path.resolve()), digest, title, text),
            )
            document_id = cursor.lastrowid
            chunk_ids = []
            for ordinal, chunk in enumerate(chunks):
                cursor = db.execute(
                    "INSERT INTO chunks(document_id, ordinal, heading_path, heading_level, title, content) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (document_id, ordinal, chunk["heading_path"], chunk["heading_level"],
                     chunk["title"], chunk["content"]),
                )
                chunk_ids.append(cursor.lastrowid)
            if with_embeddings and chunks:
                import numpy as np
                from dft_utils import embedding

                for start in range(0, len(chunks), 32):
                    batch = chunks[start:start + 32]
                    texts = [
                        f"{chunk['title']}\n{chunk['heading_path']}\n{chunk['content'][:2000]}"
                        for chunk in batch
                    ]
                    vectors = np.asarray(
                        embedding.embed_batch(texts, input_type="passage"), dtype=np.float32,
                    )
                    if vectors.ndim != 2 or vectors.shape[0] != len(batch):
                        raise ValueError("embedding backend returned an unexpected batch shape")
                    db.executemany(
                        "INSERT INTO chunk_embeddings(chunk_id, embedding, dim) VALUES (?, ?, ?)",
                        [(chunk_ids[start + offset], vectors[offset].tobytes(), int(vectors.shape[1]))
                         for offset in range(len(batch))],
                    )
                backend = embedding.available_backend()
                db.executemany(
                    "INSERT INTO meta(key, value) VALUES (?, ?)",
                    [("embedding_backend", backend),
                     ("embedding_model", _embedding_model(backend)),
                     ("embedding_dim", str(int(vectors.shape[1])))],
                )
        count = db.execute("SELECT count(*) FROM chunks").fetchone()[0]
    except Exception:
        db.close()
        temporary.unlink(missing_ok=True)
        raise
    else:
        db.close()
    temporary.replace(db_path)
    return {"db_path": str(db_path), "source": str(md_path), "sha256": digest,
            "documents": 1, "chunks": count, "title": title}


def _fts_query(query: str) -> str:
    # Quote every token: user text is never interpreted as FTS5 operators.
    return " OR ".join(f'"{token}"' for token in re.findall(r"[^\W_]+", query, re.UNICODE))


def _row_result(row: sqlite3.Row, *, score: float | None = None) -> dict[str, Any]:
    return {
        "chunk_id": row["id"], "title": row["title"],
        "heading_path": row["heading_path"], "heading_level": row["heading_level"],
        "snippet": row["snippet"], "content": row["content"], "source": row["source"],
        "score": row["rank"] if score is None and "rank" in row.keys() else score,
    }


def _fts_results(db: sqlite3.Connection, fts_query: str, limit: int) -> list[dict[str, Any]]:
    rows = db.execute("""
        SELECT c.id, c.heading_path, c.heading_level, c.title, c.content,
               d.path AS source, bm25(chunks_fts) AS rank,
               snippet(chunks_fts, 2, '', '', ' … ', 32) AS snippet
        FROM chunks_fts
        JOIN chunks c ON c.id = chunks_fts.rowid
        JOIN documents d ON d.id = c.document_id
        WHERE chunks_fts MATCH ?
        ORDER BY rank, c.id
        LIMIT ?
    """, (fts_query, int(limit))).fetchall()
    return [_row_result(row) for row in rows]


def _vector_results(
    db: sqlite3.Connection, query: str, candidate_limit: int,
) -> list[dict[str, Any]] | None:
    """Return cosine-ranked candidates, or ``None`` when vectors are unusable."""
    try:
        tables = {row[0] for row in db.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )}
        if not {"chunk_embeddings", "meta"} <= tables:
            return None
        meta = dict(db.execute("SELECT key, value FROM meta"))
        backend, model = _embedding_identity()
        if (meta.get("embedding_backend") != backend
                or meta.get("embedding_model") != model):
            return None
        indexed_dim = int(meta.get("embedding_dim", "0"))
        rows = db.execute("""
            SELECT c.id, c.heading_path, c.heading_level, c.title, c.content,
                   d.path AS source, e.embedding, e.dim, '' AS snippet
            FROM chunk_embeddings e
            JOIN chunks c ON c.id = e.chunk_id
            JOIN documents d ON d.id = c.document_id
            WHERE e.dim = ?
        """, (indexed_dim,)).fetchall()
        if not rows:
            return None
        from dft_utils import embedding

        query_vector = embedding.embed(query, input_type="query")
        if len(query_vector) != indexed_dim:
            return None
        import numpy as np

        vectors = np.vstack([
            np.frombuffer(row["embedding"], dtype=np.float32) for row in rows
        ])
        scores = embedding.cosine_row_scores(query_vector, vectors)
        order = np.argsort(-scores, kind="stable")[:candidate_limit]
        return [_row_result(rows[int(index)], score=float(scores[index]))
                for index in order]
    except Exception:
        # Missing credentials, unavailable local backends, malformed legacy
        # BLOBs and dimension changes all degrade to the lexical index.
        return None


def _fuse_rrf(
    lexical: list[dict[str, Any]], vector: list[dict[str, Any]], k: int = 60,
) -> list[dict[str, Any]]:
    fused: dict[int, dict[str, Any]] = {}
    for ranked in (lexical, vector):
        for rank, item in enumerate(ranked, start=1):
            chunk_id = item["chunk_id"]
            if chunk_id not in fused:
                fused[chunk_id] = {**item, "score": 0.0}
            fused[chunk_id]["score"] += 1.0 / (k + rank)
    return sorted(fused.values(), key=lambda item: (-item["score"], item["chunk_id"]))


def _rerank_results(
    query: str, results: list[dict[str, Any]], limit: int,
) -> list[dict[str, Any]]:
    if not results:
        return results
    try:
        from dft_utils.embedding import rerank

        rankings = rerank(
            query, [f"{item['heading_path']}\n{item['content']}" for item in results],
            top_k=limit,
        )
        if not rankings:
            return results
        reranked = []
        for ranking in rankings:
            item = dict(results[ranking["index"]])
            item["score"] = ranking["logit"]
            reranked.append(item)
        return reranked
    except Exception:
        return results


def hybrid_search_kb(
    query: str, db_path: str | Path = DEFAULT_DB_PATH, limit: int = 10,
    *, rerank: bool | None = None,
) -> list[dict[str, Any]]:
    """Fuse FTS5 BM25 and vector cosine rankings with reciprocal-rank fusion.

    Reranking is enabled by ``rerank=True`` or ``ESFORGE_RERANK=1``. Any
    unavailable embedding/reranking backend transparently returns the best
    available lexical results instead of failing the search.
    """
    if limit < 1:
        raise ValueError("limit must be at least 1")
    fts_query = _fts_query(query)
    if not fts_query:
        return []
    db_path = Path(db_path)
    if not db_path.is_file():
        raise FileNotFoundError(
            f"ORCA knowledge base not found: {db_path}; run 'dft orca_qc build-kb <manual.md>' first"
        )
    db = _connect(db_path)
    try:
        candidate_limit = max(limit * 10, 50)
        lexical = _fts_results(db, fts_query, candidate_limit)
        vector = _vector_results(db, query, candidate_limit)
        results = _fuse_rrf(lexical, vector)[:candidate_limit] if vector is not None else lexical[:limit]
        should_rerank = rerank if rerank is not None else os.environ.get("ESFORGE_RERANK") == "1"
        if should_rerank and results:
            results = _rerank_results(query, results[:max(limit * 4, 20)], limit)
        return results[:limit]
    except sqlite3.OperationalError as exc:
        raise ValueError(f"ORCA knowledge base is unavailable or invalid: {exc}") from exc
    finally:
        db.close()


def search_kb(
    query: str, db_path: str | Path = DEFAULT_DB_PATH, limit: int = 10,
    *, rerank: bool | None = None,
) -> list[dict[str, Any]]:
    """Search the ORCA KB, automatically using hybrid retrieval when available."""
    return hybrid_search_kb(query, db_path, limit, rerank=rerank)


def _schema() -> dict[str, Any]:
    return {
        "schema": "agent_tools.cli_schema/v1", "tool": "orca_qc",
        "usage": (
            "dft orca_qc {search QUERY [--db PATH] [--limit N] [--rerank],"
            "build-kb MD [--db PATH] [--skip-embeddings],preflight --dir DIR [--input NAME],"
            "compile --dir DIR [--spec JSON] [--input NAME]}"
        ),
        "envelope_schema": "agent_tools.envelope/v2", "human_mode": False,
        "accepted_flags": ["--db", "--limit", "--rerank", "--skip-embeddings", "--dir", "--spec", "--input", "--schema"],
        "notes": "Search uses FTS5 with optional 4096-dim vector RRF fusion and reranking; compile consumes CalcIR/CalcSpec JSON and never executes ORCA.",
    }


def _load_calc_ir(path: Path) -> CalcIR:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("ORCA compile spec must be a JSON object")
    if raw.get("schema") == CALC_IR_SCHEMA or raw.get("_version") == "0.4.0":
        return CalcIR.from_envelope(raw)
    return CalcIR.from_calc_spec(raw)


def main(argv: list[str] | None = None) -> int:
    """Emit an ``agent_tools.envelope/v2`` JSON response and return an exit code."""
    parser = SelfCorrectingArgumentParser(
        prog="dft orca_qc", suggested_command="dft orca_qc --schema",
        description="ORCA 7 manual FTS5 knowledge base",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    search = sub.add_parser("search", suggested_command="dft orca_qc search SCF --schema")
    search.add_argument("query", nargs="+", help="Search terms")
    search.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    search.add_argument("--limit", type=int, default=10)
    search.add_argument("--rerank", action="store_true", help="Rerank hybrid candidates with NVIDIA NIM")
    build = sub.add_parser("build-kb", suggested_command="dft orca_qc build-kb --help")
    build.add_argument("markdown", type=Path)
    build.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    build.add_argument("--skip-embeddings", action="store_true", help="Build only the offline FTS5 index")
    preflight = sub.add_parser("preflight", suggested_command="dft orca_qc preflight --dir DIR")
    preflight.add_argument("--dir", type=Path, required=True, help="Calculation directory")
    preflight.add_argument("--input", default="orca.inp", help="ORCA input filename")
    compile_parser = sub.add_parser("compile", suggested_command="dft orca_qc compile --dir DIR --spec calc.json")
    compile_parser.add_argument("--dir", type=Path, required=True, help="Calculation directory")
    compile_parser.add_argument("--spec", type=Path, help="CalcIR envelope or CalcSpec JSON; default: decompile existing input")
    compile_parser.add_argument("--input", default="orca.inp", help="ORCA input filename")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    command = args.command
    try:
        if args.command == "search":
            results = search_kb(" ".join(args.query), args.db, args.limit, rerank=args.rerank)
            payload = make_envelope(
                "ok", f"Found {len(results)} ORCA manual sections",
                artifacts={"query": " ".join(args.query), "count": len(results),
                           "results": results, "db_path": str(args.db)},
            )
        elif args.command == "build-kb":
            stats = build_kb_from_markdown(args.markdown, args.db, with_embeddings=not args.skip_embeddings)
            payload = make_envelope("ok", f"Built ORCA knowledge base with {stats['chunks']} chunks",
                                    artifacts=stats)
        elif args.command == "preflight":
            report = orca_preflight.run_preflight(args.dir, input_name=args.input)
            payload = make_envelope(
                "ok" if report["ok"] else "blocked",
                "ORCA preflight passed" if report["ok"] else "ORCA preflight failed",
                error_code=None if report["ok"] else "ORCA_PREFLIGHT_FAILED",
                suggested_command=None if report["ok"] else f"dft orca_qc preflight --dir {args.dir} --schema",
                artifacts=report,
            )
        else:
            ir = _load_calc_ir(args.spec) if args.spec else orca_parser.decompile(
                args.dir, input_name=args.input
            )
            dat_path = orca_compiler.compile(ir, args.dir, input_name=args.input)
            report = orca_preflight.run_preflight(args.dir, input_name=args.input)
            payload = make_envelope(
                "ok" if report["ok"] else "blocked",
                f"Compiled {dat_path.name}" if report["ok"] else f"Compiled {dat_path.name}; preflight failed",
                error_code=None if report["ok"] else "ORCA_PREFLIGHT_FAILED",
                suggested_command=None if report["ok"] else f"dft orca_qc preflight --dir {args.dir} --schema",
                artifacts={"dat_path": str(dat_path), "preflight": report},
            )
        emit_envelope(payload)
        return 0 if payload["status"] == "ok" else 2
    except (OSError, ValueError, TypeError, json.JSONDecodeError, sqlite3.Error) as exc:
        payload = make_envelope(
            "blocked", str(exc), error_code="ORCA_KB_ERROR" if command in {"search", "build-kb"} else "ORCA_COMPILE_ERROR",
            suggested_command=f"dft orca_qc {command} --schema",
        )
        emit_envelope(payload)
        return 2


def cli() -> int:
    """Alias used by the unified code-plugin CLI."""
    return main()


if __name__ == "__main__":
    raise SystemExit(main())
