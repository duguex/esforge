"""CLI query tool for VASP INCAR tags and configurations."""

import argparse
from typing import Any
import json
import sys

from vasp_query._common import (
    load_data,
    load_json,
    load_tag_index,
    load_data_raw,
    match_keyword,
    score_keyword,
    format_tag_human,
    format_search_item_human,
    format_stats_human,
    resolve_tag,
    query_tag,
    hybrid_search,
    debug_log,
    get_debug_log,
    clear_debug_log,
    TAG_INDEX,
    NON_TAG_INDEX,
    TAG_STATS,
    TAG_CONFIGS,
    TAG_COOCCUR,
    WIKI_FULL,
    INCAR_DATA,
    DOC_VECTORS,
    DOC_META,
)
from vasp_query.processor import preprocess
from dft_utils.embedding import EmbeddingDimError
from dft_utils.agent_contract import make_envelope, emit_envelope
from dft_utils.error import AgentArgumentParser


def _emit(payload: Any) -> None:
    """Emit every command result through the ADR-0012 envelope/v2 contract."""
    if isinstance(payload, dict) and "error" in payload:
        env = make_envelope(
            "blocked", str(payload["error"]), error_code="QUERY_FAILED",
            suggested_command=payload.get("suggestion") or "vasp-query tag ENCUT",
            artifacts={k: v for k, v in payload.items() if k not in ("error", "suggestion")},
        )
    elif isinstance(payload, dict) and "hint" in payload:
        env = make_envelope("ok", str(payload["hint"]), warnings=[str(payload["hint"])], artifacts=payload)
    elif isinstance(payload, list):
        env = make_envelope(
            "ok", "VASP query completed",
            artifacts={"results": payload, "count": len(payload)},
        )
    else:
        env = make_envelope("ok", "VASP query completed", artifacts=payload)
    emit_envelope(env)


_JSON_PRINT = print


def print(*args: Any, **kwargs: Any) -> None:  # type: ignore[override]
    """Wrap JSON command results; keep maintenance command output textual."""
    if len(args) == 1 and isinstance(args[0], str) and args[0].lstrip().startswith(("{", "[")):
        try:
            _emit(json.loads(args[0]))
            return
        except json.JSONDecodeError:
            pass
    _JSON_PRINT(*args, **kwargs)


# ── Commands ──────────────────────────────────────────────────────────


def cmd_tag(args) -> int:
    index = load_tag_index()
    if index is None:
        print(json.dumps({"error": "tag_index.json not found. Run: python -m vasp_query preprocess"}))
        return 1

    resolved = resolve_tag(args.tag, index)
    if resolved is None:
        print(json.dumps({"error": f"Tag '{args.tag}' not found.",
                          "suggestion": "Use 'search' to find similar tags"},
                          indent=2, ensure_ascii=False))
        return 1

    if isinstance(resolved, list):
        if len(resolved) == 1:
            resolved = resolved[0]
        else:
            print(json.dumps({"hint": "Did you mean one of these?",
                              "matches": [t["title"] for t in resolved]},
                              indent=2, ensure_ascii=False))
            return 1

    configs = load_data(TAG_CONFIGS)
    stats = load_data(TAG_STATS)
    cooccur = load_data(TAG_COOCCUR)
    result = query_tag(resolved, configs=configs, stats=stats, cooccur=cooccur)

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


def cmd_search(args) -> int:
    """Search tags and wiki pages by keyword."""
    clear_debug_log()
    keyword = args.keyword.lower().strip()
    debug_log(f"=== search({keyword!r}) ===")
    index = load_tag_index()
    non_tag = load_data(NON_TAG_INDEX)
    if index is None:
        print(json.dumps({"error": "tag_index.json not found. Run: python -m vasp_query preprocess"}))
        return 1

    # Tier 1: resolve_tag — exact match or file page
    debug_log("Tier 1: resolve_tag")
    resolved = resolve_tag(keyword, index, non_tag=non_tag)
    if isinstance(resolved, dict) and resolved.get("_match") in ("exact", "term_map"):
        debug_log(f"  -> TIER 1 HIT: exact → {resolved['title']}")
        configs = load_data(TAG_CONFIGS)
        stats = load_data(TAG_STATS)
        cooccur = load_data(TAG_COOCCUR)
        result = query_tag(resolved, configs=configs, stats=stats, cooccur=cooccur)
        result["_match"] = "exact"
        if args.debug:
            result["_debug"] = get_debug_log()
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    # Tier 1b: resolve_tag matched a file page
    if isinstance(resolved, dict) and resolved.get("_match") == "file":
        debug_log(f"  -> TIER 2: file page {resolved['title']}")
        print(json.dumps(resolved, indent=2, ensure_ascii=False))
        return 0

    # (Tier 2 removed — dead code. resolve_tag with non_tag=non_tag already handles
    # file-page exact match and returns via T1b above. See issue #2.)

    # Tier 3: Hybrid search (BM25 + semantic)
    debug_log("Tier 3: hybrid_search")
    try:
        hybrid_results = hybrid_search(keyword, top_k=args.limit)
        # Apply --type filter AFTER hybrid produces results (issue #2: previously
        # --type caused the entire tier to be skipped, switching algorithms).
        if args.type:
            before = len(hybrid_results)
            hybrid_results = [r for r in hybrid_results if r.get("type") == args.type]
            debug_log(f"  -> TIER 3: type filter '{args.type}' {before} -> {len(hybrid_results)}")
        if hybrid_results:
            debug_log(f"  -> TIER 3: {len(hybrid_results)} results from hybrid search")
            result = {"query": args.keyword, "count": len(hybrid_results),
                      "results": hybrid_results}
            if args.debug:
                result["_debug"] = get_debug_log()
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0
        debug_log("  -> TIER 3: no results")
    except Exception as e:
        debug_log(f"  -> TIER 3: error {e}")

    # Tier 4: Legacy fallback search (for --type filter or if hybrid fails)
    debug_log("Tier 4: legacy fallback")
    type_filter = args.type
    results = []

    for entry in index:
        score = 0
        if entry["title"].lower() == keyword:
            score = 100
        elif keyword in entry["title"].lower():
            score = 50
        if match_keyword(keyword, entry.get("description", "").lower()):
            score = max(score, score_keyword(keyword, entry.get("description", "").lower()))
        if score > 0:
            results.append({
                "type": "tag",
                "tag": entry["title"],
                "score": score,
                "default": entry.get("default", ""),
                "description": entry.get("description", ""),
                "url": entry.get("url", ""),
            })

    # Search non-tag pages
    if non_tag:
        for entry in non_tag:
            if entry["title"].startswith("Category:"):
                continue
            score = 0
            if match_keyword(keyword, entry["title"].lower()):
                if entry.get("is_file_page"):
                    score = max(score, 80)
                else:
                    score = max(score, 40)
            if match_keyword(keyword, entry.get("summary", "").lower()):
                score = max(score, 25)
            if score > 0:
                results.append({
                    "type": entry["type"],
                    "title": entry["title"],
                    "score": score,
                    "summary": entry.get("summary", ""),
                })

    results.sort(key=lambda x: -x["score"])

    # Apply type filter
    if type_filter:
        results = [r for r in results if r["type"] == type_filter]

    results = results[:args.limit]

    if not results:
        debug_log("  -> TIER 4: no results")
        out = {"error": f"No results found matching '{args.keyword}'"}
        if args.debug:
            out["_debug"] = get_debug_log()
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 1

    debug_log(f"  -> TIER 4: {len(results)} results (after filter/limit)")
    if args.debug:
        for r in results[:3]:
            debug_log(f"    #{results.index(r)}: {r.get('tag') or r.get('title','?')} score={r.get('score',0)}")

    out = {"query": args.keyword, "count": len(results), "results": results}
    if args.debug:
        out["_debug"] = get_debug_log()
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


def cmd_hybrid(args) -> int:
    """Explicit hybrid search (FTS5/BM25 + semantic RRF)."""
    clear_debug_log()
    keyword = args.keyword.strip()
    if not keyword:
        print(json.dumps({
            "error": "No keyword provided",
            "suggestion": "Usage: vasp-query hybrid 'energy cutoff'",
        }))
        return 1
    try:
        results = hybrid_search(keyword, top_k=args.limit)
    except EmbeddingDimError as exc:
        print(json.dumps({
            "error": str(exc),
            "suggestion": "Re-run 'python -m vasp_query preprocess' with the same "
                          "embedding backend that built the index.",
        }, indent=2, ensure_ascii=False))
        return 1
    out = {"query": keyword, "count": len(results), "results": results}
    if args.debug:
        out["_debug"] = get_debug_log()
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0 if results else 1


def cmd_rag(args) -> int:
    """Semantic-only retrieval over VASP doc vectors (mirrors omx-db rag)."""
    import numpy as np

    keyword = args.keyword.strip()
    top_k = args.top_k
    if not keyword:
        print(json.dumps({
            "error": "No query provided",
            "suggestion": "Usage: vasp-query rag 'hybrid functional ENCUT'",
        }))
        return 1

    vectors = load_data_raw(DOC_VECTORS) if DOC_VECTORS.exists() else None
    meta = load_data(DOC_META) or []
    if not isinstance(meta, list):
        meta = []
    if vectors is None or len(meta) == 0:
        print(json.dumps({
            "error": "Document embeddings not available",
            "suggestion": "Run: python3 -m vasp_query preprocess (with embedding backend)",
        }))
        return 1
    if len(meta) != len(vectors):
        print(json.dumps({
            "error": f"doc_meta ({len(meta)}) / doc_vectors ({len(vectors)}) size mismatch",
            "suggestion": "Re-run: python3 -m vasp_query preprocess",
        }))
        return 1

    try:
        from dft_utils.embedding import embed, cosine_row_scores
        q = np.asarray(embed(keyword), dtype=np.float32)
        scores = cosine_row_scores(q, vectors)
        top_idx = np.argsort(-scores)[:top_k]
    except Exception as e:
        print(json.dumps({
            "error": f"RAG search failed: {e}",
            "suggestion": "Check NVIDIA_API_KEY, Ollama, or sentence-transformers availability.",
        }))
        return 1

    # Enrich tag snippets from tag_index when possible
    index = load_tag_index() or []
    by_title = {e.get("title", ""): e for e in index}

    results = []
    for idx in top_idx:
        m = meta[int(idx)]
        title = m.get("title") or m.get("id", "")
        if title.startswith("tag:"):
            title = title[4:]
        snippet = ""
        url = ""
        te = by_title.get(title)
        if te:
            snippet = (te.get("description") or "")[:240]
            url = te.get("url") or ""
        results.append({
            "title": title,
            "score": float(scores[int(idx)]),
            "snippet": snippet,
            "url": url,
            "type": m.get("type", "doc"),
            "id": m.get("id", title),
        })

    out = {"query": keyword, "count": len(results), "results": results}
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0 if results else 1



def cmd_stats(args) -> int:
    """Show tag statistics or list all tags with counts."""
    stats = load_data(TAG_STATS)
    if stats is None:
        print(json.dumps({"error": "tag_stats.json not found. Run: python -m vasp_query preprocess"}))
        return 1

    if args.tag:
        tag = args.tag.upper()
        if tag not in stats:
            matches = [k for k in stats if tag in k]
            if matches:
                if len(matches) == 1:
                    tag = matches[0]
                else:
                    print(json.dumps({"error": f"Ambiguous tag '{tag}'", "matches": matches}, indent=2, ensure_ascii=False))
                    return 1
            else:
                print(json.dumps({"error": f"Tag '{tag}' not found in stats database"}, indent=2, ensure_ascii=False))
                return 1

        top_k = args.top_k
        entry = stats[tag]
        if top_k and top_k < len(entry.get("top_values", [])):
            entry = {**entry, "top_values": entry["top_values"][:top_k]}

        print(json.dumps({tag: entry}, indent=2, ensure_ascii=False))
    else:
        all_tags = [
            {"tag": k, "count": v["count"], "frequency_pct": v["frequency"]}
            for k, v in stats.items()
        ]
        all_tags.sort(key=lambda x: -x["count"])
        print(json.dumps(all_tags, indent=2, ensure_ascii=False))

    return 0


def cmd_incar(args) -> int:
    """Query INCAR configurations by conditions."""
    conditions = {}
    for cv in args.conditions:
        if "=" not in cv:
            print(json.dumps({"error": f"Invalid condition '{cv}', use KEY=VALUE"}))
            return 1
        k, v = cv.split("=", 1)
        try:
            v = int(v)
        except ValueError:
            try:
                v = float(v)
            except ValueError:
                pass
        conditions[k] = v

    incar_data = load_json(INCAR_DATA)
    if incar_data is None:
        print(json.dumps({"error": f"Cannot load {INCAR_DATA}. Check that data/raw/incar_data.json exists."}))
        return 1

    def match_all(item):
        incar = item.get("incar", {})
        return all(incar.get(k) == v for k, v in conditions.items())

    def match_any(item):
        incar = item.get("incar", {})
        return any(incar.get(k) == v for k, v in conditions.items())

    matcher = match_any if args.any_match else match_all
    matches = [item for item in incar_data if matcher(item)]

    result = {
        "conditions": {k: str(v) for k, v in conditions.items()},
        "match_mode": "any" if args.any_match else "all",
        "count": len(matches),
    }

    if len(matches) <= 100:
        result["configs"] = matches[:100]
    else:
        result["configs"] = matches[:3]
        result["note"] = f"Showing 3 of {len(matches)} matches. Use --limit to adjust."

    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return 0


def cmd_related(args) -> int:
    index = load_tag_index()
    if index is None:
        print(json.dumps({"error": "tag_index.json not found. Run: python -m vasp_query preprocess"}))
        return 1

    tag = args.tag.upper()
    for entry in index:
        if entry["title"] == tag:
            related = entry.get("related", [])
            print(json.dumps({
                "tag": tag,
                "related_tags": related,
                "url": entry.get("url", ""),
            }, indent=2, ensure_ascii=False))
            return 0

    # Case-insensitive fallback
    for entry in index:
        if entry["title"].upper() == tag:
            related = entry.get("related", [])
            print(json.dumps({
                "tag": entry["title"],
                "related_tags": related,
                "url": entry.get("url", ""),
            }, indent=2, ensure_ascii=False))
            return 0

    print(json.dumps({"error": f"Tag '{tag}' not found"}, indent=2, ensure_ascii=False))
    return 1


def cmd_list(args) -> int:
    index = load_tag_index()
    if index is None:
        print(json.dumps({"error": "tag_index.json not found. Run: python -m vasp_query preprocess"}))
        return 1

    names = [entry["title"] for entry in index]
    print(json.dumps({"count": len(names), "tags": names}, indent=2, ensure_ascii=False))
    return 0


def cmd_fetch(args) -> int:
    """Fetch VASP wiki data."""
    from vasp_query.fetcher import fetch_all, fetch_check

    if args.check:
        result = fetch_check()
        if result["changed"]:
            print(f"Remote VASP wiki has changed since last fetch ({result.get('last_fetch', 'never')}).")
            print(f"  Pages: {result['page_count']} (was {result['last_page_count']})")
            print(f"  Last modified: {result['last_modified']}")
            if result["new_pages"]:
                print(f"  New pages: {', '.join(result['new_pages'][:10])}")
            if result["removed_pages"]:
                print(f"  Removed: {', '.join(result['removed_pages'][:5])}")
            print(f"  Run: python3 -m vasp_query fetch")
            return 1
        else:
            print(f"VASP wiki unchanged since {result.get('last_fetch', 'never')}.")
            print(f"  Pages: {result['page_count']}")
            print(f"  Last modified: {result['last_modified']}")
            return 0

    print("Fetching VASP wiki data (this may take ~15-20 minutes)...")
    count = fetch_all()
    print(f"Fetched {count} pages. Run: python3 -m vasp_query preprocess")
    return 0


def cmd_preprocess(args) -> int:
    """Run data preprocessing."""
    if args.check:
        stale = preprocess(check_only=True)
        if stale:
            print("Run: python -m vasp_query preprocess")
            return 1
        print("All data up to date.")
        return 0
    preprocess()
    return 0


def cmd_fullwiki(args) -> int:
    """Look up full wiki page content by title."""
    full = load_data(WIKI_FULL)
    if full is None:
        print(json.dumps({"error": "wiki_full.json not found. Run: python -m vasp_query preprocess"}))
        return 1

    title = args.title
    if title in full:
        print(json.dumps(full[title], indent=2, ensure_ascii=False))
    else:
        matches = [k for k in full if title.lower() in k.lower()]
        if matches:
            print(json.dumps({"hint": f"Found {len(matches)} similar pages", "matches": matches}, indent=2, ensure_ascii=False))
        else:
            print(json.dumps({"error": f"Page '{title}' not found"}, indent=2, ensure_ascii=False))
        return 1
    return 0


def cmd_cooccur(args) -> int:
    """Analyze co-occurrence of two tags in real INCAR configurations."""
    from collections import Counter

    tag_a = args.tag_a.upper()
    tag_b = args.tag_b.upper()

    incar_data = load_json(INCAR_DATA)
    if incar_data is None:
        print(json.dumps({"error": f"Cannot load {INCAR_DATA}."}))
        return 1

    total = len(incar_data)
    count_a = count_b = count_both = 0
    a_values: list[str] = []
    b_values: list[str] = []
    ab_pairs: list[tuple[str, str]] = []

    for item in incar_data:
        incar = item.get("incar", {})
        has_a = tag_a in incar
        has_b = tag_b in incar
        if has_a:
            count_a += 1
            a_values.append(str(incar[tag_a]))
        if has_b:
            count_b += 1
            b_values.append(str(incar[tag_b]))
        if has_a and has_b:
            count_both += 1
            ab_pairs.append((str(incar[tag_a]), str(incar[tag_b])))

    index = load_tag_index()
    wiki_related = False
    for entry in index or []:
        if entry["title"] == tag_a and tag_b in entry.get("related", []):
            wiki_related = True
            break
        if entry["title"] == tag_b and tag_a in entry.get("related", []):
            wiki_related = True
            break

    def top_n(items: list[str], n: int = 5):
        return [{"value": v, "count": c} for v, c in Counter(items).most_common(n)]

    def top_pairs(items: list[tuple[str, str]], n: int = 5):
        return [{"pair": f"{a}={b}", "count": c}
                for (a, b), c in Counter(items).most_common(n)]

    result = {
        "tag_a": tag_a,
        "tag_b": tag_b,
        "total_configs": total,
        "count_a": count_a,
        "frequency_a_pct": round(count_a / total * 100, 1) if total else 0,
        "count_b": count_b,
        "frequency_b_pct": round(count_b / total * 100, 1) if total else 0,
        "cooccur_count": count_both,
        "cooccur_pct": round(count_both / total * 100, 1) if total else 0,
        "wiki_related": wiki_related,
        "top_a_values": top_n(a_values),
        "top_b_values": top_n(b_values),
        "top_pairs": top_pairs(ab_pairs) if ab_pairs else [],
    }

    print(json.dumps(result, indent=2, ensure_ascii=False))

    return 0




def build_parser() -> argparse.ArgumentParser:
    parser = AgentArgumentParser(
        prog="vasp_query",
        suggested_command="vasp-query tag ENCUT",
        description="VASP INCAR Tag Query Tool — agent-friendly CLI for querying VASP parameters",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__import__('vasp_query').__version__}"
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # tag (+ keyword alias for CLI symmetry with omx-db)
    p_tag = subparsers.add_parser(
        "tag", aliases=["keyword"],
        help="Look up a specific INCAR tag (alias: keyword)",
    )
    p_tag.add_argument("tag", help="Tag name (e.g., LEFG, ENCUT)")
    # search
    p_search = subparsers.add_parser("search", help="Search tags, wiki pages, and VASP file formats by keyword")
    p_search.add_argument("keyword", help="Search keyword")
    p_search.add_argument("-n", "--limit", type=int, default=20, help="Max results (default: 20)")
    p_search.add_argument("-t", "--type", choices=["tag", "tutorial", "how_to", "best_practices", "faq", "reference", "other"],
                          help="Filter by result type")
    p_search.add_argument("--debug", action="store_true", help="Show intermediate search steps")

    # stats
    p_stats = subparsers.add_parser("stats", help="Show tag statistics")
    p_stats.add_argument("tag", nargs="?", help="Tag name (omit to list all)")
    p_stats.add_argument("-k", "--top-k", type=int, help="Number of top values to show (default: all)")

    # incar
    p_incar = subparsers.add_parser("incar", help="Query INCAR configs by conditions")
    p_incar.add_argument("conditions", nargs="+", help="KEY=VALUE conditions")
    p_incar.add_argument("--any-match", action="store_true", help="Match any condition instead of all")

    # related
    p_related = subparsers.add_parser("related", help="Show wiki-related tags for a given tag")
    p_related.add_argument("tag", help="Tag name")

    # list
    p_list = subparsers.add_parser("list", help="List all known tags")

    # preprocess
    p_pre = subparsers.add_parser("preprocess", help="Parse wiki and data files into structured JSON")
    p_pre.add_argument("--check", action="store_true", help="Detect stale raw data without running")

    # fetch
    p_fetch = subparsers.add_parser("fetch", help="Fetch latest VASP wiki data from vasp.at")
    p_fetch.add_argument("--check", action="store_true", help="Check remote for changes without downloading")

    # fullwiki (+ section alias for CLI symmetry with omx-db)
    p_fw = subparsers.add_parser(
        "fullwiki", aliases=["section"],
        help="Get full wiki page content (alias: section)",
    )
    p_fw.add_argument("title", help="Wiki page title")

    # cooccur
    p_co = subparsers.add_parser("cooccur", help="Analyze co-occurrence of two tags in real INCAR configs")
    p_co.add_argument("tag_a", help="First tag")
    p_co.add_argument("tag_b", help="Second tag")

    # hybrid (explicit; search already uses hybrid internally)
    p_hy = subparsers.add_parser(
        "hybrid", help="Hybrid FTS5/BM25 + semantic search (RRF)",
    )
    p_hy.add_argument("keyword", help="Search keyword")
    p_hy.add_argument("-n", "--limit", type=int, default=20, help="Max results")
    p_hy.add_argument("--debug", action="store_true", help="Show intermediate steps")

    # rag (semantic-only, mirrors omx-db rag)
    p_rag = subparsers.add_parser(
        "rag", help="Semantic RAG over VASP doc embeddings",
    )
    p_rag.add_argument("keyword", help="Natural language query")
    p_rag.add_argument("-k", "--top-k", type=int, default=10, dest="top_k",
                       help="Number of hits (default: 10)")



    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return 0
    commands = {
        "tag": cmd_tag,
        "keyword": cmd_tag,
        "search": cmd_search,
        "hybrid": cmd_hybrid,
        "rag": cmd_rag,
        "stats": cmd_stats,
        "incar": cmd_incar,
        "related": cmd_related,
        "list": cmd_list,
        "preprocess": cmd_preprocess,
        "fetch": cmd_fetch,
        "fullwiki": cmd_fullwiki,
        "section": cmd_fullwiki,
        "cooccur": cmd_cooccur,
    }

    return commands[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
