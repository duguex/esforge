#!/usr/bin/env python3
"""Full 700-dir / 14-user bidirectional round-trip benchmark:
dir -> decompile_dir -> CalcSpec -> compile_spec -> re-decompile (+ stratified live VASP 6.6.1 --dry-run).
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from vasp_guard.decompiler import decompile_dir
from evals.vasp_guard_harness.corpus_full_audit import discover_all_users

DATA_DIR = Path(__file__).resolve().parent / "data"
CACHE_PATH = DATA_DIR / "corpus_dirs_700.json"
OUT_PATH = DATA_DIR / "roundtrip_700_report.json"


def _eval_one(item: tuple[str, Path, bool]) -> dict[str, Any]:
    user, calc_dir, do_dryrun = item
    try:
        res = decompile_dir(
            calc_dir,
            include_extra_overrides=False,
            roundtrip_check=True,
            verify_dryrun=do_dryrun,
        )
        rt = res["roundtrip"]
        return {
            "user": user,
            "dir": str(calc_dir),
            "decompile_ok": True,
            "roundtrip_ok": rt["ok"],
            "preflight_ok": rt["preflight_ok"],
            "dryrun_ok": rt["dryrun_ok"],
            "semantic_mismatches": rt["semantic_mismatches"],
            "n_typo_tags": len(res["unknown_or_typo_tags"]),
            "typo_tags": sorted(res["unknown_or_typo_tags"].keys()),
            "n_dropped_conflicts": len(res["dropped_conflicts"]),
            "task": res["spec"]["task"],
            "xc": res["spec"]["xc"],
            "vdw": res["spec"]["vdw"],
            "spin": res["spec"]["spin"]["mode"],
            "error": None,
        }
    except Exception as exc:
        return {
            "user": user,
            "dir": str(calc_dir),
            "decompile_ok": False,
            "roundtrip_ok": False,
            "preflight_ok": False,
            "dryrun_ok": False if do_dryrun else None,
            "semantic_mismatches": [],
            "n_typo_tags": 0,
            "typo_tags": [],
            "n_dropped_conflicts": 0,
            "error": str(exc),
        }


def main() -> int:
    t0 = time.time()
    if CACHE_PATH.is_file():
        items = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        print(f"Loaded {len(items)} cached dirs from {CACHE_PATH}", flush=True)
    else:
        items = discover_all_users(max_per_user=50)
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        CACHE_PATH.write_text(json.dumps(items, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Discovered & cached {len(items)} valid dirs in {time.time() - t0:.1f}s", flush=True)

    by_user: dict[str, list[Path]] = defaultdict(list)
    for it in items:
        by_user[it["user"]].append(Path(it["dir"]))
    users = sorted(by_user.keys())
    print(f"Total: {len(items)} valid dirs across {len(users)} users", flush=True)

    # Select up to 5 dirs per user (~70 dirs total) for live VASP 6.6.1 --dry-run round-trip
    dryrun_set: set[str] = set()
    for u in users:
        for d in by_user[u][:5]:
            dryrun_set.add(str(d))

    fast_items = [(u, d, False) for u in users for d in by_user[u] if str(d) not in dryrun_set]
    dryrun_items = [(u, d, True) for u in users for d in by_user[u] if str(d) in dryrun_set]

    t1 = time.time()
    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        records.extend(ex.map(_eval_one, fast_items))
    print(f"Completed {len(fast_items)} semantic+preflight roundtrips in {time.time() - t1:.1f}s", flush=True)

    t2 = time.time()
    with ThreadPoolExecutor(max_workers=4) as ex:
        records.extend(ex.map(_eval_one, dryrun_items))
    print(f"Completed {len(dryrun_items)} live --dry-run roundtrips in {time.time() - t2:.1f}s", flush=True)

    total = len(records)
    dec_ok = sum(1 for r in records if r["decompile_ok"])
    pf_ok = sum(1 for r in records if r["preflight_ok"])
    sem_ok = sum(1 for r in records if r["decompile_ok"] and not r["semantic_mismatches"])
    rt_ok = sum(1 for r in records if r["roundtrip_ok"])
    dr_records = [r for r in records if r["dryrun_ok"] is not None]
    dr_ok = sum(1 for r in dr_records if r["dryrun_ok"])

    mismatch_counter: Counter[str] = Counter()
    typo_counter: Counter[str] = Counter()
    conflict_dirs = 0
    failures: list[dict[str, Any]] = []
    per_user: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "roundtrip_ok": 0, "sem_ok": 0, "dr_total": 0, "dr_ok": 0})

    for r in records:
        u = r["user"]
        per_user[u]["total"] += 1
        if r["roundtrip_ok"]:
            per_user[u]["roundtrip_ok"] += 1
        if r["decompile_ok"] and not r["semantic_mismatches"]:
            per_user[u]["sem_ok"] += 1
        if r["dryrun_ok"] is not None:
            per_user[u]["dr_total"] += 1
            if r["dryrun_ok"]:
                per_user[u]["dr_ok"] += 1
        for m in r["semantic_mismatches"]:
            mismatch_counter[m.split(":")[0]] += 1
        for t in r["typo_tags"]:
            typo_counter[t] += 1
        if r["n_dropped_conflicts"] > 0:
            conflict_dirs += 1
        if not r["roundtrip_ok"]:
            failures.append(r)

    summary = {
        "elapsed_sec": round(time.time() - t0, 1),
        "total_dirs": total,
        "total_users": len(users),
        "decompile_ok": dec_ok,
        "semantic_idempotent_ok": sem_ok,
        "preflight_ok": pf_ok,
        "roundtrip_full_ok": rt_ok,
        "live_dryrun_total": len(dr_records),
        "live_dryrun_ok": dr_ok,
        "mismatch_field_counts": dict(mismatch_counter.most_common()),
        "top_typo_tags_detected": dict(typo_counter.most_common(15)),
        "dirs_with_ncore_npar_conflict_cleaned": conflict_dirs,
        "per_user": dict(per_user),
        "failures": failures[:30],
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "failures"}, ensure_ascii=False, indent=2), flush=True)
    print(f"Failure count: {len(failures)} (first 10 shown below)", flush=True)
    for f in failures[:10]:
        print("  FAIL:", f["dir"], "mismatches=", f["semantic_mismatches"], "pf=", f["preflight_ok"], "dr=", f["dryrun_ok"], "err=", f["error"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
