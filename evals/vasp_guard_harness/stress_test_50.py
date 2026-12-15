#!/usr/bin/env python3
"""Harness Phase 3A: 50-dir real-world corpus stress test (Preflight on 50 + live VASP --dry-run on 24)."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from vasp_guard.compiler import compile_spec
from evals.vasp_guard_harness.eval_compiler import decompile_dir_to_spec
from evals.vasp_guard_harness.run_baseline import _classify_combo
from vasp_guard.parsers import parse_incar, parse_poscar, parse_potcar

OUT_PATH = Path(__file__).resolve().parent / "data/stress_50_report.json"


def gather_dirs(root: Path = Path("/mnt/shared/home"), target: int = 50) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    combo_counts: Counter[str] = Counter()
    seen: set[str] = set()

    for user_dir in sorted(root.iterdir()):
        if len(selected) >= target:
            break
        if not user_dir.is_dir() or user_dir.name.startswith("."):
            continue
        visited = 0
        base_depth = len(user_dir.parts)
        for dirpath, dirnames, filenames in os.walk(user_dir, topdown=True, followlinks=False):
            visited += 1
            if visited > 300 or len(selected) >= target:
                dirnames[:] = []
                break
            p = Path(dirpath)
            if len(p.parts) - base_depth >= 4:
                dirnames[:] = []
            dirnames[:] = [
                d for d in sorted(dirnames)
                if not d.startswith(".") and d not in ("__pycache__", "node_modules", ".venv", "archive", "backup")
            ][:30]
            if {"INCAR", "POSCAR", "POTCAR", "KPOINTS"}.issubset(set(filenames)):
                sp = str(p)
                if sp in seen:
                    continue
                try:
                    pos = parse_poscar(p / "POSCAR")
                    if pos["n_atoms"] <= 0 or pos["n_atoms"] > 80:
                        continue
                    pot = parse_potcar(p / "POTCAR")
                    if pot["corrupted_segments"] or pot["n_datasets"] != pos["n_species"]:
                        continue
                    inc = parse_incar(p / "INCAR")
                    if not inc["tags"]:
                        continue
                except Exception:
                    continue
                combo = _classify_combo(inc["tags"])
                if combo_counts[combo] >= 6:
                    continue
                seen.add(sp)
                combo_counts[combo] += 1
                selected.append({"dir": sp, "user": user_dir.name, "combo": combo, "n_atoms": pos["n_atoms"]})
    return selected


def test_one(item: dict[str, Any], do_dryrun: bool) -> dict[str, Any]:
    src = Path(item["dir"])
    tmp_dir = Path(tempfile.mkdtemp(prefix="vg_stress50_"))
    try:
        for f in ("POSCAR", "POTCAR", "KPOINTS"):
            shutil.copy2(src / f, tmp_dir / f)
        spec = decompile_dir_to_spec(src)
        t0 = time.monotonic()
        res = compile_spec(tmp_dir, spec, verify_with_vasp_dryrun=do_dryrun)
        dt = round(time.monotonic() - t0, 2)
        pf = res["preflight"]
        vd = res["vasp_dryrun"]
        vo = (vd or {}).get("verify_outcar") or {}
        vdiff = vo.get("vasprun_diff") or {}
        return {
            "dir": item["dir"],
            "user": item["user"],
            "combo": item["combo"],
            "n_atoms": item["n_atoms"],
            "binary": res["recommended_binary"],
            "preflight_ok": bool(pf and pf["ok"]),
            "preflight_errors": [e["code"] for e in (pf["errors"] if pf else [])],
            "ran_dryrun": do_dryrun,
            "oracle_ok": bool(vd and vd["ok"]) if do_dryrun else None,
            "sec": dt,
            "ignored": [x["tag"] for x in vdiff.get("ignored_tags", [])],
            "drift": [f"{x['tag']}({x['incar_value']}->{x['effective_value']})" for x in vdiff.get("drifted_tags", [])],
            "verify_errors": [e["code"] for e in vo.get("errors", [])],
        }
    except Exception as exc:
        return {
            "dir": item["dir"],
            "user": item["user"],
            "combo": item["combo"],
            "n_atoms": item["n_atoms"],
            "preflight_ok": False,
            "preflight_errors": [f"EXCEPTION: {exc}"],
            "ran_dryrun": do_dryrun,
            "oracle_ok": False if do_dryrun else None,
            "sec": 0.0,
            "ignored": [],
            "drift": [],
            "verify_errors": [str(exc)],
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> int:
    dirs = gather_dirs(target=50)
    # Run live VASP --dry-run on first 20 diverse small/medium dirs, Preflight on all 50
    dryrun_set = set()
    seen_c = set()
    for i, item in enumerate(dirs):
        if len(dryrun_set) < 20 and (item["combo"] not in seen_c or i < 20):
            if item["n_atoms"] <= 64:
                dryrun_set.add(i)
                seen_c.add(item["combo"])

    tasks = [(item, i in dryrun_set) for i, item in enumerate(dirs)]
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda args: test_one(*args), tasks))
    total_sec = round(time.monotonic() - t0, 2)

    n = len(results)
    pf_ok = sum(1 for r in results if r["preflight_ok"])
    dr_rows = [r for r in results if r["ran_dryrun"]]
    dr_ok = sum(1 for r in dr_rows if r["oracle_ok"])
    users = sorted({r["user"] for r in results})
    combos = sorted({r["combo"] for r in results})

    summary = {
        "total_dirs": n,
        "users_covered": len(users),
        "unique_physics_combos": len(combos),
        "preflight_pass": f"{pf_ok}/{n} ({pf_ok/max(1,n)*100:.1f}%)",
        "live_dryrun_pass": f"{dr_ok}/{len(dr_rows)} ({dr_ok/max(1,len(dr_rows))*100:.1f}%)",
        "elapsed_sec": total_sec,
        "failures": [r for r in results if (not r["preflight_ok"]) or (r["ran_dryrun"] and not r["oracle_ok"])],
        "results": results,
    }
    OUT_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"50-Dir Stress Test finished in {total_sec}s across {len(users)} users, {len(combos)} unique physics combos:")
    print(f"  Preflight Pass:      {summary['preflight_pass']}")
    print(f"  Live VASP --dry-run: {summary['live_dryrun_pass']}")
    if summary["failures"]:
        print(f"  Failures ({len(summary['failures'])}):")
        for f in summary["failures"]:
            print("   *", f["dir"], "| pf=", f["preflight_errors"], "| vo=", f["verify_errors"], "| ign=", f["ignored"], "| drift=", f["drift"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
