#!/usr/bin/env python3
"""Milestone A: Full 15-user /mnt/shared/home corpus audit (all valid dirs preflight + 100+ live VASP --dry-run)."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from vasp_guard.compiler import compile_spec
from evals.vasp_guard_harness.eval_compiler import decompile_dir_to_spec
from evals.vasp_guard_harness.run_baseline import _classify_combo
from vasp_guard.parsers import parse_fortran_bool, parse_incar, parse_kpoints, parse_poscar, parse_potcar

OUT_PATH = Path(__file__).resolve().parent / "data/corpus_full_audit.json"


def detect_features(tags: dict[str, str], kpoints: dict[str, Any] | None) -> list[str]:
    feats: list[str] = []
    if "IMAGES" in tags:
        feats.append("NEB")
    ibr = tags.get("IBRION", "").split()[0] if tags.get("IBRION", "").split() else ""
    if ibr in ("7", "8") or parse_fortran_bool(tags.get("LEPSILON")) is True:
        feats.append("DFPT/Dielectric")
    if parse_fortran_bool(tags.get("LOPTICS")) is True or "GW" in tags.get("ALGO", "").upper():
        feats.append("Optics/GW")
    if "IDIPOL" in tags or parse_fortran_bool(tags.get("LDIPOL")) is True:
        feats.append("Dipole")
    if parse_fortran_bool(tags.get("LSORBIT")) is True or parse_fortran_bool(tags.get("LNONCOLLINEAR")) is True:
        feats.append("SOC/NCL")
    if parse_fortran_bool(tags.get("LHFCALC")) is True:
        feats.append("Hybrid")
    if "METAGGA" in tags:
        feats.append("MetaGGA")
    if parse_fortran_bool(tags.get("LDAU")) is True:
        feats.append("DFT+U")
    if "NUPDOWN" in tags:
        feats.append("NUPDOWN")
    if "NELECT" in tags:
        feats.append("NELECT")
    if "IVDW" in tags:
        feats.append("vdW")
    if kpoints and kpoints.get("mode") == "Line-mode":
        feats.append("Band-LineMode")
    if ibr in ("5", "6"):
        feats.append("Freq")
    if parse_fortran_bool(tags.get("LDMATRIX")) is True:
        feats.append("ZFS")
    if parse_fortran_bool(tags.get("LHYPERFINE")) is True:
        feats.append("Hyperfine")
    return feats or ["Standard-PBE"]


def discover_all_users(root: Path = Path("/mnt/shared/home"), max_per_user: int = 50) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for user_dir in sorted(root.iterdir()):
        if not user_dir.is_dir() or user_dir.name.startswith("."):
            continue
        user_count = 0
        visited = 0
        base_depth = len(user_dir.parts)
        for dirpath, dirnames, filenames in os.walk(user_dir, topdown=True, followlinks=False):
            visited += 1
            if visited > 1200 or user_count >= max_per_user:
                dirnames[:] = []
                break
            p = Path(dirpath)
            if len(p.parts) - base_depth >= 6:
                dirnames[:] = []
            dirnames[:] = [
                d for d in sorted(dirnames)
                if not d.startswith(".") and d not in ("__pycache__", "node_modules", ".venv", "venv", "archive", "backup")
            ][:40]
            if {"INCAR", "POSCAR", "POTCAR", "KPOINTS"}.issubset(set(filenames)):
                try:
                    pos = parse_poscar(p / "POSCAR")
                    if pos["n_atoms"] <= 0:
                        continue
                    pot = parse_potcar(p / "POTCAR")
                    if pot["corrupted_segments"] or pot["n_datasets"] != pos["n_species"]:
                        continue
                    inc = parse_incar(p / "INCAR")
                    if not inc["tags"]:
                        continue
                    kp = parse_kpoints(p / "KPOINTS")
                except Exception:
                    continue
                combo = _classify_combo(inc["tags"])
                feats = detect_features(inc["tags"], kp)
                items.append({
                    "dir": str(p),
                    "user": user_dir.name,
                    "combo": combo,
                    "features": feats,
                    "n_atoms": pos["n_atoms"],
                })
                user_count += 1
    return items


def run_one(args: tuple[dict[str, Any], bool]) -> dict[str, Any]:
    item, do_dryrun = args
    src = Path(item["dir"])
    tmp_dir = Path(tempfile.mkdtemp(prefix="vg_full_"))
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
            "features": item["features"],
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
            "features": item["features"],
            "n_atoms": item["n_atoms"],
            "binary": None,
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
    t0 = time.monotonic()
    items = discover_all_users(max_per_user=50)
    disc_sec = round(time.monotonic() - t0, 2)
    print(f"Discovered {len(items)} valid VASP dirs across {len({x['user'] for x in items})} users in {disc_sec}s", flush=True)

    # Select 120 stratified dirs across ALL users & ALL combos (n_atoms <= 108) for live VASP --dry-run
    by_user: dict[str, list[int]] = defaultdict(list)
    for idx, it in enumerate(items):
        if it["n_atoms"] <= 108:
            by_user[it["user"]].append(idx)

    dryrun_indices: set[int] = set()
    # Round-robin across users so EVERY user gets represented in live --dry-run
    round_idx = 0
    while len(dryrun_indices) < min(120, sum(len(v) for v in by_user.values())):
        added = False
        for u in sorted(by_user.keys()):
            if round_idx < len(by_user[u]):
                dryrun_indices.add(by_user[u][round_idx])
                added = True
                if len(dryrun_indices) >= 120:
                    break
        if not added:
            break
        round_idx += 1

    print(f"Running Preflight on all {len(items)} dirs + live VASP 6.6.1 --dry-run on {len(dryrun_indices)} stratified dirs...", flush=True)
    tasks = [(it, idx in dryrun_indices) for idx, it in enumerate(items)]
    t1 = time.monotonic()
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(run_one, tasks))
    run_sec = round(time.monotonic() - t1, 2)

    feat_counts: Counter[str] = Counter()
    user_counts: Counter[str] = Counter()
    pf_err_counts: Counter[str] = Counter()
    dr_err_counts: Counter[str] = Counter()
    drift_counts: Counter[str] = Counter()

    for r in results:
        user_counts[r["user"]] += 1
        for f in r["features"]:
            feat_counts[f] += 1
        for e in r["preflight_errors"]:
            pf_err_counts[e] += 1
        if r["ran_dryrun"] and not r["oracle_ok"]:
            for e in r["verify_errors"]:
                dr_err_counts[e] += 1
            for dr in r["drift"]:
                drift_counts[dr] += 1

    pf_ok = sum(1 for r in results if r["preflight_ok"])
    dr_rows = [r for r in results if r["ran_dryrun"]]
    dr_ok = sum(1 for r in dr_rows if r["oracle_ok"])
    dr_users = sorted({r["user"] for r in dr_rows})

    failures_dr = [r for r in dr_rows if not r["oracle_ok"]]
    failures_pf = [r for r in results if not r["preflight_ok"]]

    report = {
        "total_valid_dirs": len(results),
        "users_discovered": len(user_counts),
        "user_dir_counts": dict(user_counts.most_common()),
        "feature_distribution": dict(feat_counts.most_common()),
        "preflight_pass": f"{pf_ok}/{len(results)} ({pf_ok/max(1,len(results))*100:.1f}%)",
        "preflight_error_counts": dict(pf_err_counts.most_common()),
        "live_dryrun_users": len(dr_users),
        "live_dryrun_pass": f"{dr_ok}/{len(dr_rows)} ({dr_ok/max(1,len(dr_rows))*100:.1f}%)",
        "live_dryrun_error_counts": dict(dr_err_counts.most_common()),
        "live_dryrun_drift_counts": dict(drift_counts.most_common()),
        "elapsed_sec": round(disc_sec + run_sec, 2),
        "dryrun_failures_sample": failures_dr[:25],
        "preflight_failures_sample": failures_pf[:25],
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== MILESTONE A: FULL 15-USER CORPUS AUDIT ({report['elapsed_sec']}s) ===", flush=True)
    print(f"  Dirs / Users:        {len(results)} dirs across {len(user_counts)} users", flush=True)
    print(f"  Preflight Pass:      {report['preflight_pass']} | errors={dict(pf_err_counts)}", flush=True)
    print(f"  Live VASP --dry-run: {report['live_dryrun_pass']} across {len(dr_users)} users", flush=True)
    print(f"  Dry-run errors:      {dict(dr_err_counts)}", flush=True)
    print(f"  Dry-run drifts:      {dict(drift_counts)}", flush=True)
    print(f"  Feature coverage:    {dict(feat_counts.most_common())}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
