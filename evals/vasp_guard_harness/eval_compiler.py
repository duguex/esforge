#!/usr/bin/env python3
"""Harness Phase 2: Measure Metric 2 (Corpus Expressiveness) & Metric 1 Before-vs-After (Veteran vs Compiled)."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from vasp_guard.compiler import compile_spec
from vasp_guard.parsers import expand_vasp_list, parse_fortran_bool, parse_incar, parse_poscar, parse_potcar

BASELINE_PATH = Path(__file__).resolve().parent / "data/baseline_report.json"
OUT_PATH = Path(__file__).resolve().parent / "data/compiler_eval_report.json"


def decompile_dir_to_spec(calc_dir: Path) -> dict[str, Any]:
    """Reverse-extract high-level orthogonal CalcSpec from a real historical VASP directory."""
    inc = parse_incar(calc_dir / "INCAR")
    pos = parse_poscar(calc_dir / "POSCAR")
    pot = parse_potcar(calc_dir / "POTCAR")
    tags = inc["tags"]

    # 1. Task
    ibrion_raw = tags.get("IBRION", "").split()[0] if tags.get("IBRION", "").split() else ""
    nsw_raw = tags.get("NSW", "0").split()[0] if tags.get("NSW", "").split() else "0"
    isif_raw = tags.get("ISIF", "2").split()[0] if tags.get("ISIF", "").split() else "2"
    ibrion = int(ibrion_raw) if ibrion_raw.lstrip("-").isdigit() else -1
    nsw = int(nsw_raw) if nsw_raw.lstrip("-").isdigit() else 0
    isif = int(isif_raw) if isif_raw.lstrip("-").isdigit() else 2

    if parse_fortran_bool(tags.get("LDMATRIX")) is True:
        task = "zfs"
    elif parse_fortran_bool(tags.get("LHYPERFINE")) is True:
        task = "hyperfine"
    elif ibrion in (5, 6):
        task = "freq"
    elif nsw > 0 and ibrion in (1, 2, 3):
        task = "relax_cell" if isif == 3 else "relax_ions"
    elif "band" in calc_dir.name.lower() or tags.get("ICHARG", "").strip() == "11":
        task = "band"
    else:
        task = "static"

    # 2. XC
    if parse_fortran_bool(tags.get("LHFCALC")) is True:
        hfscreen = float(tags.get("HFSCREEN", "0").split()[0]) if tags.get("HFSCREEN", "").split() else 0.0
        xc = "hse06" if hfscreen > 0.05 else "pbe0"
    elif "METAGGA" in tags:
        xc = "r2scan"
    elif tags.get("GGA", "").strip().upper() == "PS":
        xc = "pbesol"
    else:
        xc = "pbe"

    # 3. vdW
    ivdw = tags.get("IVDW", "0").split()[0] if tags.get("IVDW", "").split() else "0"
    vdw = {"11": "d3", "12": "d3bj", "13": "d4"}.get(ivdw, "none")

    # 4. DFT+U
    dft_u = None
    if parse_fortran_bool(tags.get("LDAU")) is True:
        sp_list = pos["canonical_species"] if pos["vasp_format"] == 5 else pot["elements"]
        u_vals = expand_vasp_list(tags.get("LDAUU", ""))
        j_vals = expand_vasp_list(tags.get("LDAUJ", ""))
        l_vals = expand_vasp_list(tags.get("LDAUL", ""))
        u_map, j_map, l_map = {}, {}, {}
        for idx, sp in enumerate(sp_list):
            lv = int(float(l_vals[idx])) if idx < len(l_vals) else -1
            uv = float(u_vals[idx]) if idx < len(u_vals) else 0.0
            jv = float(j_vals[idx]) if idx < len(j_vals) else 0.0
            if lv >= 0 and (uv > 0 or jv > 0):
                u_map[sp] = uv
                if jv > 0:
                    j_map[sp] = jv
                l_map[sp] = lv
        if u_map:
            dft_u = {"u_values": u_map, "j_values": j_map, "l_values": l_map}

    # 5. Spin
    if parse_fortran_bool(tags.get("LSORBIT")) is True:
        spin: dict[str, Any] = {"mode": "soc"}
    elif parse_fortran_bool(tags.get("LNONCOLLINEAR")) is True:
        spin = {"mode": "noncollinear"}
    elif tags.get("ISPIN", "").strip() == "2":
        spin = {"mode": "collinear"}
        if "NUPDOWN" in tags:
            try:
                spin["nupdown"] = float(tags["NUPDOWN"].split()[0])
            except ValueError:
                pass
    else:
        spin = {"mode": "nonmagnetic"}

    # 6. Charge from NELECT - neutral
    charge = 0.0
    if "NELECT" in tags and pos["n_species"] == pot["n_datasets"]:
        zvals = [float(d["zval"]) for d in pot["datasets"] if d["zval"] is not None]
        if len(zvals) == pos["n_species"]:
            neutral = sum(c * z for c, z in zip(pos["counts"], zvals))
            try:
                ne = float(tags["NELECT"].split()[0])
                q = round(neutral - ne, 4)
                if abs(q) > 0.01 and abs(q) <= 10.0:
                    charge = q
            except ValueError:
                pass

    return {
        "system": calc_dir.name,
        "task": task,
        "xc": xc,
        "vdw": vdw,
        "dft_u": dft_u,
        "spin": spin,
        "charge": charge,
        "accuracy": "standard",
        "tuning": {"smearing": "auto", "scf_stability": "default", "write_outputs": "minimal"},
    }


def eval_one(row: dict[str, Any]) -> dict[str, Any]:
    src = Path(row["dir"])
    spec = decompile_dir_to_spec(src)
    tmp_dir = Path(tempfile.mkdtemp(prefix="vg_compile_eval_"))
    try:
        for f in ("POSCAR", "POTCAR", "KPOINTS"):
            if (src / f).is_file():
                shutil.copy2(src / f, tmp_dir / f)
        t0 = time.monotonic()
        res = compile_spec(tmp_dir, spec, verify_with_vasp_dryrun=True)
        dt = round(time.monotonic() - t0, 2)
        pf = res["preflight"]
        vd = res["vasp_dryrun"]
        vo = (vd or {}).get("verify_outcar") or {}
        vdiff = vo.get("vasprun_diff") or {}
        return {
            "dir": row["dir"],
            "combo": row["combo"],
            "n_atoms": row["n_atoms"],
            "spec_summary": f"task={spec['task']} xc={spec['xc']} spin={spec['spin']['mode']} vdw={spec['vdw']} q={spec['charge']:g} U={bool(spec['dft_u'])}",
            "needs_overrides": bool(spec.get("overrides")),
            "before_preflight_ok": row["preflight_ok"],
            "before_oracle_ok": row["oracle_dry_run_ok"],
            "before_drift": row["xml_drifted_tags"],
            "after_binary": res["recommended_binary"],
            "after_preflight_ok": bool(pf and pf["ok"]),
            "after_preflight_errors": [e["code"] for e in (pf["errors"] if pf else [])],
            "after_oracle_ok": bool(vd and vd["ok"]),
            "after_dry_run_sec": dt,
            "after_ignored": [x["tag"] for x in vdiff.get("ignored_tags", [])],
            "after_drift": [f"{x['tag']}({x['incar_value']}->{x['effective_value']})" for x in vdiff.get("drifted_tags", [])],
            "after_verify_errors": [e["code"] for e in vo.get("errors", [])],
            "rationale": res["rationale"],
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> int:
    base = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    rows = base["rows"]
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(eval_one, rows))

    n = len(results)
    before_pf = sum(1 for r in results if r["before_preflight_ok"])
    before_or = sum(1 for r in results if r["before_oracle_ok"])
    after_pf = sum(1 for r in results if r["after_preflight_ok"])
    after_or = sum(1 for r in results if r["after_oracle_ok"])
    zero_override = sum(1 for r in results if not r["needs_overrides"])

    for idx, r in enumerate(results, 1):
        print(
            f"  [{idx:2d}/{n}] {r['n_atoms']:2d}at {r['after_binary']:8s} | {r['spec_summary'][:54]:54s} | "
            f"Before: PF={'OK' if r['before_preflight_ok'] else 'BLK'} OR={'PASS' if r['before_oracle_ok'] else 'FAIL'} -> "
            f"After: PF={'OK' if r['after_preflight_ok'] else 'BLK'} OR={'PASS' if r['after_oracle_ok'] else 'FAIL'} ({r['after_dry_run_sec']:4.1f}s)"
        )
        if not r["after_oracle_ok"] or not r["after_preflight_ok"]:
            print(f"       ERRORS: pf={r['after_preflight_errors']} vo={r['after_verify_errors']} ign={r['after_ignored']} drift={r['after_drift']}")

    summary = {
        "corpus_size": n,
        "metric2_zero_override_expressiveness": f"{zero_override}/{n} ({zero_override/n*100:.1f}%)",
        "before_preflight_pass": f"{before_pf}/{n} ({before_pf/n*100:.1f}%)",
        "after_preflight_pass": f"{after_pf}/{n} ({after_pf/n*100:.1f}%)",
        "before_oracle_zero_drift_pass": f"{before_or}/{n} ({before_or/n*100:.1f}%)",
        "after_oracle_zero_drift_pass": f"{after_or}/{n} ({after_or/n*100:.1f}%)",
        "results": results,
    }
    OUT_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== HARNESS PHASE 2: BEFORE vs AFTER SCOREBOARD ===")
    print(f"Metric 2 (Zero-Override Expressiveness): {summary['metric2_zero_override_expressiveness']}")
    print(f"Preflight Pass Rate:                     {summary['before_preflight_pass']}  -->  {summary['after_preflight_pass']}")
    print(f"Metric 1 (Oracle Zero-Drift Pass Rate):  {summary['before_oracle_zero_drift_pass']}  -->  {summary['after_oracle_zero_drift_pass']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
