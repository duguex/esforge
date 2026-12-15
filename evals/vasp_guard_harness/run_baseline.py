#!/usr/bin/env python3
"""Harness Phase 1: Stratified real-world corpus baseline for Metric 1 (Oracle Zero-Drift) & Metric 3 (Veteran Delta)."""

from __future__ import annotations

import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from vasp_guard.parsers import parse_fortran_bool, parse_incar, parse_poscar
from vasp_guard.preflight import run_preflight
from vasp_guard.tag_vocab import load_valid_incar_tags
from vasp_guard.verify import NON_XML_ECHOED_TAGS, run_local_probe

REPORT_PATH = Path(__file__).resolve().parent / "data/baseline_report.json"


def _classify_combo(tags: dict[str, str]) -> str:
    feats = []
    if parse_fortran_bool(tags.get("LHFCALC")) is True:
        feats.append("HSE")
    if parse_fortran_bool(tags.get("LSORBIT")) is True or parse_fortran_bool(tags.get("LNONCOLLINEAR")) is True:
        feats.append("SOC")
    if tags.get("ISPIN", "").strip() == "2":
        feats.append("ISPIN=2")
    if parse_fortran_bool(tags.get("LDAU")) is True:
        feats.append("DFT+U")
    if "NELECT" in tags:
        feats.append("NELECT")
    if tags.get("IVDW", "").strip() not in ("", "0"):
        feats.append("vdW")
    if "METAGGA" in tags:
        feats.append("metaGGA")
    nsw = tags.get("NSW", "0").split()[0] if tags.get("NSW", "").split() else "0"
    feats.append("Relax" if (nsw.lstrip("-").isdigit() and int(nsw) > 0) else "Static")
    return " + ".join(feats)


def select_stratified_corpus(root: Path = Path("/mnt/shared/home"), max_per_combo: int = 2, max_total: int = 20) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    combo_counts: Counter[str] = Counter()
    seen_dirs: set[str] = set()

    # Seed 2 known interesting historical directories first if present
    priority_dirs = [
        Path("/mnt/shared/home/qling/altermag/2D/1PdO-2D/band"),
        Path("/mnt/shared/home/2sidesniddle/vasp/CsPbBr3/defect/Bi_Cs1_0"),
    ]

    def try_add(p: Path, force: bool = False) -> bool:
        sp = str(p)
        if sp in seen_dirs:
            return False
        if not all((p / f).is_file() and (p / f).stat().st_size > 0 for f in ("INCAR", "POSCAR", "POTCAR", "KPOINTS")):
            return False
        try:
            pos = parse_poscar(p / "POSCAR")
            if pos["n_atoms"] > 64 or pos["n_atoms"] <= 0:
                return False
            inc = parse_incar(p / "INCAR")
        except Exception:
            return False
        combo = _classify_combo(inc["tags"])
        if not force and combo_counts[combo] >= max_per_combo:
            return False
        seen_dirs.add(sp)
        combo_counts[combo] += 1
        selected.append({"dir": sp, "combo": combo, "n_atoms": pos["n_atoms"], "tags": inc["tags"]})
        return True

    for pd in priority_dirs:
        if pd.is_dir():
            try_add(pd, force=True)

    for user_dir in sorted(root.iterdir()):
        if len(selected) >= max_total:
            break
        if not user_dir.is_dir() or user_dir.name.startswith("."):
            continue
        visited = 0
        base_depth = len(user_dir.parts)
        for dirpath, dirnames, filenames in os.walk(user_dir, topdown=True, followlinks=False):
            visited += 1
            if visited > 250 or len(selected) >= max_total:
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
                try_add(p)

    return selected


def audit_veteran_deltas(tags: dict[str, str], n_atoms: int, valid_v66_tags: set[str], probe_res: dict[str, Any]) -> list[dict[str, str]]:
    deltas: list[dict[str, str]] = []

    # 1. Typos / tags absent from VASP 6.6.0 source
    for k in sorted(tags.keys()):
        if k not in valid_v66_tags and k not in NON_XML_ECHOED_TAGS:
            deltas.append({"code": "TYPO_OR_UNKNOWN_TAG", "detail": f"{k}={tags[k]} 不在 VASP 6.6.0 893 个源码标签中"})

    # 2. Missing LASPH=.TRUE. for non-spherical methods (+U / HSE / metaGGA / SOC)
    non_sph = (
        parse_fortran_bool(tags.get("LDAU")) is True
        or parse_fortran_bool(tags.get("LHFCALC")) is True
        or parse_fortran_bool(tags.get("LSORBIT")) is True
        or "METAGGA" in tags
    )
    if non_sph and parse_fortran_bool(tags.get("LASPH")) is not True:
        deltas.append({"code": "MISSING_LASPH_NON_SPHERICAL", "detail": "使用 +U/HSE/metaGGA/SOC 但未开 LASPH=.TRUE.（VASP 官方与 DefectSkills 均强推荐开启）"})

    # 3. Missing LMAXMIX >= 4 for DFT+U or SOC
    if (parse_fortran_bool(tags.get("LDAU")) is True or parse_fortran_bool(tags.get("LSORBIT")) is True):
        lm = tags.get("LMAXMIX", "").split()[0] if tags.get("LMAXMIX", "").split() else ""
        lm_val = int(lm) if lm.isdigit() else 2
        if lm_val < 4:
            deltas.append({"code": "MISSING_LMAXMIX_FOR_LDAU_SOC", "detail": f"+U/SOC 计算 LMAXMIX={lm_val}<4（d/f 电子体系建议设 4 或 6 以改善收敛）"})

    # 4. VASP 6.4+ EFERMI=MIDGAP unused on semiconductor/defect static/relax
    ismear = tags.get("ISMEAR", "1").split()[0] if tags.get("ISMEAR", "").split() else "1"
    if ismear in ("0", "-5") and "EFERMI" not in tags:
        deltas.append({"code": "UNUSED_VASP64_EFERMI_MIDGAP", "detail": "半导体/缺陷体系未使用 VASP 6.4+ 的 EFERMI=MIDGAP（带隙内费米能级可能漂移）"})

    # 5. LREAL=Auto on small cell (<20 atoms)
    if n_atoms < 20 and tags.get("LREAL", "").strip().lower() in ("auto", "a", ".true.", "t", "true"):
        deltas.append({"code": "LREAL_AUTO_SMALL_CELL", "detail": f"小晶胞（{n_atoms} 原子）开启 LREAL={tags.get('LREAL')} 引入投影误差"})

    # 6. Silent VASP drift caught by --dry-run vasprun.xml diff
    vo = probe_res.get("verify_outcar") or {}
    vd = vo.get("vasprun_diff") or {}
    for dr in vd.get("drifted_tags") or []:
        deltas.append({"code": "SILENT_VASP_DRIFT", "detail": f"VASP 6.6.1 静默改写 {dr['tag']}: {dr['incar_value']} -> {dr['effective_value']}"})

    # 7. VASP 6.6.1 vtutor ALERT / ERROR emitted in dry-run stdout
    stdout_tail = (probe_res.get("probe") or {}).get("stdout_tail") or ""
    if "VERY BAD NEWS" in stdout_tail or "ERROR:" in stdout_tail or "EEEEEEE  RRRRRR" in stdout_tail:
        deltas.append({"code": "VTUTOR_ERROR", "detail": "VASP 6.6.1 --dry-run 触发原生 vtutor ERROR"})
    if "WWWWWWW" in stdout_tail or "WARNING:" in stdout_tail or "ALERT" in stdout_tail:
        deltas.append({"code": "VTUTOR_ALERT_WARNING", "detail": "VASP 6.6.1 --dry-run 触发原生 vtutor ALERT/WARNING"})

    return deltas


def main() -> int:
    valid_tags = load_valid_incar_tags()

    corpus = select_stratified_corpus(max_per_combo=1, max_total=12)
    print(f"Selected {len(corpus)} stratified real VASP directories from /mnt/shared/home:")

    rows: list[dict[str, Any]] = []
    delta_counts: Counter[str] = Counter()
    oracle_pass = 0
    preflight_pass = 0

    from concurrent.futures import ThreadPoolExecutor

    def eval_one(item: dict[str, Any]) -> dict[str, Any]:
        d = Path(item["dir"])
        tags = item["tags"]
        is_ncl = parse_fortran_bool(tags.get("LSORBIT")) is True or parse_fortran_bool(tags.get("LNONCOLLINEAR")) is True
        binary = "vasp_ncl" if is_ncl else "vasp_std"
        pf = run_preflight(d, binary=binary)
        t0 = time.monotonic()
        pr = run_local_probe(d, binary=binary, mode="dry-run", timeout=20, skip_preflight=True)
        dt = round(time.monotonic() - t0, 2)
        deltas = audit_veteran_deltas(tags, item["n_atoms"], valid_tags, pr)
        vo = pr.get("verify_outcar") or {}
        vd = vo.get("vasprun_diff") or {}
        return {
            "dir": item["dir"],
            "combo": item["combo"],
            "n_atoms": item["n_atoms"],
            "binary": binary,
            "preflight_ok": pf["ok"],
            "preflight_errors": [e["code"] for e in pf["errors"]],
            "oracle_dry_run_ok": pr["ok"],
            "dry_run_sec": dt,
            "dry_run_rc": (pr.get("probe") or {}).get("returncode"),
            "xml_checked_tags": vd.get("checked_tag_count", 0),
            "xml_ignored_tags": [x["tag"] for x in vd.get("ignored_tags", [])],
            "xml_drifted_tags": [f"{x['tag']}({x['incar_value']}->{x['effective_value']})" for x in vd.get("drifted_tags", [])],
            "verify_errors": [e["code"] for e in vo.get("errors", [])],
            "veteran_deltas": deltas,
        }

    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(eval_one, corpus))

    for idx, row in enumerate(rows, start=1):
        if row["preflight_ok"]:
            preflight_pass += 1
        if row["oracle_dry_run_ok"]:
            oracle_pass += 1
        for dl in row["veteran_deltas"]:
            delta_counts[dl["code"]] += 1
        print(
            f"  [{idx:2d}/{len(rows)}] {row['n_atoms']:3d}at {row['binary']:8s} | {row['combo'][:32]:32s} | "
            f"PF={'OK' if row['preflight_ok'] else 'BLK':3s} | Oracle={'PASS' if row['oracle_dry_run_ok'] else 'FAIL':4s} ({row['dry_run_sec']:4.1f}s) | "
            f"ignored={row['xml_ignored_tags']} drift={row['xml_drifted_tags']}"
        )

    summary = {
        "corpus_size": len(rows),
        "metric1_oracle_zero_drift_pass": oracle_pass,
        "metric1_oracle_zero_drift_rate": round(oracle_pass / max(1, len(rows)), 4),
        "preflight_pass": preflight_pass,
        "metric3_veteran_delta_counts": dict(delta_counts.most_common()),
        "rows": rows,
    }
    REPORT_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== HARNESS PHASE 1 BASELINE SUMMARY ===")
    print(f"Metric 1 (Oracle Zero-Drift Pass Rate): {oracle_pass}/{len(rows)} ({summary['metric1_oracle_zero_drift_rate']*100:.1f}%)")
    print(f"Preflight Pass Rate:                    {preflight_pass}/{len(rows)}")
    print("Metric 3 (Veteran Delta Discovery Counts):")
    for k, v in delta_counts.most_common():
        print(f"  {v:3d}/{len(rows)}  {k}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
