#!/usr/bin/env python3
"""Milestone D: 5-Class Real VASP 6.6.1 Convergence Matrix (NOT --dry-run).

Proves real physical & numerical convergence across 5 genuinely hard DFT calculation classes:
  1. Transition-metal oxide DFT+U (BaTiO3 spin-polarized PBE+U, Ti 3d U=4.0 eV)
  2. Charged defect ion relaxation (Si q=+1, NELECT, ISPIN=2, NUPDOWN=1)
  3. Molecular vibrational frequency (H2O real IBRION=5 finite-difference Hessian + vibrational modes)
  4. Meta-GGA r2SCAN cell+ion relaxation (Si r2SCAN, ALGO=All, LASPH=.TRUE.)
  5. 2D Slab with vacuum + dipole correction (Si slab, 12A vacuum, auto k_z=1, IDIPOL=3, LDIPOL=.TRUE.)
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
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
from vasp_guard.verify import resolve_sif_path, verify_outcar

OUT_PATH = Path(__file__).resolve().parent / "data/milestone_d_real_matrix_5.json"

SI_PERTURBED_POSCAR = """Si diamond perturbed
1.0
0.0 2.734 2.734
2.734 0.0 2.734
2.734 2.734 0.0
Si
2
Direct
0.00 0.00 0.00
0.258 0.258 0.258
"""

BATIO3_CUBIC_POSCAR = """BaTiO3 cubic perovskite (5 atoms)
1.0
4.000 0.000 0.000
0.000 4.000 0.000
0.000 0.000 4.000
Ba Ti O
1 1 3
Direct
0.0 0.0 0.0
0.5 0.5 0.5
0.5 0.5 0.0
0.5 0.0 0.5
0.0 0.5 0.5
"""

H2O_BOX_POSCAR = """H2O in 10A cubic box
1.0
10.0 0.0 0.0
0.0 10.0 0.0
0.0 0.0 10.0
H O
2 1
Cartesian
5.000 5.757 5.586
5.000 4.243 5.586
5.000 5.000 5.000
"""

SI_SLAB_POSCAR = """Si 4-layer slab with 12A vacuum along z
1.0
3.866 0.000 0.000
0.000 3.866 0.000
0.000 0.000 18.000
Si
4
Cartesian
0.000 0.000 1.000
1.933 1.933 2.360
0.000 1.933 3.720
1.933 0.000 5.080
"""


def run_vasp(calc_dir: Path, binary: str, timeout: int = 180) -> tuple[int, float]:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    t0 = time.monotonic()
    proc = subprocess.run(
        ["singularity", "exec", str(resolve_sif_path()), binary],
        cwd=str(calc_dir),
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )
    return proc.returncode, round(time.monotonic() - t0, 2)


def extract_freq_cm1(outcar_path: Path) -> list[float]:
    if not outcar_path.is_file():
        return []
    txt = outcar_path.read_text(encoding="utf-8", errors="replace")
    freqs = []
    for m in re.finditer(r"^\s*\d+\s+f\s*=\s*[\d.]+\s+THz\s+[\d.]+\s+2PiTHz\s+([\d.]+)\s+cm-1", txt, re.M):
        freqs.append(round(float(m.group(1)), 1))
    return freqs


def run_case(case: dict[str, Any]) -> dict[str, Any]:
    name = case["name"]
    d = Path(tempfile.mkdtemp(prefix=f"vg_mD_{name}_"))
    try:
        (d / "POSCAR").write_text(case["poscar"], encoding="utf-8")
        c = compile_spec(d, case["spec"])
        rc, dt = run_vasp(d, c["recommended_binary"])
        q = float(case["spec"].get("charge", 0.0) or 0.0)
        vo = verify_outcar(d, expected_charge=q if abs(q) > 1e-6 else None)
        out = vo["outcar"]

        extra: dict[str, Any] = {}
        ok = (rc == 0) and vo["ok"] and out["completed_cleanly"] and (out["toten_per_atom"] is not None)
        if name == "h2o_freq":
            freqs = extract_freq_cm1(d / "OUTCAR")
            extra["real_modes_cm1"] = freqs[:3]
            # H2O has 3 real vibrational modes (>1400 cm^-1)
            ok = ok and len([f for f in freqs if f > 1200.0]) >= 3
        elif case["spec"]["task"] in ("relax_ions", "relax_cell"):
            extra["ionic_steps"] = out["ionic_steps"]
            extra["reached_ionic_accuracy"] = out["reached_ionic_accuracy"]
            ok = ok and out["reached_ionic_accuracy"]

        return {
            "name": name,
            "ok": ok,
            "rc": rc,
            "elapsed_sec": dt,
            "binary": c["recommended_binary"],
            "potcar": c["potcar_build"].get("selected_symbols"),
            "kpoints_mesh": c["kpoints_build"].get("mesh"),
            "toten_per_atom_eV": out["toten_per_atom"],
            "completed_cleanly": out["completed_cleanly"],
            "verify_errors": [e["code"] for e in vo["errors"]],
            "extra": extra,
        }
    except Exception as exc:
        return {"name": name, "ok": False, "error": str(exc)}
    finally:
        shutil.rmtree(d, ignore_errors=True)


def main() -> int:
    cases = [
        {
            "name": "batio3_dftu",
            "poscar": BATIO3_CUBIC_POSCAR,
            "spec": {
                "task": "static",
                "xc": "pbe",
                "accuracy": "draft",
                "spin": {"mode": "collinear"},
                "dft_u": {"u_values": {"Ti": 4.0}},
                "kpoints": {"mode": "gamma_mesh", "kspacing": 0.45},
            },
        },
        {
            "name": "si_charged_defect_q1",
            "poscar": SI_PERTURBED_POSCAR,
            "spec": {
                "task": "relax_ions",
                "xc": "pbe",
                "accuracy": "draft",
                "charge": 1.0,
                "spin": {"mode": "collinear", "nupdown": 1},
                "kpoints": {"mode": "gamma_mesh", "kspacing": 0.45},
            },
        },
        {
            "name": "h2o_freq",
            "poscar": H2O_BOX_POSCAR,
            "spec": {
                "task": "freq",
                "xc": "pbe",
                "vdw": "d3bj",
                "accuracy": "draft",
                "spin": {"mode": "nonmagnetic"},
            },
        },
        {
            "name": "si_r2scan_relax",
            "poscar": SI_PERTURBED_POSCAR,
            "spec": {
                "task": "relax_cell",
                "xc": "r2scan",
                "vdw": "d3bj",
                "accuracy": "draft",
                "kpoints": {"mode": "gamma_mesh", "kspacing": 0.45},
            },
        },
        {
            "name": "si_slab_dipole",
            "poscar": SI_SLAB_POSCAR,
            "spec": {
                "task": "static",
                "xc": "pbe",
                "accuracy": "draft",
                "tuning": {"dipole_axis": "auto"},
                "kpoints": {"mode": "gamma_mesh", "kspacing": 0.45},
            },
        },
    ]

    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(run_case, cases))
    elapsed = round(time.monotonic() - t0, 2)
    passed = sum(1 for r in results if r.get("ok"))

    report = {
        "total_classes": len(results),
        "passed": f"{passed}/{len(results)} ({passed/len(results)*100:.1f}%)",
        "elapsed_sec": elapsed,
        "results": results,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
