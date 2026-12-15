#!/usr/bin/env python3
"""Step 4: Real VASP 6.6.1 SCF + Ionic Relaxation Convergence & Multi-Step Workflow + crisp preflight E2E."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from vasp_guard.compiler import compile_spec
from vasp_guard.verify import resolve_sif_path, verify_outcar

OUT_PATH = Path(__file__).resolve().parent / "data/step4_real_calc_report.json"

# Slightly perturbed 2-atom diamond Si primitive cell so ionic relaxation does real work
PERTURBED_SI_POSCAR = """Si diamond perturbed
1.0
0.0 2.734 2.734
2.734 0.0 2.734
2.734 2.734 0.0
Si
2
Direct
0.00 0.00 0.00
0.26 0.26 0.26
"""


def run_real_vasp(calc_dir: Path, binary: str, timeout: int = 90) -> tuple[int, float]:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    cmd = ["singularity", "exec", str(resolve_sif_path()), binary]
    t0 = time.monotonic()
    proc = subprocess.run(cmd, cwd=str(calc_dir), capture_output=True, text=True, timeout=timeout, env=env)
    return proc.returncode, round(time.monotonic() - t0, 2)


def main() -> int:
    work = Path(tempfile.mkdtemp(prefix="vg_step4_real_"))
    try:
        # Step 4A: POSCAR-only -> 4-file compile -> REAL VASP ionic relaxation
        d_relax = work / "01_relax"
        d_relax.mkdir()
        (d_relax / "POSCAR").write_text(PERTURBED_SI_POSCAR, encoding="utf-8")

        c1 = compile_spec(d_relax, {"task": "relax_ions", "xc": "pbe", "accuracy": "standard"})
        rc1, dt1 = run_real_vasp(d_relax, c1["recommended_binary"])
        vo1 = verify_outcar(d_relax)
        out1 = vo1["outcar"]

        # Step 4B: Multi-step workflow inheritance (01_relax -> 02_static) -> REAL VASP static SCF
        d_static = work / "02_static"
        c2 = compile_spec(
            d_static,
            {
                "task": "static",
                "xc": "pbe",
                "accuracy": "standard",
                "workflow": {
                    "from_dir": str(d_relax),
                    "inherit_structure": True,
                    "inherit_potcar": True,
                },
            },
        )
        rc2, dt2 = run_real_vasp(d_static, c2["recommended_binary"])
        vo2 = verify_outcar(d_static)
        out2 = vo2["outcar"]

        # Step 4C: Zero-side-effect crisp preflight gate verification
        crisp_bin = str(Path.home() / ".local/bin/crisp")
        cp = subprocess.run(
            [crisp_bin, "preflight", "--dirs", str(d_relax), str(d_static)],
            capture_output=True,
            text=True,
            timeout=20,
        )
        try:
            crisp_json = json.loads(cp.stdout)
        except Exception:
            crisp_json = {"raw_stdout": cp.stdout[:300], "raw_stderr": cp.stderr[:300]}

        relax_ok = (
            rc1 == 0
            and vo1["ok"]
            and out1["completed_cleanly"]
            and out1["reached_ionic_accuracy"]
            and out1["toten_per_atom"] is not None
            and -6.5 < out1["toten_per_atom"] < -4.5
        )
        static_ok = (
            rc2 == 0
            and vo2["ok"]
            and out2["completed_cleanly"]
            and out2["toten_per_atom"] is not None
            and -6.5 < out2["toten_per_atom"] < -4.5
        )
        crisp_ok = cp.returncode == 0 and crisp_json.get("status") == "ok"

        report = {
            "step4a_real_relax": {
                "ok": relax_ok,
                "rc": rc1,
                "elapsed_sec": dt1,
                "binary": c1["recommended_binary"],
                "potcar": c1["potcar_build"]["selected_symbols"],
                "kpoints_mesh": c1["kpoints_build"]["mesh"],
                "ionic_steps": out1["ionic_steps"],
                "reached_ionic_accuracy": out1["reached_ionic_accuracy"],
                "completed_cleanly": out1["completed_cleanly"],
                "toten_per_atom_eV": out1["toten_per_atom"],
                "verify_errors": [e["code"] for e in vo1["errors"]],
            },
            "step4b_multistep_static": {
                "ok": static_ok,
                "rc": rc2,
                "elapsed_sec": dt2,
                "binary": c2["recommended_binary"],
                "inherited_from": c2["workflow"].get("structure_source"),
                "completed_cleanly": out2["completed_cleanly"],
                "toten_per_atom_eV": out2["toten_per_atom"],
                "verify_errors": [e["code"] for e in vo2["errors"]],
            },
            "step4c_crisp_preflight": {
                "ok": crisp_ok,
                "rc": cp.returncode,
                "status": crisp_json.get("status"),
                "message": crisp_json.get("message"),
                "plan_id": (crisp_json.get("artifacts") or {}).get("plan_id"),
                "contract_hash": (crisp_json.get("artifacts") or {}).get("contract_hash"),
            },
        }
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if (relax_ok and static_ok and crisp_ok) else 1
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
