"""Tests for vasp_guard v2: 4-file compilation, vacuum KPOINTS, workflow inheritance, parallel guards & veteran audit."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest

from vasp_guard.compiler import compile_spec
from vasp_guard.parsers import parse_kpoints, parse_poscar, parse_potcar
from vasp_guard.preflight import run_preflight
from vasp_guard.veteran_audit import audit_veteran_deltas

pytestmark = pytest.mark.requires_potcar

SI_VASP5_POSCAR = """Si diamond primitive
1.0
0.0 2.734 2.734
2.734 0.0 2.734
2.734 2.734 0.0
Si
2
Direct
0.00 0.00 0.00
0.25 0.25 0.25
"""

H2O_VACUUM_POSCAR = """H2O in 15A cubic box
1.0
15.0 0.0 0.0
0.0 15.0 0.0
0.0 0.0 15.0
H O
2 1
Cartesian
7.50 8.26 8.09
7.50 6.74 8.09
7.50 7.50 7.50
"""


def test_four_file_compile_from_poscar_only(tmp_path: Path) -> None:
    (tmp_path / "POSCAR").write_text(SI_VASP5_POSCAR, encoding="utf-8")
    res = compile_spec(tmp_path, {"task": "static", "xc": "pbe"})
    assert (tmp_path / "POTCAR").is_file()
    assert (tmp_path / "KPOINTS").is_file()
    assert (tmp_path / "INCAR").is_file()
    assert res["potcar_build"]["generated"] is True
    assert res["potcar_build"]["selected_symbols"] == ["Si"]
    assert res["kpoints_build"]["generated_file"] is True
    assert res["recommended_binary"] == "vasp_std"
    assert res["preflight"]["ok"] is True
    assert len(res["tags"]["SYSTEM"]) <= 40


def test_vacuum_auto_forces_gamma_and_vasp_gam(tmp_path: Path) -> None:
    (tmp_path / "POSCAR").write_text(H2O_VACUUM_POSCAR, encoding="utf-8")
    pos = parse_poscar(tmp_path / "POSCAR")
    assert all(g >= 10.0 for g in pos["vacuum_gaps"])
    res = compile_spec(tmp_path, {"task": "freq", "xc": "pbe", "vdw": "d3bj"})
    kp = parse_kpoints(tmp_path / "KPOINTS")
    assert kp["mesh"] == [1, 1, 1]
    assert kp["is_gamma_only"] is True
    assert res["recommended_binary"] == "vasp_gam"
    assert "NSW" not in res["tags"]
    assert res["preflight"]["ok"] is True


def test_native_kspacing_mode_without_kpoints_file(tmp_path: Path) -> None:
    (tmp_path / "POSCAR").write_text(SI_VASP5_POSCAR, encoding="utf-8")
    res = compile_spec(
        tmp_path,
        {"task": "relax_cell", "xc": "r2scan", "kpoints": {"mode": "kspacing", "kspacing": 0.22}},
    )
    assert not (tmp_path / "KPOINTS").exists()
    assert res["tags"]["KSPACING"] == "0.220"
    assert res["tags"]["KGAMMA"] == ".TRUE."
    assert res["tags"]["METAGGA"] == "R2SCAN"
    assert res["tags"]["ALGO"] == "All"
    assert res["tags"]["LASPH"] == ".TRUE."
    assert res["preflight"]["ok"] is True


def test_multistep_workflow_inheritance(tmp_path: Path) -> None:
    step1 = tmp_path / "01_relax"
    step1.mkdir()
    (step1 / "POSCAR").write_text(SI_VASP5_POSCAR, encoding="utf-8")
    compile_spec(step1, {"task": "relax_ions", "xc": "pbe"})
    # Simulate finished relax producing CONTCAR & CHGCAR & WAVECAR
    shutil.copy2(step1 / "POSCAR", step1 / "CONTCAR")
    (step1 / "CHGCAR").write_text("dummy chgcar content\n", encoding="utf-8")
    (step1 / "WAVECAR").write_bytes(b"dummy wavecar")

    step2 = tmp_path / "02_band"
    res2 = compile_spec(
        step2,
        {
            "task": "band",
            "xc": "pbe",
            "workflow": {
                "from_dir": str(step1),
                "inherit_structure": True,
                "inherit_potcar": True,
                "inherit_chgcar": True,
                "inherit_wavecar": True,
            },
        },
    )
    assert (step2 / "POSCAR").is_file()
    assert (step2 / "POTCAR").is_file()
    assert res2["tags"]["ICHARG"] == "11"
    assert res2["tags"]["ISTART"] == "1"
    assert res2["workflow"]["chgcar_inherited"] is True
    assert res2["workflow"]["wavecar_inherited"] is True


def test_parallel_runtime_guards_and_veteran_audit(tmp_path: Path) -> None:
    (tmp_path / "POSCAR").write_text(SI_VASP5_POSCAR, encoding="utf-8")
    with pytest.raises(ValueError, match="互斥"):
        compile_spec(tmp_path, {"task": "static", "xc": "pbe", "runtime": {"ncore": 4, "npar": 2}})

    # Write a legacy INCAR with classic veteran blindspots
    compile_spec(tmp_path, {"task": "static", "xc": "pbe"})
    (tmp_path / "INCAR").write_text(
        "ENCUT = 520\nLDAU = .TRUE.\nLDAUL = 2\nLDAUU = 4.0\nLDAUJ = 0.0\nICHARGE = 2\nLELF = .TRUE.\nNCORE = 4\n",
        encoding="utf-8",
    )
    pf = run_preflight(tmp_path)
    assert not pf["ok"]
    assert any(e["code"] == "LELF_REQUIRES_NCORE_1" for e in pf["errors"])

    va = audit_veteran_deltas(tmp_path)
    codes = {d["code"] for d in va["deltas"]}
    assert "MISSING_EFERMI_MIDGAP" in codes
    assert "MISSING_LASPH" in codes
    assert "MISSING_LMAXMIX" in codes
    assert "UNKNOWN_OR_TYPO_TAGS" in codes


def test_r2scan_d3bj_explicit_kpoints_dipole_and_dfpt(tmp_path: Path) -> None:
    # 1. r2SCAN + D3(BJ) auto-injects Ehlert 2021 damping params (prevents VASP 6.6 crash)
    d1 = tmp_path / "r2scan_d3bj"
    d1.mkdir()
    (d1 / "POSCAR").write_text(SI_VASP5_POSCAR, encoding="utf-8")
    r1 = compile_spec(d1, {"task": "static", "xc": "r2scan", "vdw": "d3bj"})
    assert r1["tags"]["IVDW"] == "12"
    assert r1["tags"]["VDW_S6"] == "1.0"
    assert r1["tags"]["VDW_A1"] == "0.51559235"
    assert r1["preflight"]["ok"] is True

    # Preflight catches raw r2SCAN + IVDW=12 without VDW_A1/A2/S8
    (d1 / "INCAR").write_text("ENCUT = 520\nMETAGGA = R2SCAN\nIVDW = 12\n", encoding="utf-8")
    pf_bad = run_preflight(d1)
    assert any(e["code"] == "R2SCAN_D3BJ_MISSING_PARAMS" for e in pf_bad["errors"])

    # 2. Explicit KPOINTS never gets ISMEAR=-5 (prevents VASP KPOINTS tetrahedron crash)
    d2 = tmp_path / "explicit_kp"
    d2.mkdir()
    (d2 / "POSCAR").write_text(SI_VASP5_POSCAR, encoding="utf-8")
    (d2 / "KPOINTS").write_text(
        "Explicit k-list\n4\nReciprocal\n0 0 0 1\n0.5 0 0 1\n0 0.5 0 1\n0 0 0.5 1\n",
        encoding="utf-8",
    )
    r2 = compile_spec(d2, {"task": "static", "xc": "pbe"})
    assert r2["tags"]["ISMEAR"] == "0"

    # 3. Dielectric DFPT & Optics tasks + Slab dipole_axis='auto'
    d3 = tmp_path / "slab"
    d3.mkdir()
    (d3 / "POSCAR").write_text(
        "Si slab\n1.0\n3.86 0 0\n0 3.86 0\n0 0 18.0\nSi\n2\nCartesian\n0 0 1\n1.9 1.9 3\n",
        encoding="utf-8",
    )
    r3 = compile_spec(d3, {"task": "dielectric", "xc": "pbe", "tuning": {"dipole_axis": "auto"}})
    assert r3["tags"]["IBRION"] == "8"
    assert r3["tags"]["LEPSILON"] == ".TRUE."
    assert "NSW" not in r3["tags"]
    assert r3["tags"]["IDIPOL"] == "3"
    assert r3["tags"]["LDIPOL"] == ".TRUE."
