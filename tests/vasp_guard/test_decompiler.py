"""Unit tests for deterministic bidirectional VASP decompiler & round-trip consistency."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from vasp_guard.compiler import compile_spec
from vasp_guard.decompiler import decompile_dir

pytestmark = pytest.mark.requires_potcar


SI_POSCAR = """Si diamond
1.0
  0.000000  2.715000  2.715000
  2.715000  0.000000  2.715000
  2.715000  2.715000  0.000000
Si
2
Direct
  0.000000  0.000000  0.000000
  0.250000  0.250000  0.250000
"""

BATIO3_POSCAR = """BaTiO3 cubic
1.0
  4.000000  0.000000  0.000000
  0.000000  4.000000  0.000000
  0.000000  0.000000  4.000000
Ba Ti O
1 1 3
Direct
  0.0 0.0 0.0
  0.5 0.5 0.5
  0.5 0.5 0.0
  0.5 0.0 0.5
  0.0 0.5 0.5
"""

CLI = [sys.executable, "-m", "vasp_guard.cli"]


def _write_poscar(d: Path, text: str = SI_POSCAR) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / "POSCAR").write_text(text, encoding="utf-8")


@pytest.mark.parametrize(
    "case_name,poscar_text,spec",
    [
        ("static_pbe", SI_POSCAR, {"task": "static", "xc": "pbe", "vdw": "none", "spin": {"mode": "nonmagnetic"}}),
        ("relax_ions_r2scan_d3bj", SI_POSCAR, {"task": "relax_ions", "xc": "r2scan", "vdw": "d3bj", "spin": {"mode": "nonmagnetic"}}),
        ("relax_cell_pbesol", SI_POSCAR, {"task": "relax_cell", "xc": "pbesol", "vdw": "d3", "spin": {"mode": "nonmagnetic"}}),
        ("freq_pbe", SI_POSCAR, {"task": "freq", "xc": "pbe", "vdw": "none", "spin": {"mode": "nonmagnetic"}}),
        ("zfs_collinear", SI_POSCAR, {"task": "zfs", "xc": "pbe", "vdw": "none", "spin": {"mode": "collinear", "nupdown": 2}}),
        ("hyperfine_charged", SI_POSCAR, {"task": "hyperfine", "xc": "pbe", "vdw": "none", "charge": 1, "spin": {"mode": "collinear", "nupdown": 1}}),
        ("dielectric_pbe", SI_POSCAR, {"task": "dielectric", "xc": "pbe", "vdw": "none", "spin": {"mode": "nonmagnetic"}}),
        ("optics_pbe", SI_POSCAR, {"task": "optics", "xc": "pbe", "vdw": "none", "spin": {"mode": "nonmagnetic"}}),
        ("hse06_soc_aexx", SI_POSCAR, {"task": "static", "xc": "hse06", "vdw": "none", "spin": {"mode": "soc", "saxis": [0.0, 0.0, 1.0]}, "overrides": {"AEXX": 0.30}}),
        ("dft_u_batio3", BATIO3_POSCAR, {"task": "static", "xc": "pbe", "vdw": "none", "spin": {"mode": "collinear"}, "dft_u": {"ldautype": 2, "u_values": {"Ti": 4.0}, "l_values": {"Ti": 2}}}),
        ("kspacing_mode", SI_POSCAR, {"task": "static", "xc": "pbe", "vdw": "none", "spin": {"mode": "nonmagnetic"}, "kpoints": {"mode": "kspacing", "kspacing": 0.25}}),
        ("slab_dipole", SI_POSCAR, {"task": "static", "xc": "pbe", "vdw": "d3bj", "spin": {"mode": "nonmagnetic"}, "tuning": {"dipole_axis": 3}}),
    ],
)
def test_compile_decompile_roundtrip_idempotence(tmp_path: Path, case_name: str, poscar_text: str, spec: dict) -> None:
    d = tmp_path / case_name
    _write_poscar(d, poscar_text)
    comp = compile_spec(d, spec)
    assert comp["preflight"]["ok"], f"{case_name} preflight failed: {comp['preflight']['errors']}"

    dec = decompile_dir(d, roundtrip_check=True)
    assert dec["roundtrip"]["ok"], f"{case_name} roundtrip failed: {dec['roundtrip']}"
    assert dec["roundtrip"]["semantic_mismatches"] == []
    assert dec["spec"]["task"] == spec["task"]
    assert dec["spec"]["xc"] == spec["xc"]
    assert dec["spec"]["vdw"] == spec["vdw"]
    assert dec["spec"]["spin"]["mode"] == spec["spin"]["mode"]
    if "charge" in spec:
        assert dec["spec"]["charge"] == spec["charge"]
    if "dft_u" in spec:
        assert dec["spec"]["dft_u"] is not None
        assert dec["spec"]["dft_u"]["u_values"] == spec["dft_u"]["u_values"]
    if "overrides" in spec and "AEXX" in spec["overrides"]:
        assert dec["spec"]["overrides"]["AEXX"] == pytest.approx(spec["overrides"]["AEXX"])
    if "kpoints" in spec and spec["kpoints"].get("mode") == "kspacing":
        assert dec["spec"]["kpoints"]["mode"] == "kspacing"
        assert dec["spec"]["kpoints"]["kspacing"] == pytest.approx(0.25)
    if (spec.get("tuning") or {}).get("dipole_axis"):
        assert dec["spec"]["tuning"]["dipole_axis"] == 3


def test_decompiler_detects_typos_and_runtime_conflicts(tmp_path: Path) -> None:
    d = tmp_path / "noisy"
    _write_poscar(d, SI_POSCAR)
    compile_spec(d, {"task": "static", "xc": "pbe", "vdw": "none", "spin": {"mode": "nonmagnetic"}})
    incar = (d / "INCAR").read_text(encoding="utf-8")
    incar += "\nICHARGE = 2\nNCORE = 4\nNPAR = 2\n"
    (d / "INCAR").write_text(incar, encoding="utf-8")

    dec = decompile_dir(d, roundtrip_check=True)
    assert "ICHARGE" in dec["unknown_or_typo_tags"]
    assert any("NPAR=2" in msg for msg in dec["dropped_conflicts"])
    assert dec["spec"]["runtime"]["ncore"] == 4
    assert "npar" not in dec["spec"]["runtime"]
    assert dec["roundtrip"]["ok"]


def test_cli_decompile_envelope_and_out_spec(tmp_path: Path) -> None:
    d = tmp_path / "cli_case"
    _write_poscar(d, SI_POSCAR)
    compile_spec(d, {"task": "relax_ions", "xc": "r2scan", "vdw": "d3bj", "spin": {"mode": "nonmagnetic"}})

    out_spec = tmp_path / "extracted_spec.json"
    proc = subprocess.run(
        [
            *CLI,
            "decompile",
            "--dir",
            str(d),
            "--roundtrip-check",
            "--out-spec",
            str(out_spec),
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=str(_REPO_ROOT),
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    env = json.loads(proc.stdout)
    assert env["schema"] == "agent_tools.envelope/v2"
    assert env["status"] == "ok"
    assert env["artifacts"]["roundtrip"]["ok"] is True
    assert out_spec.is_file()
    saved_spec = json.loads(out_spec.read_text(encoding="utf-8"))
    assert saved_spec["task"] == "relax_ions"
    assert saved_spec["xc"] == "r2scan"
    assert saved_spec["vdw"] == "d3bj"
