"""Unit tests for vasp_guard Layers 1, 2, and 3."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from vasp_guard.preflight import run_preflight
from vasp_guard.presets import build_incar_from_preset
from vasp_guard.verify import verify_outcar


MINIMAL_POSCAR_SI = """Si2
5.43
0.5 0.5 0.0
0.0 0.5 0.5
0.5 0.0 0.5
Si
2
Direct
0.0 0.0 0.0
0.25 0.25 0.25
"""

MINIMAL_POSCAR_SPLIT = """LiZnGeO
10.0
1.0 0.0 0.0
0.0 1.0 0.0
0.0 0.0 1.0
Li Zn Li O
1 1 1 1
Direct
0.0 0.0 0.0
0.5 0.0 0.0
0.0 0.5 0.0
0.0 0.0 0.5
"""

def _fake_potcar(symbols: list[tuple[str, float, float]]) -> str:
    blocks = []
    for sym, zval, enmax in symbols:
        blocks.append(
            f" PAW_PBE {sym} 05Jan2001\n"
            f"   {zval:.14f}\n"
            f" parameters from PSCTR are:\n"
            f"   TITEL  = PAW_PBE {sym} 05Jan2001\n"
            f"   ENMAX  = {enmax:.3f}; ENMIN  = {enmax*0.75:.3f} eV\n"
            f"   POMASS = 28.085; ZVAL   = {zval:.3f}\n"
            f" End of Dataset\n"
        )
    return "".join(blocks)


def _setup_dir(tmp_path: Path, incar: str, poscar: str = MINIMAL_POSCAR_SI, kmesh: str = "4 4 4", pot_specs=None) -> Path:
    d = tmp_path / "calc"
    d.mkdir(parents=True, exist_ok=True)
    (d / "INCAR").write_text(incar, encoding="utf-8")
    (d / "POSCAR").write_text(poscar, encoding="utf-8")
    (d / "KPOINTS").write_text(f"Auto\n0\nGamma\n{kmesh}\n0 0 0\n", encoding="utf-8")
    (d / "POTCAR").write_text(_fake_potcar(pot_specs or [("Si", 4.0, 245.345)]), encoding="utf-8")
    return d


def test_clean_preflight_passes(tmp_path: Path) -> None:
    d = _setup_dir(tmp_path, "ENCUT = 400\nISMEAR = -5\nSIGMA = 0.05\nIBRION = -1\nNSW = 0\n")
    res = run_preflight(d, binary="vasp_std")
    assert res["ok"] is True
    assert res["errors"] == []


def test_blocks_potcar_titel_corruption(tmp_path: Path) -> None:
    d = _setup_dir(tmp_path, "ENCUT = 400\nISMEAR = 0\n")
    (d / "POTCAR").write_text(
        "   TITEL  = PAW_PBE Si 05Jan2001\n   ENMAX = 245.345\n   ZVAL = 4.0\n End of Dataset\n",
        encoding="utf-8",
    )
    res = run_preflight(d)
    assert res["ok"] is False
    assert any(e["code"] == "POTCAR_HEADER_CORRUPTED" for e in res["errors"])


def test_blocks_split_site_ldau_mismatch(tmp_path: Path) -> None:
    # Split-site POSCAR has 4 species (Li Zn Li O), deduplicated is 3 -> LDAUL of length 3 must be blocked!
    d = _setup_dir(
        tmp_path,
        "ENCUT = 520\nISMEAR = 0\nLDAU = .TRUE.\nLDAUL = -1 2 -1\nLDAUU = 0 4 0\nLDAUJ = 0 0 0\n",
        poscar=MINIMAL_POSCAR_SPLIT,
        pot_specs=[("Li_sv", 3.0, 499.0), ("Zn", 12.0, 276.7), ("Li_sv", 3.0, 499.0), ("O", 6.0, 400.0)],
    )
    res = run_preflight(d)
    assert res["ok"] is False
    assert any(e["code"] == "LDAU_SPECIES_COUNT_MISMATCH" for e in res["errors"])


def test_blocks_gamma_ismear_minus5(tmp_path: Path) -> None:
    d = _setup_dir(tmp_path, "ENCUT = 400\nISMEAR = -5\n", kmesh="1 1 1")
    res = run_preflight(d, binary="vasp_std")
    assert res["ok"] is False
    assert any(e["code"] == "GAMMA_ISMEAR_TETRAHEDRON" for e in res["errors"])


def test_blocks_lsorbit_ispin2_and_wrong_binary(tmp_path: Path) -> None:
    d = _setup_dir(tmp_path, "ENCUT = 400\nISPIN = 2\nLSORBIT = .TRUE.\nISMEAR = 0\n")
    res = run_preflight(d, binary="vasp_std")
    codes = {e["code"] for e in res["errors"]}
    assert "LSORBIT_ISPIN2_CONFLICT" in codes
    assert "BINARY_FEATURE_MISMATCH" in codes


def test_blocks_nelect_charge_mismatch_and_zero(tmp_path: Path) -> None:
    d = _setup_dir(tmp_path, "ENCUT = 400\nISMEAR = 0\nNELECT = 0\n")
    res = run_preflight(d)
    assert any(e["code"] == "NELECT_NON_POSITIVE" for e in res["errors"])

    (d / "INCAR").write_text("ENCUT = 400\nISMEAR = 0\nNELECT = 8.0\n", encoding="utf-8")
    res_q = run_preflight(d, expected_charge=-1)
    assert any(e["code"] == "NELECT_CHARGE_MISMATCH" for e in res_q["errors"])


def test_blocks_overlapping_atoms(tmp_path: Path) -> None:
    bad_poscar = """Bad
5.43
1.0 0.0 0.0
0.0 1.0 0.0
0.0 0.0 1.0
Si
2
Direct
0.0 0.0 0.0
0.01 0.0 0.0
"""
    d = _setup_dir(tmp_path, "ENCUT = 400\nISMEAR = 0\n", poscar=bad_poscar)
    res = run_preflight(d)
    assert any(e["code"] == "POSCAR_OVERLAPPING_ATOMS" for e in res["errors"])


def test_preset_auto_switches_ismear_and_calculates_nelect(tmp_path: Path) -> None:
    d = _setup_dir(tmp_path, "", kmesh="1 1 1")
    (d / "INCAR").unlink()
    res = build_incar_from_preset(d, "defect_relax", charge=-1, patches=["EDIFFG=-0.01"])
    assert res["tags"]["NELECT"] == "9.00"
    assert res["tags"]["EDIFFG"] == "-0.01"
    assert res["preflight"]["ok"] is True


def test_verify_outcar_catches_absurd_energy_and_tag_drift(tmp_path: Path) -> None:
    d = _setup_dir(tmp_path, "ENCUT = 400\nISPIN = 2\nLSORBIT = .TRUE.\n")
    (d / "OUTCAR").write_text(
        " vasp.6.6.1\n"
        " POTCAR:   PAW_PBE Si 05Jan2001\n"
        " POTCAR:   PAW_PBE Si 05Jan2001\n"
        "   TITEL  = PAW_PBE Si 05Jan2001\n"
        "   NELECT = 8.0000\n"
        "   ENCUT  = 400.0 eV\n"
        "   ISPIN  = 1\n"
        "   LSORBIT = F\n"
        "   NIONS = 2\n"
        "   free  energy   TOTEN  = -8423.120000 eV\n"
        " General timing and accounting informations for this job:\n",
        encoding="utf-8",
    )
    res = verify_outcar(d)
    codes = {e["code"] for e in res["errors"]}
    assert "OUTCAR_TAG_DRIFT" in codes
    assert "OUTCAR_ENERGY_ABSURD" in codes


def test_vasprun_xml_full_diff_catches_typo_and_drift(tmp_path: Path) -> None:
    d = _setup_dir(
        tmp_path,
        "SYSTEM = Si\nENCUT = 300\nENUCT = 400\nISPIN = 2\nLSORBIT = .TRUE.\nPREC = Normal\nNCORE = 1\n",
    )
    (d / "OUTCAR").write_text(
        " vasp.6.6.1\n"
        " POTCAR:   PAW_PBE Si 05Jan2001\n"
        " POTCAR:   PAW_PBE Si 05Jan2001\n"
        "   TITEL  = PAW_PBE Si 05Jan2001\n"
        "   NELECT = 8.0000\n"
        "   ENCUT  = 300.0 eV\n"
        "   ISPIN  = 1\n"
        "   LSORBIT = T\n"
        " Dry run completed, exiting VASP\n",
        encoding="utf-8",
    )
    # Truncated vasprun.xml without </modeling> (exact format emitted by VASP --dry-run)
    (d / "vasprun.xml").write_text(
        '<?xml version="1.0" encoding="ISO-8859-1"?>\n'
        "<modeling>\n"
        " <incar>\n"
        '  <i type="string" name="SYSTEM">Si</i>\n'
        '  <i name="ENCUT">300.00000000</i>\n'
        '  <i type="int" name="ISPIN">2</i>\n'
        '  <i type="logical" name="LSORBIT">T</i>\n'
        '  <i type="string" name="PREC">Normal</i>\n'
        " </incar>\n"
        " <parameters>\n"
        '  <i type="string" name="SYSTEM">Si</i>\n'
        '  <i name="ENMAX">300.00000000</i>\n'
        '  <i type="int" name="ISPIN">1</i>\n'
        '  <i type="logical" name="LSORBIT">T</i>\n'
        '  <i type="string" name="PREC">normal</i>\n'
        " </parameters>\n",
        encoding="utf-8",
    )
    res = verify_outcar(d, dry_run_mode=True)
    codes = {e["code"] for e in res["errors"]}
    assert "VASPRUN_IGNORED_TAG" in codes
    assert "VASPRUN_PARAM_DRIFT" in codes
    # NCORE=1 must NOT be flagged as ignored; ENCUT=300->ENMAX=300 and PREC=Normal->normal must NOT drift
    ignored = {x["tag"] for x in res["vasprun_diff"]["ignored_tags"]}
    drifted = {x["tag"] for x in res["vasprun_diff"]["drifted_tags"]}
    assert ignored == {"ENUCT"}
    assert drifted == {"ISPIN"}


def test_compiler_split_site_dft_u_and_protected_override(tmp_path: Path) -> None:
    import pytest
    from vasp_guard.compiler import compile_spec

    d = _setup_dir(
        tmp_path,
        "",
        poscar=MINIMAL_POSCAR_SPLIT,
        pot_specs=[("Li_sv", 3.0, 499.0), ("Zn", 12.0, 276.7), ("Li_sv", 3.0, 499.0), ("O", 6.0, 400.0)],
    )
    (d / "INCAR").unlink()
    res = compile_spec(
        d,
        {
            "task": "relax_ions",
            "xc": "pbe",
            "vdw": "d3bj",
            "dft_u": {"u_values": {"Zn": 4.0}},
            "spin": {"mode": "collinear", "nupdown": 2},
            "charge": -1,
            "accuracy": "standard",
        },
    )
    assert res["tags"]["LDAUL"] == "-1 2 -1 -1"
    assert res["tags"]["LDAUU"] == "0.00 4.00 0.00 0.00"
    assert res["tags"]["LASPH"] == ".TRUE."
    assert res["tags"]["LMAXMIX"] == "4"
    assert res["tags"]["IVDW"] == "12"
    assert res["tags"]["NUPDOWN"] == "2"
    assert res["tags"]["EFERMI"] == "MIDGAP"
    assert res["preflight"]["ok"] is True

    # Protected tags must be rejected in overrides
    with pytest.raises(ValueError, match="受物理轴托管"):
        compile_spec(d, {"task": "static", "spin": {"mode": "soc"}, "overrides": {"ISPIN": 2}})


def test_preflight_blocks_unknown_or_misspelled_incar_tags(tmp_path: Path) -> None:
    d_bad = _setup_dir(
        tmp_path / "bad",
        "ENCUT = 520\nISPIN = 2\nNUPDOWN = 2\nIBRION = -1\nNSW = 0\nLDENSOR = .TRUE.\n",
    )
    res_bad = run_preflight(d_bad)
    assert res_bad["ok"] is False
    err = next(e for e in res_bad["errors"] if e["code"] == "UNKNOWN_INCAR_TAG")
    assert "LDENSOR" in err["message"]
    assert "LDMATRIX" in err["message"]
    assert err["evidence"]["unknown_tags"][0]["tag"] == "LDENSOR"
    assert "LDMATRIX" in err["evidence"]["unknown_tags"][0]["suggestions"]

    d_typo = _setup_dir(
        tmp_path / "typo",
        "ENCUT = 520\nISPIN = 2\nNUPDOWN = 2\nIBRION = -1\nNSW = 0\nLDMATRX = .TRUE.\n",
    )
    res_typo = run_preflight(d_typo)
    assert res_typo["ok"] is False
    err_typo = next(e for e in res_typo["errors"] if e["code"] == "UNKNOWN_INCAR_TAG")
    assert "LDMATRIX" in err_typo["evidence"]["unknown_tags"][0]["suggestions"]

    d_good = _setup_dir(
        tmp_path / "good",
        "ENCUT = 520\nISPIN = 2\nNUPDOWN = 2\nIBRION = -1\nNSW = 0\nLDMATRIX = .TRUE.\n",
    )
    res_good = run_preflight(d_good)
    assert all(e["code"] != "UNKNOWN_INCAR_TAG" for e in res_good["errors"])
    assert res_good["ok"] is True


def test_parse_incar_supports_bare_and_semicolon_forms(tmp_path: Path) -> None:
    from vasp_guard.parsers import parse_incar

    incar = tmp_path / "INCAR"
    incar.write_text(
        "SYSTEM = test # comment\n"
        "NSW 50 ! inline\n"
        "! full comment line\n"
        "\n"
        "ISPIN = 2; LDAU = .TRUE.\n"
        "NELM\n",
        encoding="utf-8",
    )
    parsed = parse_incar(incar)
    assert parsed["tags"] == {
        "SYSTEM": "test",
        "NSW": "50",
        "ISPIN": "2",
        "LDAU": ".TRUE.",
    }
