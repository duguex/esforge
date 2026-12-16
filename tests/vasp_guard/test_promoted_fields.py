"""First-class coverage for high-frequency SCF and DFT+U/GGA controls."""

from __future__ import annotations

from pathlib import Path

import pytest

from dft_utils.ir import CalcIR
from vasp_guard.compiler import PROTECTED_TAGS, compile_spec
from vasp_guard.decompiler import decompile_dir
from vasp_guard.preflight import run_preflight

pytestmark = pytest.mark.requires_potcar

POSCAR = """Si diamond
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

BASE = {"task": "static", "xc": "pbe", "spin": {"mode": "collinear"}}
PROMOTED = {
    "NELMIN": (6, "tuning", "nelmin"),
    "AMIX": (0.2, "tuning", "amix"),
    "BMIX": (0.8, "tuning", "bmix"),
    "AMIX_MAG": (0.1, "tuning", "amix_mag"),
    "BMIX_MAG": (0.9, "tuning", "bmix_mag"),
    "LDAUPRINT": (2, "physics", "ldauprint"),
    "GGA_COMPAT": (False, "physics", "gga_compat"),
}


def _calc_dir(tmp_path: Path) -> Path:
    d = tmp_path / "promoted"
    d.mkdir()
    (d / "POSCAR").write_text(POSCAR, encoding="utf-8")
    return d


@pytest.mark.parametrize("tag", PROMOTED)
def test_each_promoted_tag_roundtrips_as_first_class(tmp_path: Path, tag: str) -> None:
    raw, axis, field = PROMOTED[tag]
    spec = {**BASE, axis: {field: raw}}
    d = _calc_dir(tmp_path)
    first = compile_spec(d, spec)
    assert tag in first["tags"]
    dec = decompile_dir(d, include_extra_overrides=True, roundtrip_check=True)
    assert dec["roundtrip"]["semantic_mismatches"] == []
    assert tag not in dec["extra_valid_tags"]
    assert tag not in dec["spec"].get("overrides", {})
    if axis == "physics":
        assert dec["spec"][field] == raw
    else:
        assert dec["spec"][axis][field] == raw
    assert tag in PROTECTED_TAGS

    second = compile_spec(d, dec["spec"])
    assert second["tags"][tag] == first["tags"][tag]
    redec = decompile_dir(d)["spec"]
    if axis == "physics":
        assert redec[field] == raw
    else:
        assert redec[axis][field] == raw


def test_all_promoted_fields_compile_decompile_and_calc_ir_bridge(tmp_path: Path) -> None:
    spec = {
        **BASE,
        "xc": "pbesol",
        "tuning": {PROMOTED[tag][2]: PROMOTED[tag][0] for tag in PROMOTED if PROMOTED[tag][1] == "tuning"},
        "physics": {"ldauprint": 2, "gga_compat": False},
        "dft_u": {"u_values": {"Si": 3.0}, "l_values": {"Si": 1}},
    }
    d = _calc_dir(tmp_path)
    comp = compile_spec(d, spec)
    assert comp["preflight"]["ok"]
    assert comp["tags"]["GGA"] == "PS"
    dec = decompile_dir(d, roundtrip_check=True)
    assert dec["roundtrip"]["ok"]
    assert dec["spec"]["tuning"] == spec["tuning"] | {
        key: value for key, value in dec["spec"]["tuning"].items() if key not in spec["tuning"]
    }
    assert dec["spec"]["ldauprint"] == 2
    assert dec["spec"]["gga_compat"] is False

    ir = CalcIR.from_calc_spec(dec["spec"])
    for _, axis, field in PROMOTED.values():
        assert getattr(getattr(ir, axis), field) == spec[axis][field]
    restored = ir.to_calc_spec()
    assert all(restored["tuning"][field] == value for field, value in spec["tuning"].items())
    assert restored["physics"]["ldauprint"] == 2
    assert restored["physics"]["gga_compat"] is False
    assert CalcIR.from_calc_spec(restored) == ir
    compile_spec(d, restored)
    assert all(decompile_dir(d)["spec"]["tuning"][field] == value for field, value in spec["tuning"].items())


def test_legacy_promoted_overrides_migrate_and_cannot_shadow(tmp_path: Path) -> None:
    d = _calc_dir(tmp_path)
    comp = compile_spec(d, {**BASE, "overrides": {"amix": 0.3, "LDAUPRINT": ".FALSE."}})
    assert comp["tags"]["AMIX"] == "0.3"
    assert comp["tags"]["LDAUPRINT"] == "0"
    dec = decompile_dir(d, include_extra_overrides=True)
    assert dec["spec"]["tuning"]["amix"] == 0.3
    assert dec["spec"]["ldauprint"] == 0
    assert not dec["spec"].get("overrides")
    with pytest.raises(ValueError, match="同时设置"):
        compile_spec(d, {**BASE, "tuning": {"amix": 0.4}, "overrides": {"AMIX": 0.3}})


def test_nelmin_conflict_warning(tmp_path: Path) -> None:
    d = _calc_dir(tmp_path)
    compile_spec(d, {**BASE, "tuning": {"nelmin": 120}})
    pf = run_preflight(d)
    assert any(w["code"] == "NELMIN_EXCEEDS_NELM" for w in pf["warnings"])
    assert pf["ok"]  # advisory, not a new rejection gate


def test_magnetic_mixing_warning_only_for_nonspin(tmp_path: Path) -> None:
    d = _calc_dir(tmp_path)
    compile_spec(d, {**BASE, "spin": {"mode": "nonmagnetic"}, "tuning": {"amix_mag": 0.1, "bmix_mag": 0.9}})
    pf = run_preflight(d)
    assert any(w["code"] == "MAGNETIC_MIXING_NONSPIN" for w in pf["warnings"])
    compile_spec(d, {**BASE, "tuning": {"amix_mag": 0.1}})
    assert not any(w["code"] == "MAGNETIC_MIXING_NONSPIN" for w in run_preflight(d)["warnings"])


@pytest.mark.parametrize("ldau", [None, ".FALSE.", ".TRUE."])
def test_ldauprint_warning_follows_ldau_state(tmp_path: Path, ldau: str | None) -> None:
    d = _calc_dir(tmp_path)
    compile_spec(d, {**BASE, "ldauprint": 2})
    if ldau is None:
        incar = (d / "INCAR").read_text(encoding="utf-8")
        (d / "INCAR").write_text("\n".join(line for line in incar.splitlines() if not line.startswith("LDAU =")) + "\n", encoding="utf-8")
    else:
        incar = (d / "INCAR").read_text(encoding="utf-8")
        (d / "INCAR").write_text(incar + f"\nLDAU = {ldau}\n", encoding="utf-8")
    warnings = run_preflight(d)["warnings"]
    found = any(w["code"] == "LDAUPRINT_WITHOUT_LDAU" for w in warnings)
    assert found is (ldau != ".TRUE.")
