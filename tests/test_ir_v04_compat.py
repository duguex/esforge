"""Compatibility and isolation tests for the v0.4 CalcIR contract."""

from __future__ import annotations

from copy import deepcopy

import pytest
from pydantic import ValidationError

from dft_utils.ir import (
    CALC_IR_SCHEMA,
    CALC_IR_VERSION,
    CalcIR,
    IR_SCHEMA,
    IR_VERSION,
    SemanticIR,
    gga_to_xc,
    xc_to_gga,
)
from dft_utils.protocol import CodePlugin


@pytest.fixture
def semantic_v03() -> dict:
    return {
        "schema": IR_SCHEMA,
        "version": IR_VERSION,
        "calc_class": "relax",
        "structure_ref": "Si:2",
        "physics": {
            "xc": "PW91",
            "spin": "collinear",
            "ispin": 2,
            "nupdown": 2,
            "cutoff_eV": 520,
            "smearing": {"method": "mp", "sigma_eV": 0.2, "ismear": 1},
            "ediff_eV": 1e-6,
            "max_scf": 80,
            "charge": 9,
        },
        "ionic": {"motion": "ions", "ibrion": 2, "isif": 2, "max_steps": 60},
        "electronics_algo": {"vasp_algo": "Normal"},
        "code_native": {"vasp": {"PREC": "Accurate"}, "openmx": {"foo": "bar"}},
        "provenance": {"source_code": "vasp", "unmapped": ["FOO"]},
        "ase_params": {"scf_maxiter": 80},
        "openmx_template": "geom_opt",
    }


def test_semantic_v03_migrates_to_calc_ir_and_round_trips(semantic_v03):
    ir = CalcIR.from_semantic_v03(semantic_v03)
    assert ir.schema_name == CALC_IR_SCHEMA == "dft_calc_ir"
    assert ir.version == CALC_IR_VERSION == "0.4.0"
    assert ir.task == "relax_ions"
    assert ir.physics.xc == "pw91"
    assert ir.physics.spin.mode == "collinear"
    assert ir.physics.spin.nupdown == 2
    assert ir.physics.max_ionic_steps == 60
    assert ir.physics.charge_q == 0  # legacy charge stored absolute NELECT
    assert ir.code_native.vasp["NELECT"] == 9
    assert ir.code_native.vasp["ISPIN"] == 2
    assert ir.code_native.vasp["IBRION"] == 2
    assert ir.code_native.vasp["ISIF"] == 2
    assert ir.code_native.vasp["ISMEAR"] == 1
    assert "ismear" not in ir.physics.smearing.model_dump()
    assert ir.code_native.vasp["ALGO"] == "Normal"
    assert ir.overrides == {}
    assert ir.ase_params == {"scf_maxiter": 80}
    assert CalcIR.from_envelope(ir.to_envelope()) == ir


def test_legacy_semantic_ir_object_is_still_supported():
    old = SemanticIR(calc_class="scf_metal")
    ir = CalcIR.from_semantic_v03(old)
    assert ir.task == "static"
    assert ir.physics.smearing.mode == "metal"
    assert "NELECT" not in ir.code_native.vasp


def test_legacy_semantic_ir_envelope_is_upgraded(semantic_v03):
    old = SemanticIR.from_envelope({"data": semantic_v03})
    ir = CalcIR.from_envelope(old.to_envelope())
    assert ir.task == "relax_ions"
    assert ir.version == "0.4.0"


@pytest.mark.parametrize(
    ("calc_class", "isif", "task"),
    [("scf", None, "static"), ("scf_metal", None, "static"),
     ("relax", 3, "relax_cell"), ("relax", 2, "relax_ions"),
     ("band", None, "band"), ("md", None, "md"),
     ("unsupported", None, "unsupported")],
)
def test_legacy_task_mapping(calc_class, isif, task):
    ir = CalcIR.from_semantic_v03({"calc_class": calc_class, "ionic": {"isif": isif}})
    assert ir.task == task
    if calc_class == "scf_metal":
        assert ir.physics.smearing.mode == "metal"


REPRESENTATIVE_CALC_SPECS = [
    {"task": "static", "xc": "pbe", "spin": "nonmagnetic"},
    {"task": "static", "xc": "pbesol", "spin": "collinear", "charge": -1},
    {"task": "relax_ions", "xc": "r2scan", "vdw": "d3bj", "charge": 1,
     "spin": {"mode": "collinear", "nupdown": 2}},
    {"task": "relax_cell", "accuracy": "tight", "isif": 3,
     "kpoints": {"mode": "kspacing", "kspacing": 0.22}},
    {"task": "band", "kpoints": {"mode": "line"}},
    {"task": "freq", "spin": {"mode": "soc", "saxis": [0, 0, 1]}},
    {"task": "zfs", "spin": "collinear"},
    {"task": "hyperfine", "charge": 2, "dft_u": {
        "ldautype": 2, "u_values": {"Zn": 4.0}, "l_values": {"Zn": 2}}},
    {"task": "dielectric", "tuning": {"dipole_axis": 3, "write_outputs": "charge"}},
    {"task": "optics", "smearing": {"mode": "metal", "sigma_eV": 0.1}},
    {"task": "md", "runtime": {"ncore": 4, "npar": 2, "kpar": 1, "nsim": 2},
     "workflow": {"from_dir": "../scf", "inherit_structure": True,
                  "inherit_potcar": True, "inherit_chgcar": True,
                  "inherit_wavecar": True}},
    {"task": "static", "potcar": {"strategy": "vasp_default", "regenerate": True,
                                   "pot_dir": "/tmp/pots", "overrides": {"Si": "Si_GW"}},
     "tuning": {"lreal": "false", "scf_stability": "robust", "symmetry": "off"},
     "overrides": {"LWAVE": True}, "code_native": {"vasp": {"PREC": "Accurate"}}},
    {"task": "static", "nelect": 9, "charge": -1, "system": "Si8"},
    {"task": "static", "GGA": "PS", "ispin": 2, "ibrion": -1, "vasp_algo": "Fast"},
    {"task": "static", "xc": "pbesol", "tuning": {
        "nelmin": 6, "amix": 0.2, "bmix": 0.8, "amix_mag": 0.1, "bmix_mag": 0.9,
    }, "ldauprint": 2, "gga_compat": False},
    {"task": "static", "physics": {"ldauprint": True, "gga_compat": True},
     "tuning": {"nelmin": 8, "amix": 0.4}},
]


@pytest.mark.parametrize("spec", REPRESENTATIVE_CALC_SPECS)
def test_calc_spec_round_trip(spec):
    original = deepcopy(spec)
    ir = CalcIR.from_calc_spec(spec)
    assert spec == original  # adapters must not mutate their caller's payload
    assert CalcIR.from_envelope(ir.to_envelope()) == ir
    restored = ir.to_calc_spec()
    assert CalcIR.from_calc_spec(restored) == ir


def test_promoted_controls_bridge_without_overrides_or_native_leaks():
    spec = {
        "task": "static",
        "tuning": {"nelmin": 6, "amix": 0.2, "bmix": 0.8, "amix_mag": 0.1, "bmix_mag": 0.9},
        "ldauprint": 2,
        "gga_compat": False,
    }
    original = deepcopy(spec)
    ir = CalcIR.from_calc_spec(spec)
    assert spec == original
    assert ir.overrides == {}
    assert all(ir.tuning.model_dump(exclude_none=True)[field] == value for field, value in spec["tuning"].items())
    assert ir.physics.ldauprint == 2
    assert ir.physics.gga_compat is False
    assert not any(tag in ir.code_native.vasp for tag in (
        "NELMIN", "AMIX", "BMIX", "AMIX_MAG", "BMIX_MAG", "LDAUPRINT", "GGA_COMPAT",
    ))
    restored = ir.to_calc_spec()
    assert all(restored["tuning"][field] == value for field, value in spec["tuning"].items())
    assert restored["physics"]["ldauprint"] == 2
    assert restored["physics"]["gga_compat"] is False
    assert CalcIR.from_calc_spec(restored) == ir


def test_calc_spec_shorthand_and_v03_spin_normalization():
    assert CalcIR.from_calc_spec({"spin": "nonmagnetic"}).physics.spin.mode == "off"
    assert CalcIR.from_calc_spec({"spin": "collinear"}).physics.spin.mode == "collinear"
    assert CalcIR.from_calc_spec({"spin": {"mode": "noncollinear"}}).physics.spin.mode == "noncollinear"


def test_gga_ps_is_pbesol_not_pbe():
    assert gga_to_xc("PS") == "PBE"  # legacy helper remains backward-compatible
    ir = CalcIR.from_calc_spec({"GGA": "PS"})
    assert ir.physics.xc == "pbesol"
    assert xc_to_gga(ir.physics.xc) == "PS"


def test_net_charge_and_nelect_have_distinct_semantics():
    ir = CalcIR.from_calc_spec({"charge": -1, "nelect": 9.0})
    assert ir.physics.charge_q == -1
    assert "NELECT" not in ir.overrides
    assert ir.code_native.vasp["NELECT"] == 9.0
    spec = ir.to_calc_spec()
    assert spec["physics"]["charge_q"] == -1
    assert spec["nelect"] == 9.0

    # An absolute electron count alone cannot determine net charge without
    # POTCAR ZVAL information, so charge_q must remain neutral/default.
    native_only = CalcIR.from_calc_spec({"nelect": 9.0})
    assert native_only.physics.charge_q == 0
    assert "charge" not in native_only.to_calc_spec()


def test_code_native_is_not_compile_overrides():
    ir = CalcIR.from_calc_spec({
        "task": "static",
        "NELECT": 9,
        "code_native": {"vasp": {"ISPIN": 2, "ENCUT": 520}},
        "overrides": {"LWAVE": True},
    })
    assert ir.overrides == {"LWAVE": True}
    assert ir.code_native.vasp == {"ISPIN": 2, "ENCUT": 520, "NELECT": 9}
    ir.overrides["LCHARG"] = True
    assert "LCHARG" not in ir.code_native.vasp
    with pytest.raises(ValidationError):
        ir.code_native.vasp = {}
    with pytest.raises(TypeError):
        ir.code_native.vasp["ISPIN"] = 1
    restored = ir.to_calc_spec()
    assert restored["overrides"] == {"LWAVE": True, "LCHARG": True}
    assert restored["code_native"]["vasp"]["ISPIN"] == 2
    assert "ISPIN" not in restored["overrides"]


def test_calc_spec_potcar_alias_and_unknown_fields():
    ir = CalcIR.from_calc_spec({"potcar": {"strategy": "omx_vps"}, "future_axis": 7})
    assert ir.pseudo.strategy == "omx_vps"
    assert "future_axis" in ir.provenance.unmapped
    assert "future_axis" not in ir.overrides


def test_protocol_deterministic_slots_are_optional_and_explicit(tmp_path):
    plugin = CodePlugin("vasp", "VASP", "VASP plugin", "0.4", tmp_path)
    assert plugin.compiler_module is None
    assert plugin.decompiler_module is None
    assert plugin.preflight_module is None
    assert plugin.verify_module is None
    plugin = CodePlugin(
        "vasp", "VASP", "VASP plugin", "0.4", tmp_path,
        compiler_module="vasp_guard.compiler",
        decompiler_module="vasp_guard.decompiler",
        preflight_module="vasp_guard.preflight",
        verify_module="vasp_guard.verify",
    )
    assert plugin.compiler_module == "vasp_guard.compiler"
    assert plugin.verify_module == "vasp_guard.verify"
