"""Phase-2 OpenMX compiler/preflight regressions for Issue #26."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dft_utils.ir import CalcIR
from omx_tools.compiler import compile as compile_omx
from omx_tools.mapping import KB_EV_PER_K, default_mapping, forward
from omx_tools.plugin import plugin
from omx_tools.preflight import run_preflight, validate_dat_text
from omx_tools.semantic import encode_vasp
from omx_tools.vasp2omx import _build_calc_ir


POSCAR = """Si2
5.43
1 0 0
0 1 0
0 0 1
Si
2
Direct
0 0 0
0.25 0.25 0.25
"""


@pytest.fixture
def calc_dir(tmp_path: Path) -> Path:
    (tmp_path / "POSCAR").write_text(POSCAR, encoding="utf-8")
    return tmp_path


@pytest.fixture
def data_path(tmp_path: Path) -> Path:
    """Minimal on-disk OpenMX data tree; schema/manual data remain real files."""
    root = tmp_path / "DFT_DATA19"
    (root / "VPS").mkdir(parents=True)
    (root / "PAO").mkdir()
    (root / "VPS" / "Si_PBE19.vps").write_text("valence.electron 4\n", encoding="utf-8")
    (root / "PAO" / "Si8.0-s2p2d1.pao").write_text("test PAO placeholder\n", encoding="utf-8")
    return root


def _compile(calc_dir: Path, data_path: Path, physics: dict, **kwargs):
    return compile_omx(
        CalcIR(physics=physics),
        calc_dir,
        data_path=str(data_path),
        **kwargs,
    )


def test_gga_ps_remains_pbesol_and_is_never_silent_pbe(calc_dir, data_path):
    result = _compile(calc_dir, data_path, {"xc": "pbesol"})

    assert "scf.XcType        GGA-PBE" in result["dat_text"]
    assert any(w["code"] == "XC_PBESOL_UNSUPPORTED" for w in result["warnings"])
    assert any(e["code"] == "XC_PBESOL_UNSUPPORTED" for e in result["errors"])
    assert result["manifest"]["requested"]["xc"] == "pbesol"
    assert not result["ok"]

    # The legacy adapter must also retain the neutral PBEsol token.
    semantic = encode_vasp({"GGA": "PS"})
    assert semantic.physics.xc == "pbesol"
    mapped, report = forward({"GGA": "PS"}, default_mapping(), return_report=True)
    assert mapped["scf_xctype"] == "GGA-PBEsol"
    assert any(w["code"] == "XC_PBESOL_UNSUPPORTED" for w in report["warnings"])


def test_ldau_emits_dudarev_hubbard_block(calc_dir, data_path):
    result = _compile(
        calc_dir,
        data_path,
        {"dft_u": {"ldautype": 2, "u_values": {"Si": 4.0},
                   "j_values": {"Si": 1.0}, "l_values": {"Si": 2}}},
    )

    assert result["ok"], result["errors"]
    assert "scf.Hubbard.U        On" in result["dat_text"]
    assert "scf.DFTU.Type        1" in result["dat_text"]
    assert "<Hubbard.U.values" in result["dat_text"]
    hubbard_line = next(line for line in result["dat_text"].splitlines() if line.strip().startswith("Si  1s"))
    fields = hubbard_line.split()
    assert fields[fields.index("1d") + 1] == "3"  # U_eff = 4 - 1
    assert result["manifest"]["emitted"]["hubbard_on"] is True

    mutated = result["dat_text"].replace("1d  3  2d", "1d  4  2d")
    checked = validate_dat_text(mutated, manifest=result["manifest"], data_path=str(data_path))
    assert any(e["code"] == "HUBBARD_U_MISMATCH" for e in checked["errors"])


def test_unsupported_ldautype_is_reported_and_omitted(calc_dir, data_path):
    result = _compile(
        calc_dir,
        data_path,
        {"dft_u": {"ldautype": 1, "u_values": {"Si": 4.0}, "l_values": {"Si": 2}}},
    )

    assert any(w["code"] == "LDAU_UNSUPPORTED" for w in result["warnings"])
    assert "<Hubbard.U.values" not in result["dat_text"]
    assert any(e["code"] == "LDAU_UNSUPPORTED" for e in result["errors"])


def test_magmom_writes_up_down_coordinate_columns(calc_dir, data_path):
    result = _compile(
        calc_dir,
        data_path,
        {"spin": {"mode": "collinear", "init_magmom": {"Si": [-3.0, -3.0]}}},
    )

    assert result["ok"], result["errors"]
    assert "scf.SpinPolarization        On" in result["dat_text"]
    coordinate_lines = [
        line.split() for line in result["dat_text"].splitlines()
        if line.strip().startswith(("1  Si", "2  Si"))
    ]
    assert len(coordinate_lines) == 2
    for fields in coordinate_lines:
        up, down = float(fields[5]), float(fields[6])
        assert up == 0.5 and down == 3.5
        assert up - down == -3.0
        assert up + down == 4.0


def test_sigma_converts_to_electronic_temperature(calc_dir, data_path):
    result = _compile(calc_dir, data_path, {"smearing": {"sigma_eV": 0.2}})

    assert result["ok"], result["errors"]
    expected_k = 0.2 / KB_EV_PER_K
    assert result["manifest"]["emitted"]["electronic_temperature_K"] == pytest.approx(expected_k)
    assert f"scf.ElectronicTemperature        {expected_k:.8g}" in result["dat_text"]
    assert "scf.ElectronicTemperature        1500" not in result["dat_text"]

    mutated = result["dat_text"].replace(f"{expected_k:.8g}", "1500")
    checked = validate_dat_text(mutated, manifest=result["manifest"], data_path=str(data_path))
    assert any(e["code"] == "SIGMA_TEMPERATURE_MISMATCH" for e in checked["errors"])


def test_vasp2omx_ir_bridge_preserves_all_four_axes(calc_dir, data_path):
    incar = {
        "GGA": "PS", "LDAU": True, "LDAUTYPE": 2, "LDAUL": 2,
        "LDAUU": 4.0, "LDAUJ": 1.0, "MAGMOM": "2*-3.0", "SIGMA": 0.2,
    }
    semantic = encode_vasp(incar, structure_path=str(calc_dir / "POSCAR"))
    ir, _warnings = _build_calc_ir(incar, semantic, str(calc_dir / "POSCAR"), None)

    assert ir.physics.xc == "pbesol"
    assert ir.physics.dft_u.u_values == {"Si": 4.0}
    assert ir.physics.spin.init_magmom == {"Si": [-3.0, -3.0]}
    result = compile_omx(ir, calc_dir, data_path=str(data_path), write_manifest=False)
    assert result["manifest"]["requested"]["xc"] == "pbesol"
    assert "1d  3" in result["dat_text"]
    assert "0.5  3.5" in result["dat_text"]
    assert f"{0.2 / KB_EV_PER_K:.8g}" in result["dat_text"]
    # Manifest-free compilation still cross-checks requested physics in memory.
    assert any(e["code"] == "XC_PBESOL_UNSUPPORTED" for e in result["errors"])


def test_compile_is_deterministic_and_protects_physics_axes(calc_dir, data_path):
    ir = CalcIR(
        physics={"xc": "pbe", "smearing": {"sigma_eV": 0.1}},
        code_native={"openmx": {"scf.XcType": "LDA"}},
    )
    first = compile_omx(ir, calc_dir, data_path=str(data_path))
    first_text = first["dat_text"]
    second = compile_omx(ir, calc_dir, data_path=str(data_path))
    assert second["dat_text"] == first_text
    assert "scf.XcType        GGA-PBE" in first_text
    assert "scf.XcType        LDA" not in first_text

    protected = CalcIR(overrides={"scf.XcType": "LDA"})
    with pytest.raises(ValueError, match="protected|受物理轴"):
        compile_omx(protected, calc_dir, data_path=str(data_path))


def test_compile_dry_run_and_run_preflight(calc_dir, data_path):
    dry = _compile(calc_dir, data_path, {"xc": "pbe"}, dry_run=True)
    assert dry["dat_path"] is None
    assert not (calc_dir / "input.dat").exists()
    assert dry["preflight"]["ok"]

    written = _compile(calc_dir, data_path, {"xc": "pbe"})
    assert written["ok"]
    assert Path(written["dat_path"]).is_file()
    manifest = json.loads((calc_dir / "compile_manifest.json").read_text(encoding="utf-8"))
    checked = run_preflight(calc_dir)
    assert checked["ok"], checked["errors"]
    assert checked["summary"]["manifest"] is True
    assert manifest["emitted"]["xc"] == "GGA-PBE"


def test_run_preflight_missing_directory_and_dat(tmp_path):
    missing_dir = run_preflight(tmp_path / "missing")
    assert not missing_dir["ok"]
    assert missing_dir["errors"][0]["code"] == "DIR_NOT_FOUND"

    missing_dat = run_preflight(tmp_path)
    assert not missing_dat["ok"]
    assert missing_dat["errors"][0]["code"] == "DAT_NOT_FOUND"


def test_openmx_plugin_registers_compiler_and_preflight():
    assert plugin.name == "omx"
    assert plugin.compiler_module == "omx_tools.compiler"
    assert plugin.preflight_module == "omx_tools.preflight"
