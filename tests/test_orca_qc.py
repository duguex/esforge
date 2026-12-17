"""Tests for ORCA 7 parser, compiler, preflight, FTS5 KB and plugin."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import tomllib
from importlib.metadata import EntryPoint
from pathlib import Path

import pytest

from dft_utils.ir import CalcIR
from orca_qc import compiler, parser, preflight, search
from orca_qc.plugin import plugin


SAMPLE = """! PBE0 def2-SVP Opt TightSCF D3BJ
%pal
  nprocs 4
end
%maxcore
  2000
end
%scf
  MaxIter 150
end
* xyzfile -1 2 water.xyz
"""

WATER_XYZ = """3
water molecule
O 0.0 0.0 0.0
H 0.0 0.0 0.96
H 0.0 0.92 -0.24
"""


def write_input(tmp_path: Path, text: str = SAMPLE) -> Path:
    (tmp_path / "water.xyz").write_text(WATER_XYZ, encoding="utf-8")
    path = tmp_path / "orca.inp"
    path.write_text(text, encoding="utf-8")
    return path


def test_parse_simple_percent_and_xyzfile(tmp_path):
    write_input(tmp_path)
    parsed = parser.parse_input(tmp_path / "orca.inp")
    assert parsed.simple[:5] == ["PBE0", "def2-SVP", "Opt", "TightSCF", "D3BJ"]
    assert parsed.blocks["pal"] == ["pal", "nprocs 4"]
    assert parsed.blocks["maxcore"] == ["maxcore", "2000"]
    assert parsed.charge == -1 and parsed.multiplicity == 2
    assert parsed.xyz_file == "water.xyz"
    assert [atom.symbol for atom in parsed.atoms] == ["O", "H", "H"]


def test_parse_inline_xyz_and_multiple_simple_lines(tmp_path):
    parsed = parser.parse_input_text("""! PBE
! Opt Freq
* xyz 0 1
C 0 0 0
O 0 0 1.2
*
""")
    assert parsed.simple == ["PBE", "Opt", "Freq"]
    assert parsed.atoms[1] == parser.Atom("O", 0, 0, 1.2)
    assert parsed.charge == 0 and parsed.multiplicity == 1


def test_decompile_cross_code_intent(tmp_path):
    write_input(tmp_path)
    ir = parser.decompile(tmp_path)
    assert isinstance(ir, CalcIR)
    assert ir.task == "relax_ions"
    assert ir.physics.xc == "pbe0"
    assert ir.physics.vdw == "d3bj"
    assert ir.physics.charge_q == -1
    assert ir.physics.spin.mode == "collinear"
    assert ir.physics.spin.nupdown == 0.5
    assert ir.physics.accuracy == "tight"
    assert ir.provenance.source_code == "orca_qc"
    assert not ir.overrides  # native blocks never become compile overrides
    assert ir.code_native.vasp == {} and ir.code_native.openmx == {}


@pytest.mark.parametrize("task,keyword", [
    ("static", None), ("relax_ions", "Opt"), ("relax_cell", "Opt"), ("freq", "Freq"),
])
def test_compiler_task_keywords(tmp_path, task, keyword):
    ir = CalcIR(task=task, physics={"charge_q": 0})
    path = compiler.compile(ir, tmp_path, structure=[("H", 0, 0, 0)], nprocs=2)
    text = path.read_text()
    assert path.name == "orca.inp"
    assert "* xyz 0 1" in text
    if keyword:
        assert keyword in text.splitlines()[0].split()
    else:
        assert "Opt" not in text and "Freq" not in text
    assert "nprocs 2" in text


@pytest.mark.parametrize("xc,keyword", [
    ("pbe", "PBE"), ("pbe0", "PBE0"), ("r2scan", "r2SCAN"), ("hse06", "HSE06"),
])
def test_compiler_xc_keywords(tmp_path, xc, keyword):
    ir = CalcIR(physics={"xc": xc, "charge_q": 0})
    path = compiler.compile(ir, tmp_path, structure=[("He", 0, 0, 0)])
    assert keyword in path.read_text().splitlines()[0].split()


@pytest.mark.parametrize("vdw,keyword", [("none", None), ("d3", "D3"), ("d3bj", "D3BJ"), ("d4", "D4")])
def test_compiler_dispersion_keywords(tmp_path, vdw, keyword):
    path = compiler.compile(CalcIR(physics={"vdw": vdw}), tmp_path, structure=[("He", 0, 0, 0)])
    tokens = path.read_text().splitlines()[0].split()
    assert (keyword in tokens) if keyword else (keyword is None and not ({"D3", "D3BJ", "D4"} & set(tokens)))


def test_compiler_charge_and_multiplicity(tmp_path):
    ir = CalcIR(physics={"charge_q": 1, "spin": {"mode": "collinear", "nupdown": 1.5}})
    path = compiler.compile(ir, tmp_path, structure=[("O", 0, 0, 0), ("H", 0, 0, 1), ("H", 0, 1, 0)])
    assert "* xyz 1 4" in path.read_text()


def test_compiler_rejects_noninteger_charge(tmp_path):
    with pytest.raises(ValueError, match="charge_q"):
        compiler.compile(CalcIR(physics={"charge_q": 0.5}), tmp_path, structure=[("H", 0, 0, 0)])


def test_calc_ir_round_trip(tmp_path):
    write_input(tmp_path)
    original = parser.decompile(tmp_path)
    restored = CalcIR.from_envelope(original.to_envelope())
    assert restored == original
    # The compiler restores typed intent but cannot overwrite a source XYZ.
    path = compiler.compile(restored, tmp_path, structure=parser.parse_input(tmp_path / "orca.inp").atoms)
    again = parser.decompile(tmp_path)
    assert again.task == original.task
    assert again.physics.xc == original.physics.xc
    assert again.physics.vdw == original.physics.vdw
    assert again.physics.charge_q == original.physics.charge_q
    assert again.physics.spin == original.physics.spin
    assert path.is_file()


def test_compiler_deterministic_and_preserves_runtime(tmp_path):
    write_input(tmp_path, SAMPLE.replace("def2-SVP", "def2-TZVP"))
    ir = parser.decompile(tmp_path)
    first = compiler.compile(ir, tmp_path).read_text()
    second = compiler.compile(ir, tmp_path).read_text()
    assert first == second
    assert "def2-TZVP" in first
    assert "nprocs 4" in first and "2000" in first and "MaxIter 150" in first


def test_code_native_snapshot_is_never_compiled(tmp_path):
    ir = CalcIR(code_native={"vasp": {"ENCUT": 520}, "openmx": {"scf.max_iter": 1}},
                physics={"charge_q": 0})
    text = compiler.compile(ir, tmp_path, structure=[("H", 0, 0, 0)]).read_text()
    assert "ENCUT" not in text and "520" not in text and "MaxIter" not in text


@pytest.mark.parametrize("overrides", [
    {"xc": "PBE0"}, {"task": "freq"}, {"basis": "def2-TZVP"}, {"nprocs": -1},
    {"orca_simple": ["Opt"]}, {"orca_simple": ["PBE0"]}, {"orca_simple": ["def2-TZVP"]},
    {"orca_simple": ["bad\n* xyz 0 1"]}, {"orca.inp": "evil"}, {"scf": {"MaxIter": 1}},
])
def test_compiler_protects_core_keywords(tmp_path, overrides):
    with pytest.raises(ValueError):
        compiler.compile(CalcIR(overrides=overrides), tmp_path, structure=[("H", 0, 0, 0)])


def test_compiler_allows_explicit_non_core_overrides(tmp_path):
    ir = CalcIR(overrides={"orca_simple": ["SlowConv"], "nprocs": 8, "maxcore": 4000})
    text = compiler.compile(ir, tmp_path, structure=[("He", 0, 0, 0)]).read_text()
    assert "SlowConv" in text and "nprocs 8" in text and "4000" in text


def test_preflight_valid_charged_doublet(tmp_path):
    write_input(tmp_path)
    report = preflight.run_preflight(tmp_path)
    assert report["ok"], report
    assert report["summary"]["electrons"] == 11
    assert report["summary"]["unpaired_electrons"] == 1
    assert report["summary"]["nprocs"] == 4


def test_preflight_even_electron_odd_multiplicity_fails(tmp_path):
    write_input(tmp_path, SAMPLE.replace("* xyzfile -1 2", "* xyzfile -1 3"))
    report = preflight.run_preflight(tmp_path)
    assert not report["ok"]
    assert any("parity mismatch" in error for error in report["errors"])


def test_preflight_neutral_water_singlet_passes(tmp_path):
    write_input(tmp_path, SAMPLE.replace("* xyzfile -1 2 water.xyz", "* xyz 0 1\nO 0 0 0\nH 0 0 0.96\nH 0 0.92 -0.24\n*"))
    assert preflight.run_preflight(tmp_path)["ok"]


@pytest.mark.parametrize("header,message", [
    ("* xyzfile 0.0 1 water.xyz", "integers"),
    ("* xyzfile 0 0 water.xyz", "at least 1"),
    ("* xyzfile 0 water.xyz", "integers"),
])
def test_preflight_invalid_coordinate_headers(tmp_path, header, message):
    write_input(tmp_path, SAMPLE.replace("* xyzfile -1 2 water.xyz", header))
    report = preflight.run_preflight(tmp_path)
    assert not report["ok"]
    assert any(message in error for error in report["errors"]), report


def test_preflight_missing_simple_and_coordinates(tmp_path):
    write_input(tmp_path, "%maxcore\n1000\nend\n")
    report = preflight.run_preflight(tmp_path)
    assert not report["ok"]
    assert any("simple-input" in error for error in report["errors"])
    assert any("coordinate block" in error for error in report["errors"])


@pytest.mark.parametrize("old,new", [
    ("nprocs 4", "nprocs 0"), ("nprocs 4", "nprocs nope"),
    ("\n  2000\n", "\n  100\n"), ("\n  2000\n", "\n  70000\n"),
])
def test_preflight_resource_checks(tmp_path, monkeypatch, old, new):
    monkeypatch.setenv("ORCA_MAX_TOTAL_MB", "1000000")
    write_input(tmp_path, SAMPLE.replace(old, new))
    report = preflight.run_preflight(tmp_path)
    if new.startswith("nprocs"):
        assert not report["ok"], report
    else:
        assert report["ok"] and report["warnings"], report


@pytest.mark.parametrize("first,second", [("PBE", "PBE0"), ("Opt", "Freq"), ("D3", "D3BJ")])
def test_preflight_conflicting_simple_keywords(tmp_path, first, second):
    text = SAMPLE.replace("PBE0 def2-SVP", f"{first} {second} def2-SVP")
    write_input(tmp_path, text)
    report = preflight.run_preflight(tmp_path)
    assert not report["ok"]
    assert any("conflicting" in error for error in report["errors"])


@pytest.mark.parametrize("method,xc", [
    ("B3LYP", "b3lyp"), ("wB97X-D3", "wb97x_d3"), ("wB97X-D4", "wb97x_d4"),
    ("B2PLYP", "b2plyp"), ("PWPB95", "pwpb95"), ("DSD-PBEB95", "dsd_pbeb95"),
    ("DLPNO-CCSD(T)", "dlpno_ccsd_t"), ("NEVPT2", "nevpt2"), ("CASSCF", "casscf"),
    ("SC-NEVPT2", "nevpt2"), ("FIC-NEVPT2", "nevpt2"), ("DLPNO-NEVPT2", "nevpt2"),
])
def test_advanced_method_parse_compile_round_trip(tmp_path, method, xc):
    write_input(tmp_path, f"! {method} def2-TZVP\n* xyz 0 1\nHe 0 0 0\n*\n")
    original = parser.decompile(tmp_path)
    assert original.physics.xc == xc
    assert not original.overrides
    assert original.code_native.orca_qc["basis"] == "def2-TZVP"
    restored = CalcIR.from_envelope(original.to_envelope())
    assert restored == original
    compiler.compile(restored, tmp_path, structure=[("He", 0, 0, 0)])
    again = parser.decompile(tmp_path)
    assert again.physics.xc == xc
    assert method in again.code_native.orca_qc["simple"]
    assert again.code_native.orca_qc["simple"][0] == method


@pytest.mark.parametrize("xc,keyword", [
    ("wb97x_d3", "wB97X-D3"), ("wb97x_d4", "wB97X-D4"),
    ("b2plyp", "B2PLYP"), ("pwpb95", "PWPB95"), ("dsd_pbeb95", "DSD-PBEB95"),
    ("dlpno_ccsd_t", "DLPNO-CCSD(T)"), ("nevpt2", "NEVPT2"), ("casscf", "CASSCF"),
])
def test_compiler_advanced_method_keywords(tmp_path, xc, keyword):
    ir = CalcIR(physics={"xc": xc})
    path = compiler.compile(ir, tmp_path, structure=[("He", 0, 0, 0)])
    assert path.read_text().splitlines()[0].split()[1] == keyword


@pytest.mark.parametrize("keyword", [
    "B3LYP", "wB97X-D3", "wB97X-D4", "B2PLYP", "PWPB95", "DSD-PBEB95",
    "DLPNO-CCSD(T)", "NEVPT2", "CASSCF", "UKS", "UHF", "HFC", "ZFS",
])
def test_compiler_protects_advanced_method_keywords(tmp_path, keyword):
    with pytest.raises(ValueError, match="protected"):
        compiler.compile(CalcIR(overrides={"orca_simple": [keyword]}), tmp_path,
                         structure=[("He", 0, 0, 0)])


@pytest.mark.parametrize("block", ["eprnmr", "casscf", "mdci", "elprop", "rel", "tddft"])
def test_parse_additional_native_blocks(tmp_path, block):
    parsed = parser.parse_input_text(f"! PBE\n%{block}\n  value 1\nend\n* xyz 0 1\nHe 0 0 0\n*\n")
    assert parsed.blocks[block] == [block, "value 1"]


HFC_INPUT = """! UKS PBE0 def2-TZVP HFC
* xyz 0 3
O 0 0 0
*
%eprnmr
  Nuclei = all O { aiso, adip, aorb }
  Nuclei = 1 { D, DSOC, DTensor }
end
"""


@pytest.mark.parametrize("spin_keyword", ["UKS", "UHF"])
@pytest.mark.parametrize("task_keyword,task", [("HFC", "hyperfine"), ("ZFS", "zfs")])
def test_open_shell_hfc_zfs_native_round_trip(tmp_path, spin_keyword, task_keyword, task):
    write_input(tmp_path, HFC_INPUT.replace("UKS", spin_keyword).replace("HFC", task_keyword))
    original = parser.decompile(tmp_path)
    assert original.task == task
    assert original.physics.spin.mode == "collinear"
    assert original.physics.spin.nupdown == 1.0
    assert original.code_native.orca_qc["blocks"]["eprnmr"][1] == "Nuclei = all O { aiso, adip, aorb }"
    compiler.compile(CalcIR.from_envelope(original.to_envelope()), tmp_path,
                     structure=[("O", 0, 0, 0)])
    text = (tmp_path / "orca.inp").read_text()
    assert f"! PBE0 def2-TZVP {task_keyword} {spin_keyword}" in text
    assert "* xyz 0 3" in text
    assert "%eprnmr" in text and "DTensor" in text and "aorb" in text
    again = parser.decompile(tmp_path)
    assert again.task == original.task and again.physics == original.physics
    assert again.code_native.orca_qc["blocks"]["eprnmr"] == original.code_native.orca_qc["blocks"]["eprnmr"]
    assert set(again.code_native.orca_qc["simple"]) == set(original.code_native.orca_qc["simple"])


@pytest.mark.parametrize("method", ["B2PLYP", "PWPB95", "DSD-PBEB95", "DLPNO-CCSD(T)"])
def test_preflight_correlated_methods_require_auxiliary_basis(tmp_path, method):
    write_input(tmp_path, f"! {method} def2-TZVP\n* xyz 0 1\nHe 0 0 0\n*\n")
    report = preflight.run_preflight(tmp_path)
    assert not report["ok"]
    assert any("auxiliary basis" in error for error in report["errors"])
    assert report["suggestions"][0]["code"] == "ORCA_MISSING_AUX_BASIS"
    assert "AutoAux" in report["suggestions"][0]["suggested_command"]


@pytest.mark.parametrize("keyword,aux", [
    ("RIJCOSX", "def2/J"), ("RIJK", "def2/JK"), ("RI-JK", "def2/J"),
    ("RI-MP2", "def2-TZVP/C"), ("B2PLYP", "def2-TZVP/C"),
    ("DLPNO-CCSD(T)", "cc-pVTZ/C"), ("PWPB95", "AutoAux"),
    ("DSD-PBEB95", "AutoAux"),
])
def test_preflight_accepts_matching_auxiliary_basis(tmp_path, keyword, aux):
    write_input(tmp_path, f"! {keyword} def2-TZVP {aux}\n* xyz 0 1\nHe 0 0 0\n*\n")
    assert preflight.run_preflight(tmp_path)["ok"], preflight.run_preflight(tmp_path)


@pytest.mark.parametrize("keyword", ["RIJCOSX", "RIJK", "RI-JK", "RI-MP2"])
def test_preflight_ri_methods_require_auxiliary_basis(tmp_path, keyword):
    write_input(tmp_path, f"! PBE {keyword} def2-SVP\n* xyz 0 1\nHe 0 0 0\n*\n")
    report = preflight.run_preflight(tmp_path)
    assert not report["ok"] and any("auxiliary basis" in error for error in report["errors"])


def test_preflight_total_memory_budget(tmp_path, monkeypatch):
    monkeypatch.setenv("ORCA_MAX_TOTAL_MB", "16000")
    write_input(tmp_path, SAMPLE.replace("nprocs 4", "nprocs 4").replace("\n  2000\n", "\n  5000\n"))
    report = preflight.run_preflight(tmp_path)
    assert not report["ok"]
    assert report["summary"]["requested_total_mb"] == 20000
    assert any("20000 MB total" in error and "4000 MB per rank" in error for error in report["errors"])
    write_input(tmp_path, SAMPLE.replace("\n  2000\n", "\n  4000\n"))
    assert preflight.run_preflight(tmp_path)["ok"]


@pytest.mark.parametrize("method", ["NEVPT2", "CASSCF", "SC-NEVPT2", "FIC-NEVPT2"])
def test_preflight_casscf_requires_active_space(tmp_path, method):
    write_input(tmp_path, f"! {method} def2-TZVP\n* xyz 0 1\nHe 0 0 0\n*\n")
    report = preflight.run_preflight(tmp_path)
    assert report["ok"] and any("%casscf active space" in warning for warning in report["warnings"])
    assert report["suggestions"][0]["code"] == "ORCA_MISSING_ACTIVE_SPACE"
    write_input(tmp_path, f"! {method} def2-TZVP\n%casscf\n  nel 2\n  norb 2\nend\n* xyz 0 1\nHe 0 0 0\n*\n")
    assert not any("%casscf active space" in warning for warning in preflight.run_preflight(tmp_path)["warnings"])


@pytest.mark.parametrize("keyword", ["HFC", "ZFS"])
def test_preflight_hfc_zfs_guidance(tmp_path, keyword):
    write_input(tmp_path, HFC_INPUT.replace("HFC", keyword))
    report = preflight.run_preflight(tmp_path)
    assert report["ok"]
    assert any("core-property/relativistic basis" in warning for warning in report["warnings"])
    write_input(tmp_path, HFC_INPUT.replace("HFC", keyword).replace("%eprnmr\n  Nuclei = all O { aiso, adip, aorb }\n  Nuclei = 1 { D, DSOC, DTensor }\nend\n", ""))
    report = preflight.run_preflight(tmp_path)
    assert report["ok"] and any("without %eprnmr" in warning for warning in report["warnings"])
    assert any(item["code"] == "ORCA_MISSING_EPRNMR" for item in report["suggestions"])


def test_preflight_open_shell_parity_and_closed_shell_uks(tmp_path):
    write_input(tmp_path, HFC_INPUT.replace("* xyz 0 3", "* xyz 0 2"))
    report = preflight.run_preflight(tmp_path)
    assert not report["ok"] and any("parity mismatch" in error for error in report["errors"])
    write_input(tmp_path, HFC_INPUT.replace("* xyz 0 3", "* xyz 0 1").replace("O 0 0 0", "He 0 0 0"))
    report = preflight.run_preflight(tmp_path)
    assert report["ok"] and any("closed-shell" in warning for warning in report["warnings"])


def test_preflight_nevpt2_selected_in_casscf_block(tmp_path):
    write_input(tmp_path, "! PBE def2-TZVP\n%casscf\n  nel 2\n  norb 2\n  PTMethod SC_NEVPT2\nend\n* xyz 0 1\nHe 0 0 0\n*\n")
    report = preflight.run_preflight(tmp_path)
    assert report["ok"]
    write_input(tmp_path, "! PBE def2-TZVP\n%casscf\n  PTMethod SC_NEVPT2\nend\n* xyz 0 1\nHe 0 0 0\n*\n")
    report = preflight.run_preflight(tmp_path)
    assert any("NEVPT2 needs a %casscf active space" in warning for warning in report["warnings"])


def test_casscf_active_space_native_round_trip(tmp_path):
    text = "! CASSCF def2-TZVP\n%casscf\n  nel 2\n  norb 2\n  mult 1\n  nroots 1\nend\n* xyz 0 1\nHe 0 0 0\n*\n"
    write_input(tmp_path, text)
    ir = parser.decompile(tmp_path)
    compiler.compile(ir, tmp_path, structure=[("He", 0, 0, 0)])
    parsed = parser.parse_input(tmp_path / "orca.inp")
    assert parsed.blocks["casscf"] == ir.code_native.orca_qc["blocks"]["casscf"]
    assert preflight.run_preflight(tmp_path)["ok"], preflight.run_preflight(tmp_path)


def test_compiler_rejects_malformed_native_restoration_snapshot(tmp_path):
    ir = CalcIR(code_native={"orca_qc": {"simple": ["PBE"], "blocks": {
        "eprnmr": ["eprnmr", "end", "* xyz 0 1"],
    }}})
    with pytest.raises(ValueError, match="section marker"):
        compiler.compile(ir, tmp_path, structure=[("He", 0, 0, 0)])
    ir = CalcIR(code_native={"orca_qc": {"basis": "def2-SVP * xyz 0 1"}})
    with pytest.raises(ValueError, match="basis-set"):
        compiler.compile(ir, tmp_path, structure=[("He", 0, 0, 0)])


def test_markdown_chunks_by_heading_and_fence():
    text = """# Manual
Intro.
## SCF
Tight convergence.
```text
# not a heading
```
### Metals
Use smearing.
## Geometry
Optimize.
"""
    chunks = search._markdown_chunks(text)
    assert [chunk["title"] for chunk in chunks] == ["Manual", "SCF", "Metals", "Geometry"]
    assert chunks[1]["heading_path"] == "Manual > SCF"
    assert "# not a heading" in chunks[1]["content"]


def test_fts5_kb_build_search_and_rebuild(tmp_path):
    md = tmp_path / "manual.md"
    md.write_text("""# ORCA 7 Manual
## SCF convergence
TightSCF improves convergence for transition metals.
## Geometry optimization
Use Opt with D3BJ for dispersion.
## Frequency
Freq performs a harmonic analysis.
""", encoding="utf-8")
    db = tmp_path / "kb.db"
    stats = search.build_kb_from_markdown(md, db, with_embeddings=False)
    assert stats["chunks"] == 3 and stats["documents"] == 1
    results = search.search_kb("transition metals", db)
    assert results and "SCF convergence" in results[0]["title"]
    assert "TightSCF" in results[0]["content"]
    assert results[0]["heading_path"] == "ORCA 7 Manual > SCF convergence"
    assert len(search.search_kb("Optimization ORCA", db, limit=1)) == 1
    assert search.search_kb('" OR * -', db) == []
    search.build_kb_from_markdown(md, db, with_embeddings=False)
    with sqlite3.connect(db) as connection:
        assert connection.execute("SELECT count(*) FROM chunks").fetchone()[0] == 3
        assert connection.execute("SELECT count(*) FROM chunks_fts").fetchone()[0] == 3


def _mock_embeddings(monkeypatch):
    """Configure a deterministic local stand-in for the NVIDIA embedding API."""
    from dft_utils import embedding

    monkeypatch.setenv("ESFORGE_EMBED_BACKEND", "nvidia_nim")
    monkeypatch.setattr(embedding, "_EMBED_BACKEND", "nvidia_nim")
    monkeypatch.setattr(embedding, "NVIDIA_EMBED_MODEL", "mock-nim")

    def embed_batch(texts, *, input_type="passage", batch_size=16):
        assert input_type == "passage"
        return [[1.0, 0.0] if "SCF" in text else [0.0, 1.0] for text in texts]

    def embed(text, *, input_type="query"):
        assert input_type == "query"
        return [0.0, 1.0]

    monkeypatch.setattr(embedding, "embed_batch", embed_batch)
    monkeypatch.setattr(embedding, "embed", embed)
    return embedding


def test_vector_kb_build_stores_float32_blobs_and_metadata(tmp_path, monkeypatch):
    _mock_embeddings(monkeypatch)
    md = tmp_path / "manual.md"
    md.write_text("# ORCA\n## SCF\nConvergence.\n## Geometry\nOptimization.\n", encoding="utf-8")
    db = tmp_path / "vectors.db"
    stats = search.build_kb_from_markdown(md, db)
    assert stats["chunks"] == 2
    with sqlite3.connect(db) as connection:
        rows = connection.execute(
            "SELECT embedding, dim FROM chunk_embeddings ORDER BY chunk_id"
        ).fetchall()
        meta = dict(connection.execute("SELECT key, value FROM meta"))
    assert len(rows) == 2 and all(len(blob) == 8 for blob, _ in rows)
    assert {dim for _, dim in rows} == {2}
    assert meta == {
        "embedding_backend": "nvidia_nim", "embedding_model": "mock-nim", "embedding_dim": "2",
    }


def test_hybrid_search_fuses_vector_only_and_lexical_hits(tmp_path, monkeypatch):
    _mock_embeddings(monkeypatch)
    md = tmp_path / "manual.md"
    md.write_text("# ORCA\n## SCF\nConvergence.\n## Geometry\nOptimization.\n", encoding="utf-8")
    db = tmp_path / "vectors.db"
    search.build_kb_from_markdown(md, db)
    # No lexical hit: semantic vector retrieval still finds Geometry.
    semantic = search.hybrid_search_kb("electronic structure", db)
    assert semantic[0]["title"] == "Geometry"
    assert set(semantic[0]) == {
        "chunk_id", "title", "heading_path", "heading_level", "snippet", "content", "source", "score",
    }
    fused = search.search_kb("SCF", db, limit=2)
    assert {item["title"] for item in fused} == {"SCF", "Geometry"}
    assert fused[0]["score"] == pytest.approx(1 / 61 + 1 / 62)


def test_hybrid_search_reranks_when_environment_enabled(tmp_path, monkeypatch):
    embedding = _mock_embeddings(monkeypatch)
    md = tmp_path / "manual.md"
    md.write_text("# ORCA\n## SCF\nConvergence.\n## Geometry\nOptimization.\n", encoding="utf-8")
    db = tmp_path / "vectors.db"
    search.build_kb_from_markdown(md, db)
    calls = []

    def rerank(query, documents, *, top_k=None):
        calls.append((query, documents, top_k))
        return [{"index": 1, "logit": 2.0}, {"index": 0, "logit": 1.0}]

    monkeypatch.setattr(embedding, "rerank", rerank)
    monkeypatch.setenv("ESFORGE_RERANK", "1")
    results = search.search_kb("SCF", db, limit=2)
    assert [item["title"] for item in results] == ["Geometry", "SCF"]
    assert calls and calls[0][2] == 2
    monkeypatch.delenv("ESFORGE_RERANK")
    assert search.search_kb("SCF", db, limit=2)[0]["title"] == "SCF"
    assert search.search_kb("SCF", db, limit=2, rerank=True)[0]["title"] == "Geometry"


def test_rerank_unavailable_preserves_hybrid_results(tmp_path, monkeypatch):
    embedding = _mock_embeddings(monkeypatch)
    md = tmp_path / "manual.md"
    md.write_text("# ORCA\n## SCF\nConvergence.\n", encoding="utf-8")
    db = tmp_path / "vectors.db"
    search.build_kb_from_markdown(md, db)
    monkeypatch.setattr(embedding, "rerank", lambda *args, **kwargs: None)
    assert search.search_kb("SCF", db, rerank=True)[0]["title"] == "SCF"


@pytest.mark.parametrize("mismatch", [False, True])
def test_search_falls_back_to_fts_without_usable_vectors(tmp_path, monkeypatch, mismatch):
    embedding = _mock_embeddings(monkeypatch)
    md = tmp_path / "manual.md"
    md.write_text("# ORCA\n## SCF\nConvergence.\n", encoding="utf-8")
    db = tmp_path / "vectors.db"
    search.build_kb_from_markdown(md, db, with_embeddings=not mismatch)
    if mismatch:
        with sqlite3.connect(db) as connection:
            connection.execute("UPDATE meta SET value='3' WHERE key='embedding_dim'")

    def unexpected_embed(*args, **kwargs):
        raise AssertionError("vector backend should not be queried for unusable index")

    monkeypatch.setattr(embedding, "embed", unexpected_embed)
    results = search.search_kb("SCF", db)
    assert len(results) == 1 and results[0]["title"] == "SCF"
    assert results[0]["score"] < 0  # original BM25 score is preserved on fallback


def test_search_falls_back_when_embedding_backend_is_offline(tmp_path, monkeypatch):
    embedding = _mock_embeddings(monkeypatch)
    md = tmp_path / "manual.md"
    md.write_text("# ORCA\n## SCF\nConvergence.\n", encoding="utf-8")
    db = tmp_path / "vectors.db"
    search.build_kb_from_markdown(md, db)

    def offline(*args, **kwargs):
        raise RuntimeError("offline")

    monkeypatch.setattr(embedding, "embed", offline)
    assert search.search_kb("SCF", db)[0]["title"] == "SCF"


def test_kb_missing_db_has_actionable_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="build-kb"):
        search.search_kb("SCF", tmp_path / "missing.db")


def test_search_main_emits_envelope(tmp_path, capsys):
    md = tmp_path / "manual.md"
    md.write_text("# ORCA 7\n## RIJCOSX\nRIJCOSX accelerates integrals.\n", encoding="utf-8")
    db = tmp_path / "kb.db"
    search.build_kb_from_markdown(md, db, with_embeddings=False)
    code = search.main(["search", "integrals", "--db", str(db)])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["schema"] == "agent_tools.envelope/v2"
    assert payload["status"] == "ok"
    assert payload["artifacts"]["count"] == 1


def test_search_main_build_and_error_envelopes(tmp_path, capsys):
    md = tmp_path / "manual.md"
    md.write_text("# ORCA\nSCF text\n", encoding="utf-8")
    db = tmp_path / "kb.db"
    assert search.main(["build-kb", str(md), "--db", str(db), "--skip-embeddings"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "ok"
    assert search.main(["search", "SCF", "--db", str(tmp_path / "missing.db")]) == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema"] == "agent_tools.envelope/v2"
    assert payload["status"] == "blocked" and payload["error_code"] == "ORCA_KB_ERROR"


def test_search_main_rejects_human_flag(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        search.main(["search", "SCF", "--human"])
    payload = json.loads(capsys.readouterr().out)
    assert exc.value.code == 2
    assert payload["error_code"] == "INVALID_CLI_ARGS"


def test_plugin_registration_and_discovery(monkeypatch):
    import dft_utils.protocol as protocol

    assert plugin.name == "orca_qc"
    assert plugin.display_name == "ORCA 7"
    assert plugin.compiler_module == "orca_qc.compiler"
    entry_point = EntryPoint(name="orca_qc", value="orca_qc.plugin:plugin", group="dft_tools.plugins")
    monkeypatch.setattr(protocol.metadata, "entry_points", lambda group: (entry_point,))
    discovered = protocol.discover(force=True)
    assert discovered["orca_qc"].cli_module == "orca_qc.search"


def test_pyproject_entrypoint_and_package_include():
    config = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())
    assert config["project"]["entry-points"]["dft_tools.plugins"]["orca_qc"] == "orca_qc.plugin:plugin"
    assert "orca_qc*" in config["tool"]["setuptools"]["packages"]["find"]["include"]


def test_unified_dft_dispatches_orca_qc_preflight_and_compile(tmp_path):
    write_input(tmp_path)
    root = Path(__file__).resolve().parents[1]
    for command in (
        ["orca_qc", "preflight", "--dir", str(tmp_path)],
        ["orca_qc", "compile", "--dir", str(tmp_path)],
    ):
        result = subprocess.run(
            [sys.executable, "-m", "dft_utils.cli", *command],
            cwd=root, capture_output=True, text=True, timeout=30,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        payload = json.loads(result.stdout)
        assert payload["schema"] == "agent_tools.envelope/v2"
        assert payload["status"] == "ok"
        if command[1] == "compile":
            assert payload["artifacts"]["preflight"]["ok"]
        else:
            assert payload["artifacts"]["ok"]


def test_unified_dft_capabilities_include_orca_qc():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-m", "dft_utils.cli", "capabilities", "--compact"],
        cwd=root, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    names = {command["name"] for command in json.loads(result.stdout)["commands"]}
    assert "orca_qc" in names


def test_single_line_maxcore_parse_compile_and_preflight(tmp_path):
    src = tmp_path / "seed"
    src.mkdir()
    (src / "orca.inp").write_text(
        "! PBE def2-SVP\n%maxcore 1500\n* xyz 0 1\nH 0 0 0\nH 0 0 0.74\n*\n",
        encoding="utf-8",
    )
    parsed = parser.parse_input(src / "orca.inp")
    assert parsed.blocks["maxcore"] == ["maxcore 1500"]
    ir = parser.decompile(src)
    dst = tmp_path / "out"
    text = compiler.compile(ir, dst, structure=parsed.atoms).read_text(encoding="utf-8")
    assert "%maxcore 1500" in text
    assert "%maxcore\n" not in text
    report = preflight.run_preflight(dst)
    assert report["ok"] and report["summary"]["maxcore_mb"] == 1500


def test_eprnmr_emitted_after_coords_and_preflight_catches_ordering(tmp_path):
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "orca.inp").write_text(
        "! B3LYP def2-SVP UKS def2/J RIJCOSX\n%maxcore 1000\n"
        "%eprnmr\n  Nuclei = all H {aiso, adip}\nend\n"
        "* xyz 0 2\nO 0 0 0\nH 0 0 0.97\n*\n",
        encoding="utf-8",
    )
    bad_report = preflight.run_preflight(bad)
    assert not bad_report["ok"]
    assert any("after" in e and "eprnmr" in e.lower() for e in bad_report["errors"])

    ir = parser.decompile(bad)
    atoms = parser.parse_input(bad / "orca.inp").atoms
    good = tmp_path / "good"
    text = compiler.compile(ir, good, structure=atoms).read_text(encoding="utf-8")
    assert text.index("* xyz") < text.index("%eprnmr")
    assert preflight.run_preflight(good)["ok"]
