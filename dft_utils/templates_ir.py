"""Shared code-neutral CalcIR starter templates compiled by target code adapters.

Adding a new code adapter never requires duplicating per-code template packs:
each template describes physical intent once, and ``render_template(code, kind)``
routes it through the target code's compiler.
"""

from __future__ import annotations

from typing import Any

from dft_utils.ir import CalcIR, PhysicsSpec, SpinSpec

TEMPLATE_KINDS: tuple[str, ...] = (
    "static",
    "molecule_pbe",
    "dftu_collinear",
    "double_hybrid",
    "nevpt2",
    "uks_hfc",
)

# Minimal physically sane placeholder atoms for starter templates
_H2_ATOMS = [("H", 0.0, 0.0, 0.0), ("H", 0.0, 0.0, 0.74)]
_H2O_ATOMS = [
    ("O", 0.0, 0.0, 0.1173),
    ("H", 0.0, 0.7572, -0.4692),
    ("H", 0.0, -0.7572, -0.4692),
]
_OH_ATOMS = [("O", 0.0, 0.0, 0.0), ("H", 0.0, 0.0, 0.97)]


def _build_omx_template(kind: str) -> str:
    if kind in ("static", "molecule_pbe"):
        return """System.CurrrentDirectory         ./
System.Name                      h2
DATA.PATH                        /mnt/shared/DFT_DATA19
level.of.stdout                  1
level.of.fileout                 0

Species.Number                   1
<Definition.of.Atomic.Species
  H   H6.0-s2p1     H_PBE19
Definition.of.Atomic.Species>

Atoms.Number                     2
Atoms.SpeciesAndCoordinates.Unit Ang
<Atoms.SpeciesAndCoordinates
  1  H  0.00000  0.00000  0.00000  0.5  0.5
  2  H  0.00000  0.00000  0.74000  0.5  0.5
Atoms.SpeciesAndCoordinates>

Atoms.UnitVectors.Unit           Ang
<Atoms.UnitVectors
  10.0  0.0  0.0
   0.0 10.0  0.0
   0.0  0.0 10.0
Atoms.UnitVectors>

scf.XcType                       GGA-PBE
scf.SpinPolarization             off
scf.ElectronicTemperature        300.0
scf.energycutoff                 150.0
scf.maxIter                      30
scf.EigenvalueSolver             cluster
scf.Kgrid                        1 1 1
scf.Mixing.Type                  rmm-diisk
scf.criterion                    1.0e-6
MD.Type                          nomd
"""
    if kind == "dftu_collinear":
        return """System.CurrrentDirectory         ./
System.Name                      feo
DATA.PATH                        /mnt/shared/DFT_DATA19
level.of.stdout                  1
level.of.fileout                 0

Species.Number                   2
<Definition.of.Atomic.Species
  Fe  Fe6.0H-s3p2d1   Fe_PBE19H
  O   O6.0-s2p2d1     O_PBE19
Definition.of.Atomic.Species>

Atoms.Number                     2
Atoms.SpeciesAndCoordinates.Unit Ang
<Atoms.SpeciesAndCoordinates
  1  Fe  0.00000  0.00000  0.00000  10.0  6.0
  2  O   0.00000  0.00000  2.15000  3.0  3.0
Atoms.SpeciesAndCoordinates>

Atoms.UnitVectors.Unit           Ang
<Atoms.UnitVectors
  10.0  0.0  0.0
   0.0 10.0  0.0
   0.0  0.0 10.0
Atoms.UnitVectors>

scf.XcType                       GGA-PBE
scf.SpinPolarization             on
scf.ElectronicTemperature        300.0
scf.energycutoff                 200.0
scf.maxIter                      100
scf.EigenvalueSolver             band
scf.Kgrid                        1 1 1
scf.Mixing.Type                  rmm-diisk
scf.criterion                    1.0e-6
scf.Hubbard.U                    on
scf.DFTU.Type                    1
<Hubbard.U.values
  Fe  1s 0.0  2s 0.0  3s 0.0  1p 0.0  2p 0.0  1d 4.0
  O   1s 0.0  2s 0.0  1p 0.0  2p 0.0  1d 0.0
Hubbard.U.values>
MD.Type                          nomd
"""
    raise ValueError(f"OpenMX template {kind!r} not available; choose static, molecule_pbe, or dftu_collinear")


def _build_orca_template(kind: str) -> str:
    import tempfile
    from pathlib import Path
    from orca_qc import compiler as orca_compiler

    if kind == "static" or kind == "molecule_pbe":
        ir = CalcIR(task="static", physics=PhysicsSpec(xc="pbe", charge_q=0, spin=SpinSpec(mode="off")))
        atoms = _H2_ATOMS
    elif kind == "double_hybrid":
        ir = CalcIR(
            task="static",
            physics=PhysicsSpec(xc="b2plyp", charge_q=0, spin=SpinSpec(mode="off")),
            code_native={"orca_qc": {"basis": "def2-SVP", "simple": ["def2/J", "def2-SVP/C", "RIJCOSX"]}},
        )
        atoms = _H2O_ATOMS
    elif kind == "nevpt2":
        ir = CalcIR(
            task="static",
            physics=PhysicsSpec(xc="nevpt2", charge_q=0, spin=SpinSpec(mode="off")),
            code_native={"orca_qc": {"basis": "def2-SVP", "blocks": {"casscf": ["nel 4", "norb 4", "mult 1"]}}},
        )
        atoms = _H2O_ATOMS
    elif kind == "uks_hfc":
        ir = CalcIR(
            task="static",
            physics=PhysicsSpec(xc="b3lyp", charge_q=0, spin=SpinSpec(mode="collinear", nupdown=0.5)),
            code_native={
                "orca_qc": {
                    "basis": "def2-SVP",
                    "simple": ["UKS", "def2/J", "RIJCOSX"],
                    "blocks": {"eprnmr": ["Nuclei = all O {aiso, adip}", "Nuclei = all H {aiso, adip}"]},
                }
            },
        )
        atoms = _OH_ATOMS
    else:
        raise ValueError(f"ORCA template {kind!r} not available; choose static, double_hybrid, nevpt2, or uks_hfc")

    with tempfile.TemporaryDirectory() as tmp:
        path = orca_compiler.compile(ir, Path(tmp), structure=atoms, maxcore_mb=1000)
        return path.read_text(encoding="utf-8")


def _build_vasp_template(kind: str) -> str:
    if kind in ("static", "molecule_pbe"):
        return "ENCUT = 400\nISMEAR = 0\nSIGMA = 0.05\nEDIFF = 1E-5\nNSW = 0\nIBRION = -1\n"
    if kind == "dftu_collinear":
        return (
            "ENCUT = 520\nISPIN = 2\nISMEAR = 0\nSIGMA = 0.05\nEDIFF = 1E-5\n"
            "LDAU = .TRUE.\nLDAUTYPE = 2\nLDAUL = 2 -1\nLDAUU = 4.0 0.0\nLDAUJ = 0.0 0.0\n"
        )
    raise ValueError(f"VASP template {kind!r} not available; choose static or dftu_collinear")


def render_template(code: str, kind: str = "static") -> dict[str, Any]:
    """Return a ready-to-adapt, preflight-valid starter input for ``code``."""
    key = code.strip().lower()
    if key == "openmx":
        key = "omx"
    k = kind.strip().lower()
    if key == "omx":
        return {"code": "omx", "kind": k, "filename": "openmx.dat", "content": _build_omx_template(k)}
    if key == "orca_qc":
        return {"code": "orca_qc", "kind": k, "filename": "orca.inp", "content": _build_orca_template(k)}
    if key == "vasp":
        return {"code": "vasp", "kind": k, "filename": "INCAR", "content": _build_vasp_template(k)}
    raise ValueError(f"Unsupported --code {code!r}; choose vasp, omx, or orca_qc")
