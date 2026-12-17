"""Counterfactual FN/FP regression tests across all three code preflights."""

from __future__ import annotations

from pathlib import Path

from omx_tools import preflight as omx_pf
from orca_qc import preflight as orca_pf
from vasp_guard import preflight as vasp_pf

OMX_BASE = """System.CurrrentDirectory ./
System.Name h2
DATA.PATH /mnt/shared/DFT_DATA19
Species.Number 1
<Definition.of.Atomic.Species
  H H6.0-s2p1 H_PBE19
Definition.of.Atomic.Species>
Atoms.Number 2
Atoms.SpeciesAndCoordinates.Unit Ang
<Atoms.SpeciesAndCoordinates
  1 H 0.0 0.0 0.0 0.5 0.5
  2 H 0.0 0.0 0.74 0.5 0.5
Atoms.SpeciesAndCoordinates>
Atoms.UnitVectors.Unit Ang
<Atoms.UnitVectors
  10.0 0.0 0.0
  0.0 10.0 0.0
  0.0 0.0 10.0
Atoms.UnitVectors>
scf.XcType GGA-PBE
scf.SpinPolarization off
scf.ElectronicTemperature 300.0
scf.energycutoff 150.0
scf.maxIter 30
scf.EigenvalueSolver cluster
scf.Kgrid 1 1 1
MD.Type nomd
"""

VASP_POSCAR = "Si\n1.0\n5.43 0 0\n0 5.43 0\n0 0 5.43\nSi\n2\nDirect\n0 0 0\n0.25 0.25 0.25\n"
VASP_KPOINTS = "K\n0\nGamma\n4 4 4\n0 0 0\n"
VASP_POTCAR = (
    "  PAW_PBE Si 05Jan2001\n   4.00000000000000\n"
    "   TITEL  = PAW_PBE Si 05Jan2001\n   ENMAX  =  245.345; ENMIN  =  184.009\n   End of Dataset\n"
)


def _write_case(tmp_path: Path, name: str, files: dict[str, str]) -> Path:
    d = tmp_path / name
    d.mkdir(parents=True, exist_ok=True)
    for fname, content in files.items():
        (d / fname).write_text(content, encoding="utf-8")
    return d


def test_orca_counterfactual_fp_fn(tmp_path: Path):
    good = {
        "b2plyp": "! B2PLYP def2-SVP def2/J def2-SVP/C RIJCOSX\n%maxcore 1000\n* xyz 0 1\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n*\n",
        "hfc_oh": "! B3LYP def2-SVP UKS def2/J RIJCOSX\n%maxcore 1000\n* xyz 0 2\nO 0 0 0\nH 0 0 0.97\n*\n%eprnmr\n  Nuclei = all O {aiso, adip}\nend\n",
    }
    bad = {
        "missing_auxc": "! B2PLYP def2-SVP\n%maxcore 1000\n* xyz 0 1\nH 0 0 0\nH 0 0 0.74\n*\n",
        "eprnmr_before_coords": "! B3LYP def2-SVP UKS def2/J RIJCOSX\n%maxcore 1000\n%eprnmr\n  Nuclei = all H {aiso}\nend\n* xyz 0 2\nO 0 0 0\nH 0 0 0.97\n*\n",
        "parity_mismatch": "! PBE def2-SVP\n%maxcore 1000\n* xyz 0 2\nH 0 0 0\nH 0 0 0.74\n*\n",
        "negative_maxcore": "! PBE def2-SVP\n%maxcore -100\n* xyz 0 1\nH 0 0 0\nH 0 0 0.74\n*\n",
    }
    for name, txt in good.items():
        assert orca_pf.run_preflight(_write_case(tmp_path, f"og_{name}", {"orca.inp": txt}))["ok"]
    for name, txt in bad.items():
        assert not orca_pf.run_preflight(_write_case(tmp_path, f"ob_{name}", {"orca.inp": txt}))["ok"]


def test_omx_counterfactual_fp_fn(tmp_path: Path):
    for mode in ("off", "on", "nc"):
        d = _write_case(tmp_path, f"mg_{mode}", {"openmx.dat": OMX_BASE.replace("off", mode)})
        assert omx_pf.run_preflight(d)["ok"]
    bad = {
        "missing_data_path": OMX_BASE.replace("DATA.PATH /mnt/shared/DFT_DATA19\n", ""),
        "species_mismatch": OMX_BASE.replace("Species.Number 1", "Species.Number 2"),
        "atoms_mismatch": OMX_BASE.replace("Atoms.Number 2", "Atoms.Number 5"),
        "unclosed_block": OMX_BASE.replace("Atoms.SpeciesAndCoordinates>", ""),
        "hubbard_no_values": OMX_BASE + "scf.Hubbard.U on\n",
        "bad_spin_value": OMX_BASE.replace("scf.SpinPolarization off", "scf.SpinPolarization banana"),
    }
    for name, txt in bad.items():
        assert not omx_pf.run_preflight(_write_case(tmp_path, f"mb_{name}", {"openmx.dat": txt}))["ok"]


def test_vasp_counterfactual_fp_fn(tmp_path: Path):
    def run(name: str, incar: str) -> dict:
        d = _write_case(tmp_path, name, {
            "POSCAR": VASP_POSCAR, "KPOINTS": VASP_KPOINTS, "POTCAR": VASP_POTCAR, "INCAR": incar,
        })
        return vasp_pf.run_preflight(d)

    assert run("vg_static", "ENCUT = 400\nISMEAR = 0\nSIGMA = 0.05\nEDIFF = 1E-5\n")["ok"]
    assert run("vg_spin", "ENCUT = 400\nISPIN = 2\nMAGMOM = 2*0.6\nISMEAR = 0\nSIGMA = 0.05\n")["ok"]

    assert not run("vb_magmom", "ENCUT = 400\nISPIN = 2\nMAGMOM = 5*1.0\nISMEAR = 0\nSIGMA = 0.05\n")["ok"]
    assert not run("vb_encut0", "ENCUT = 0\nISMEAR = 0\nSIGMA = 0.05\n")["ok"]
    assert not run("vb_ldau", "ENCUT = 400\nLDAU = .TRUE.\nLDAUTYPE = 2\nLDAUL = 2 2\nLDAUU = 4.0\nLDAUJ = 0.0\n")["ok"]
    assert not run("vb_ispin2_ncl", "ENCUT = 400\nLNONCOLLINEAR = .TRUE.\nISPIN = 2\n")["ok"]

    relax_rep = run("vw_ismear_m5_relax", "ENCUT = 400\nISMEAR = -5\nNSW = 50\nIBRION = 2\n")
    assert any(w.get("code") == "ISMEAR_TETRAHEDRON_WITH_RELAX" for w in relax_rep.get("warnings", []))
