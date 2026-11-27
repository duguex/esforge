"""Judge tests: states, fail-closed structure, bands, calibration, no aggregate score."""

from __future__ import annotations

import json

import pytest

from omx_tools.judge import judge_pair, build_questions
from omx_tools.judge.adapter import judge_questions
from omx_tools.judge.calibration import Calibration
from omx_tools.judge.client import Answer
from omx_tools.parsers.openmx import parse_dat
from omx_tools.parsers.vasp import parse_incar

INCAR = """SYSTEM = judge test
ENCUT = 350
NSW = 0
IBRION = -1
ISMEAR = 0
GGA = PS
ISPIN = 2
MAGMOM = 2*-3.0
LDAU = T
LDAUTYPE = 2
LDAUL = 2
LDAUU = 4.0
LDAUJ = 0.0
SIGMA = 0.2
EDIFF = 1.0E-05
"""

# The real converter's silent bugs: GGA=PS -> GGA-PBE, LDAU dropped,
# MAGMOM 2*-3.0 -> moments 0, SIGMA 0.2 eV -> constant 1500 K.
DAT_BUGGY = """System.Name        judge_test
DATA.PATH        /mnt/shared/DFT_DATA19
Species.Number        1
<Definition.of.Atomic.Species
    Si  Si8.0-s2p2d1  Si_PBE19
Definition.of.Atomic.Species>

Atoms.Number        2
Atoms.SpeciesAndCoordinates.Unit        Ang
<Atoms.SpeciesAndCoordinates
    1  Si  0.0  0.0  0.0  2.0  2.0
    2  Si  1.3575  1.3575  1.3575  2.0  2.0
Atoms.SpeciesAndCoordinates>

Atoms.UnitVectors.Unit        Ang
<Atoms.UnitVectors
    5.43  0.0  0.0
    0.0  5.43  0.0
    0.0  0.0  5.43
Atoms.UnitVectors>

scf.Kgrid        3 3 3
scf.maxIter        200
scf.ElectronicTemperature        1500
scf.energycutoff        175
scf.criterion        3.6749322e-07
scf.XcType        GGA-PBE
scf.SpinPolarization        On
"""

DAT_FIXED = DAT_BUGGY.replace(
    "scf.XcType        GGA-PBE",
    "scf.XcType        GGA-PBE",
).replace(
    "scf.ElectronicTemperature        1500",
    "scf.ElectronicTemperature        2321.4",
).replace(
    "scf.SpinPolarization        On",
    "scf.SpinPolarization        On\n"
    "scf.Hubbard.U     on\n"
    "scf.DFTU.Type     1\n"
    "<Hubbard.U.values\n"
    "Si  1s 0.0  2s 0.0  1p 0.0  2p 0.0  1d 4.0\n"
    "Hubbard.U.values>",
).replace(
    "    1  Si  0.0  0.0  0.0  2.0  2.0",
    "    1  Si  0.0  0.0  0.0  0.5  3.5",
).replace(
    "    2  Si  1.3575  1.3575  1.3575  2.0  2.0",
    "    2  Si  1.3575  1.3575  1.3575  0.5  3.5",
)


@pytest.fixture
def pair(tmp_path):
    incar = tmp_path / "INCAR"
    incar.write_text(INCAR)
    dat = tmp_path / "input.dat"
    dat.write_text(DAT_BUGGY)
    return incar, dat


def _questions(incar_path, dat_path):
    dat_text = dat_path.read_text()
    return build_questions(parse_incar(str(incar_path)), dat_text,
                           parse_dat(str(dat_path)))


def test_states_reference_all_four_silent_bugs(pair):
    incar, dat = pair
    qs = {q.name: q for q in _questions(incar, dat)}
    assert set(qs) == {"functional_preserved", "spin_preserved", "magmom_preserved",
                       "ldau_preserved", "sigma_equivalent", "ediff_preserved"}
    assert qs["functional_preserved"].reference is False  # PBEsol -> PBE
    assert qs["ldau_preserved"].reference is False       # dropped
    assert qs["magmom_preserved"].reference is False     # -3 -> 0
    assert qs["sigma_equivalent"].reference is False     # 2321 K -> 1500 K
    assert qs["ediff_preserved"].reference is True       # eV -> Ha is correct
    assert qs["spin_preserved"].reference is True
    assert all(not q.structural for q in qs.values())


def test_fixed_conversion_is_accepted_by_reference(pair, tmp_path):
    incar, _ = pair
    fixed = tmp_path / "fixed.dat"
    fixed.write_text(DAT_FIXED)
    qs = {q.name: q for q in _questions(incar, fixed)}
    # functional stays PBE (PBEsol has no OpenMX XcType) -> still a real mismatch
    assert qs["functional_preserved"].reference is False
    assert qs["ldau_preserved"].reference is True
    assert qs["magmom_preserved"].reference is True
    assert qs["sigma_equivalent"].reference is True


def test_missing_xctype_fails_closed_without_asking(pair, tmp_path):
    incar, _ = pair
    broken = tmp_path / "broken.dat"
    broken.write_text(DAT_BUGGY.replace("scf.XcType        GGA-PBE\n", ""))
    calls = []

    class Spy:
        model = "spy"

        def ask(self, state, rubric, question="q"):
            calls.append(question)
            return Answer(choice="out_of_tolerance", probabilities={
                "exact_match": 0.0, "within_tolerance": 0.0,
                "out_of_tolerance": 1.0, "insufficient_evidence": 0.0,
            }, latency_ms=1.0)

    qs = _questions(incar, broken)
    rows = judge_questions(qs, client=Spy(),
                           calibration=Calibration(model="spy"),
                           tau_hi=0.9, tau_lo=0.1)
    func = next(r for r in rows if r["question"] == "functional_preserved")
    assert func["disposition"] == "unresolved"
    assert func["structural_issues"]
    assert "p_equivalent_raw" not in func
    assert "functional_preserved" not in calls
    assert calls, "well-formed questions should still be asked"


class MockClient:
    model = "mock"

    def __init__(self, table):
        self.table = table

    def ask(self, state, rubric, question="q"):
        p = self.table[question]
        return Answer(choice="exact_match", probabilities={
            "exact_match": p, "within_tolerance": 0.0,
            "out_of_tolerance": 1 - p, "insufficient_evidence": 0.0,
        }, latency_ms=1.0)


def test_bands_reject_bugs_and_accept_controls(pair):
    incar, dat = pair
    qs = _questions(incar, dat)
    table = {q.name: (0.02 if q.reference is False else 0.98) for q in qs}
    rows = judge_questions(qs, client=MockClient(table),
                           calibration=Calibration(model="mock"),
                           tau_hi=0.9, tau_lo=0.1)
    by = {r["question"]: r["disposition"] for r in rows}
    assert by["functional_preserved"] == "reject"
    assert by["ldau_preserved"] == "reject"
    assert by["magmom_preserved"] == "reject"
    assert by["sigma_equivalent"] == "reject"
    assert by["ediff_preserved"] == "accept"


def test_middle_band_abstains_and_escalates(pair):
    incar, dat = pair
    qs = [q for q in _questions(incar, dat) if q.name == "sigma_equivalent"]
    rows = judge_questions(qs, client=MockClient({"sigma_equivalent": 0.5}),
                           calibration=Calibration(model="mock"),
                           tau_hi=0.9, tau_lo=0.1)
    assert rows[0]["disposition"] == "abstain"
    assert rows[0]["needs_slow_judge"] is True


def test_calibration_is_monotone_and_identity_when_fitted_identity():
    cal = Calibration(model="m", questions={"q": {"a": 1.0, "b": 0.0}})
    ps = [0.01, 0.1, 0.5, 0.9, 0.99]
    out = [cal.apply(p, "q") for p in ps]
    assert out == sorted(out)
    for p, c in zip(ps, out):
        assert abs(p - c) < 1e-6


def test_no_aggregate_probability_in_output(pair):
    incar, dat = pair
    rep = judge_pair(incar, dat)
    assert "score" not in rep
    assert "p_mean" not in json.dumps(rep)
    assert rep["summary"]["unjudged"] == 5  # everything but code-decided spin


def test_calibration_model_mismatch_is_refused(pair):
    incar, dat = pair
    qs = [q for q in _questions(incar, dat) if q.name == "sigma_equivalent"]
    with pytest.raises(ValueError, match="do not transfer"):
        judge_questions(qs, client=MockClient({"sigma_equivalent": 0.5}),
                        calibration=Calibration(model="another-model"))


def test_client_without_calibration_is_refused(pair):
    incar, dat = pair
    qs = [q for q in _questions(incar, dat) if q.name == "sigma_equivalent"]
    with pytest.raises(ValueError, match="calibration is required"):
        judge_questions(qs, client=MockClient({"sigma_equivalent": 0.5}),
                        calibration=None)


def test_malformed_hubbard_block_fails_closed(pair, tmp_path):
    incar, _ = pair
    broken = tmp_path / "broken_hubbard.dat"
    broken.write_text(DAT_BUGGY.replace(
        "scf.SpinPolarization        On",
        "scf.SpinPolarization        On\n"
        "scf.Hubbard.U     on\n"
        "scf.DFTU.Type     1\n"
        "<Hubbard.U.values\n"
        "Si  1d four\n"
        "Hubbard.U.values>",
    ))
    qs = {q.name: q for q in _questions(incar, broken)}
    ldau = qs["ldau_preserved"]
    assert not ldau.askable
    assert any("Hubbard" in issue for issue in ldau.structural)


def test_calibration_file_roundtrip(tmp_path):
    from omx_tools.judge.calibration import load

    path = tmp_path / "cal.json"
    path.write_text(json.dumps({
        "model": "m", "tau_hi": 0.9, "tau_lo": 0.1,
        "questions": {"q": {"a": 2.0, "b": 0.0}},
        "pooled": {"a": 1.0, "b": 0.0},
    }))
    cal = load(path)
    assert cal is not None
    assert cal.model == "m" and cal.tau_hi == 0.9 and cal.tau_lo == 0.1
    # a>0 sharpens around 0.5: 0.6 moves up, 0.4 moves down
    assert cal.apply(0.6, "q") > 0.6
    assert cal.apply(0.4, "q") < 0.4
    assert abs(cal.apply(0.5, "q") - 0.5) < 1e-9
    # unknown question falls back to the pooled identity
    assert abs(cal.apply(0.5, "other") - 0.5) < 1e-9
