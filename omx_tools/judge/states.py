"""Judge state builders — normalized facts for the System One adjudicator.

Division of labour (settled design): **code computes, model adjudicates.**

* This module normalizes each source/target pair into a *state*: same-unit
  values, canonical names, precomputed differences and tolerances.
* It never decides equivalence from a hidden table except to produce the
  ``reference`` value used for calibration; the production decision comes from
  the model's calibrated probability plus code-side fail-closed rules.
* Missing or unparsable facts are *structural* issues: the adapter must not
  ask the model about an incomplete state.

Keyword meanings are cited from the project's knowledge bases, not invented:

* VASP ``GGA`` and ``LDAUTYPE`` — vasp.at wiki via ``vasp-query``.
* OpenMX ``scf.XcType`` / ``scf.Hubbard.U`` / ``scf.DFTU.Type`` /
  ``scf.ElectronicTemperature`` / ``scf.criterion`` — ``openmx.db`` §11, §40.1.1,
  §8.2.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

ELEMENTS_PER_ORB = {0: "s", 1: "p", 2: "d", 3: "f"}

KB_EV_PER_K = 8.617333262e-5
HA_EV = 27.211386245988

# VASP GGA tag -> canonical functional name. Source: vasp.at/wiki/GGA
# (query with `vasp-query tag GGA`): PE/PBE = PBE; PS = PBEsol (revised PBE for
# solids); 91 = PW91; CA/PZ = Slater exchange + Perdew-Zunger Ceperley-Alder.
VASP_GGA_CANON = {
    "PE": "PBE",
    "PBE": "PBE",
    "PS": "PBEsol",
    "91": "PW91",
    "CA": "LDA-CA",
    "PZ": "LDA-CA",
}

# OpenMX scf.XcType -> canonical name. Source: openmx.db §11 (query with
# `omx-db search XcType`): "Currently, LDA, LSDA-CA, LSDA-PW, and GGA-PBE are
# available." LSDA-PW is the Perdew-Wang *local* functional (not PW91).
OMX_XC_CANON = {
    "GGA-PBE": "PBE",
    "LDA": "LDA-CA",
    "LSDA-CA": "LDA-CA",
    "LSDA-PW": "LDA-PW92",
}

# Adjudication tolerances (policy, not keyword semantics):
#   magmom 0.1 muB  — MAGMOM values are written with one decimal; a larger gap is
#                     a different initial moment.
#   sigma 10%       — SIGMA (eV) -> K is an exact conversion; the band absorbs
#                     .dat rounding only (the audited bug is ~35% off).
#   ediff 1%        — EDIFF (eV) -> Ha is exact; the band absorbs rounding.
#   ldau 0.1%       — U is copied in eV verbatim; the band absorbs float formatting.
TOLERANCES = {
    "magmom_abs_muB": 0.1,
    "sigma_rel": 0.10,
    "ediff_rel": 0.01,
    "ldau_rel": 1e-3,
}


@dataclass
class Question:
    """One adjudication question with its normalized state."""

    name: str
    rubric: str | None  # key into omx_tools.judge.rubrics.RUBRICS; None = code-decided
    state: dict[str, Any]
    reference: bool | None  # doc-derived reference verdict, for calibration
    structural: list[str] = field(default_factory=list)

    @property
    def askable(self) -> bool:
        return not self.structural


def parse_magmom_spec(raw: Any) -> list[float] | None:
    """Expand a VASP MAGMOM specification into per-atom moments."""
    if isinstance(raw, (int, float)):
        return [float(raw)]
    if isinstance(raw, list):
        out = []
        for v in raw:
            if isinstance(v, dict):
                if "moment" not in v:
                    return None
                out.append(float(v["moment"]))
            else:
                out.append(float(v))
        return out
    s = str(raw).strip()
    if "*" in s:
        n, v = s.split("*", 1)
        try:
            return [float(v)] * int(n)
        except ValueError:
            return None
    try:
        return [float(x) for x in s.split()]
    except ValueError:
        return None


def parse_updown_counts(dat_text: str) -> list[tuple[float, float]] | None:
    """Initial up/down electron counts per atom from the coordinate block.

    OpenMX ``<Atoms.SpeciesAndCoordinates`` (openmx.db §8.2): columns 6 and 7
    are the initial up- and down-spin electron counts. Returns None when the
    block is absent or a data line cannot be parsed.
    """
    m = re.search(
        r"<Atoms\.SpeciesAndCoordinates[^\n]*\n(.*?)\n?\s*Atoms\.SpeciesAndCoordinates>",
        dat_text, re.S)
    if not m:
        return None
    out: list[tuple[float, float]] = []
    for line in m.group(1).splitlines():
        line = line.split("#", 1)[0]
        f = line.split()
        if len(f) < 5:
            continue
        try:
            out.append((float(f[5]), float(f[6])))
        except (ValueError, IndexError):
            return None
    return out or None


def parse_hubbard_block(dat_text: str) -> dict[str, dict[str, float]] | None:
    """Parse the documented ``<Hubbard.U.values>`` block (openmx.db §40.1.1).

    Each species line is ``Element orb value orb value ...`` with U in eV, e.g.
    ``Ni 1s 0.0 ... 1d 5.0 2d 0.0 1f 0.0``. Returns None when absent;
    raises ValueError when present but malformed.
    """
    m = re.search(r"<Hubbard\.U\.values[^\n]*\n(.*?)\n?\s*Hubbard\.U\.values>",
                  dat_text, re.S)
    if not m:
        return None
    out: dict[str, dict[str, float]] = {}
    for line in m.group(1).splitlines():
        line = line.split("#", 1)[0]
        f = line.split()
        if len(f) < 3:
            continue
        species, vals = f[0], {}
        i = 1
        while i + 1 < len(f):
            orb, val = f[i], f[i + 1]
            if not re.fullmatch(r"\d*[spdf]", orb):
                raise ValueError(f"unexpected orbital token {orb!r} in Hubbard.U.values")
            vals[orb] = float(val)
            i += 2
        if vals:
            out[species] = vals
    if not out:
        raise ValueError("Hubbard.U.values block contains no species lines")
    return out


def dat_species(dat_text: str) -> list[str]:
    """Element labels in the order of the coordinate block."""
    m = re.search(
        r"<Atoms\.SpeciesAndCoordinates[^\n]*\n(.*?)\n?\s*Atoms\.SpeciesAndCoordinates>",
        dat_text, re.S)
    if not m:
        return []
    out = []
    for line in m.group(1).splitlines():
        f = line.split()
        if len(f) >= 5 and f[0].isdigit():
            out.append(f[1])
    return out


def _per_species_value(raw: Any, n: int, default: Any = None) -> list[Any] | None:
    """Expand a scalar-or-list INCAR tag to n per-species values."""
    if raw is None:
        return [default] * n if default is not None else None
    if isinstance(raw, list):
        if len(raw) == 1:
            return list(raw) * n
        if len(raw) == n:
            return list(raw)
        return None
    return [raw] * n


def _question_functional(incar: dict, dat_text: str, dat: dict) -> Question | None:
    gga = incar.get("GGA")
    if gga is None:
        return None
    xc_raw = dat.get("scf_xctype")
    issues: list[str] = []
    if xc_raw is None:
        issues.append("scf.XcType absent from converted file (no documented default)")
    src_canon = VASP_GGA_CANON.get(str(gga).upper())
    tgt_canon = OMX_XC_CANON.get(str(xc_raw).upper()) if xc_raw is not None else None
    # Keep the state to pair-specific facts. Enumerating the other functionals a
    # code supports (a "note" field) made the model read PBE vs PBE as a
    # mismatch in the 2026-11-27 bake-off; the canonical names are the evidence.
    state = {
        "parameter": "exchange-correlation functional",
        "source": {
            "key": "GGA", "raw_value": str(gga).upper(), "canonical": src_canon,
        },
        "target": {
            "key": "scf.XcType",
            "raw_value": None if xc_raw is None else str(xc_raw).upper(),
            "canonical": tgt_canon,
        },
        "comparison_precomputed": {"same_quantity": True, "both_identified": None},
    }
    reference = None
    if src_canon is not None and tgt_canon is not None:
        state["comparison_precomputed"]["both_identified"] = True
        reference = src_canon == tgt_canon
    elif not issues:
        state["comparison_precomputed"]["both_identified"] = False
    return Question("functional_preserved", "functional", state, reference, issues)


def _question_spin(incar: dict, dat_text: str, dat: dict) -> Question | None:
    """Spin polarization presence — crisp, decided by code, not the model.

    The converter omits ``scf.SpinPolarization`` for ISPIN=1. openmx.db §8.2 does
    not state a default, so absence is treated as Off (OpenMX's behaviour in
    every manual example) and the assumption is recorded in the state for the
    slow judge to verify.
    """
    ispin = incar.get("ISPIN")
    if ispin is None:
        return None
    sp = str(dat.get("scf_spinpolarization", "")).lower()
    want_on = int(ispin) == 2
    absent = not sp
    got_on = sp.startswith("on") and not absent
    state = {
        "parameter": "spin polarization",
        "source": {"key": "ISPIN", "value": int(ispin), "spin_polarized": want_on},
        "target": {"key": "scf.SpinPolarization",
                   "raw_value": sp or None, "spin_polarized": got_on,
                   "absent": absent,
                   "assumed_default": "Off (OpenMX behaviour; no default stated in "
                                      "openmx.db §8.2)" if absent else None},
        "comparison_precomputed": {"same_quantity": True},
    }
    return Question("spin_preserved", None, state, want_on == got_on, [])


def _question_magmom(incar: dict, dat_text: str, dat: dict) -> Question | None:
    raw = incar.get("MAGMOM")
    if raw is None:
        return None
    targets = parse_magmom_spec(raw)
    pairs = parse_updown_counts(dat_text)
    issues: list[str] = []
    if targets is None:
        issues.append("MAGMOM could not be parsed")
    if pairs is None:
        issues.append("Atoms.SpeciesAndCoordinates up/down counts unavailable")
    elif targets is not None and len(pairs) != len(targets):
        issues.append(
            f"atom-count mismatch: MAGMOM has {len(targets)} moments, "
            f"coordinate block has {len(pairs)} atoms")
    if issues:
        return Question("magmom_preserved", "magmom", {}, None, issues)
    moments = [u - d for u, d in pairs]
    maxd = max([abs(m - t) for m, t in zip(moments, targets)] + [0.0])
    tol = TOLERANCES["magmom_abs_muB"]
    state = {
        "parameter": "initial magnetic moments (muB; moment = up - down electron count)",
        "source": {"key": "MAGMOM", "raw_value": str(raw),
                   "per_atom_moments": targets, "unit": "muB"},
        "target": {"key": "Atoms.SpeciesAndCoordinates",
                   "per_atom_up_down_electrons": [list(p) for p in pairs],
                   "per_atom_moments": moments, "unit": "muB"},
        "comparison_precomputed": {"abs_diff_max": maxd, "tolerance_abs_muB": tol},
    }
    return Question("magmom_preserved", "magmom", state, maxd <= tol, [])


def _question_ldau(incar: dict, dat_text: str, dat: dict) -> Question | None:
    ldau = incar.get("LDAU")
    enabled = ldau is True or (isinstance(ldau, str) and ldau.upper() in ("T", "TRUE", ".TRUE."))
    if not enabled:
        return None
    issues: list[str] = []
    try:
        ldautype = int(incar.get("LDAUTYPE", 2))
    except (TypeError, ValueError):
        return Question("ldau_preserved", "ldau", {}, None, ["LDAUTYPE could not be parsed"])
    if ldautype != 2:
        # Only the documented Dudarev mapping is modelled: VASP LDAUTYPE=2 is
        # the Dudarev form, equivalent to OpenMX scf.DFTU.Type=1 with
        # effective U = LDAUU - LDAUJ (vasp.at/wiki/LDAUTYPE, openmx.db §40.1.1).
        return Question("ldau_preserved", "ldau", {}, None,
                        [f"LDAUTYPE={ldautype} has no documented OpenMX mapping in this judge"])

    # Per-species LDAUL/LDAUU/LDAUJ align with the POTCAR species order (the
    # order species first appear in the converted file), not with every atom.
    species = list(dict.fromkeys(dat_species(dat_text)))
    if not species:
        issues.append("atom species unavailable from converted file")
        return Question("ldau_preserved", "ldau", {}, None, issues)
    n = len(species)
    u_list = _per_species_value(incar.get("LDAUU"), n)
    j_list = _per_species_value(incar.get("LDAUJ"), n, default=0.0)
    l_list = _per_species_value(incar.get("LDAUL"), n)
    if u_list is None or l_list is None or j_list is None:
        issues.append("LDAUU/LDAUJ/LDAUL cannot be aligned with atom species")
        return Question("ldau_preserved", "ldau", {}, None, issues)

    try:
        hubbard = parse_hubbard_block(dat_text)
    except ValueError as exc:
        issues.append(f"Hubbard.U.values malformed: {exc}")
        hubbard = None
    # Documented defaults: scf.Hubbard.U off, scf.DFTU.Type 1 (openmx.db §40.1.1).
    hubbard_on = str(dat.get("scf_hubbard_u", "off")).lower() in ("true", "on", "1")
    try:
        dftu_type = int(dat.get("scf_dftu_type", 1))
    except (TypeError, ValueError):
        issues.append("scf.DFTU.Type unparsable")
        dftu_type = 1
    if hubbard_on and dftu_type != 1:
        issues.append(f"target uses scf.DFTU.Type={dftu_type}; only the Dudarev "
                      "form (Type=1) is modelled by this judge")

    source_species, target_species, rels = {}, {}, []
    for sp, u, j, l in zip(species, u_list, j_list, l_list):
        try:
            eff = float(u) - float(j)
            orb = ELEMENTS_PER_ORB[int(l)]
        except (TypeError, ValueError, KeyError):
            issues.append(f"LDAUU/LDAUJ/LDAUL unparsable for species {sp}")
            continue
        source_species[sp] = {"L": int(l), "orbital": orb, "U_eV": float(u),
                              "J_eV": float(j), "effective_U_eV": eff}
        # Normalize the target to the *same* shape: the U on the orbital the
        # source sets, plus its effective U. A raw block dump (all s/p/d zeros)
        # made the 27B read a correct conversion as a mismatch (2026-11-27).
        tgt = {"orbital": None, "U_eV": None, "effective_U_eV": None}
        if hubbard and sp in hubbard:
            candidates = sorted(k for k in hubbard[sp] if k.endswith(orb))
            if candidates:
                orb_key = candidates[0]
                tgt = {"orbital": orb_key, "U_eV": hubbard[sp][orb_key],
                       # Type=1 reads the given U as the effective U.
                       "effective_U_eV": hubbard[sp][orb_key]}
                if eff:
                    rels.append(abs(hubbard[sp][orb_key] - eff) / eff)
        target_species[sp] = tgt

    is_present = hubbard is not None and hubbard_on
    rel = max(rels) if rels else None
    tol = TOLERANCES["ldau_rel"]
    reference = (is_present and dftu_type == 1 and rel is not None and rel <= tol
                 and not issues)
    state = {
        "parameter": "DFT+U (Hubbard) correction",
        "source": {"key": "LDAU", "enabled": True, "ldautype": ldautype,
                   "ldautype_note": "VASP LDAUTYPE=2 is the Dudarev simplified form; "
                                    "effective U = LDAUU - LDAUJ.",
                   "per_species": source_species},
        "target": {"key": "scf.Hubbard.U", "present": is_present,
                   "scf_Hubbard_U": dat.get("scf_hubbard_u"),
                   "scf_DFTU_Type": dftu_type,
                   "per_species": target_species},
        "comparison_precomputed": {"same_quantity": True,
                                   "effective_U_rel_diff": rel,
                                   "tolerance_rel_threshold": tol},
    }
    return Question("ldau_preserved", "ldau", state, bool(reference), issues)


def _question_temperature(incar: dict, dat_text: str, dat: dict) -> Question | None:
    sigma = incar.get("SIGMA")
    if sigma is None:
        return None
    try:
        sig_ev = float(sigma)
    except (TypeError, ValueError):
        return Question("sigma_equivalent", "relative", {}, None,
                        ["SIGMA could not be parsed"])
    expected_k = sig_ev / KB_EV_PER_K
    t = dat.get("scf_electronictemperature")
    t_is_default = t is None
    t_k = 300.0 if t is None else float(t)  # openmx.db §8.2 default = 300 K
    rel = abs(t_k - expected_k) / expected_k
    tol = TOLERANCES["sigma_rel"]
    state = {
        "parameter": "smearing temperature scf.ElectronicTemperature",
        "source": {"key": "SIGMA", "value": sig_ev, "unit": "eV",
                   "normalized": {"value": expected_k, "unit": "K"}},
        "target": {"key": "scf.ElectronicTemperature", "value": t_k, "unit": "K",
                   "is_default": t_is_default,
                   "normalized": {"value": t_k, "unit": "K"}},
        "comparison_precomputed": {"rel_diff_to_target": rel,
                                   "tolerance_rel_threshold": tol},
    }
    return Question("sigma_equivalent", "relative", state, rel <= tol, [])


def _question_criterion(incar: dict, dat_text: str, dat: dict) -> Question | None:
    ediff = incar.get("EDIFF")
    if ediff is None:
        return None
    try:
        ed_ev = float(ediff)
    except (TypeError, ValueError):
        return Question("ediff_preserved", "relative", {}, None,
                        ["EDIFF could not be parsed"])
    expected_ha = ed_ev / HA_EV
    c = dat.get("scf_criterion")
    c_is_default = c is None
    c_ha = 1e-6 if c is None else float(c)  # openmx.db §8.2 default = 1e-6 Ha
    rel = abs(c_ha - expected_ha) / expected_ha
    tol = TOLERANCES["ediff_rel"]
    state = {
        "parameter": "scf.criterion (SCF convergence criterion)",
        "source": {"key": "EDIFF", "value": ed_ev, "unit": "eV",
                   "normalized": {"value": expected_ha, "unit": "Ha"}},
        "target": {"key": "scf.criterion", "value": c_ha, "unit": "Ha",
                   "is_default": c_is_default,
                   "normalized": {"value": c_ha, "unit": "Ha"}},
        "comparison_precomputed": {"rel_diff_to_target": rel,
                                   "tolerance_rel_threshold": tol},
    }
    return Question("ediff_preserved", "relative", state, rel <= tol, [])


_BUILDERS = (
    _question_functional,
    _question_spin,
    _question_magmom,
    _question_ldau,
    _question_temperature,
    _question_criterion,
)


def build_questions(incar: dict[str, Any], dat_text: str,
                    dat: dict[str, Any]) -> list[Question]:
    """Build all applicable adjudication questions for one INCAR/.dat pair.

    ``incar`` is a parsed INCAR dict, ``dat_text`` the raw .dat text, and
    ``dat`` its ``parse_dat`` result (scalar keywords only).
    """
    out: list[Question] = []
    for builder in _BUILDERS:
        q = builder(incar, dat_text, dat)
        if q is not None:
            out.append(q)
    return out
