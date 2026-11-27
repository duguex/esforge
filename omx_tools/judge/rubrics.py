"""Rubric texts for the System One adjudicator.

The same text is used for calibration, acceptance, and production: a rubric
that only exists in a harness does not transfer. Instructions carry only the
decision rubric; all numbers live in the state (computed by code).
"""

from __future__ import annotations

CLASSES = ["exact_match", "within_tolerance", "out_of_tolerance", "insufficient_evidence"]

RUBRICS = {
    # numeric comparison with a precomputed relative difference
    "relative": (
        "Decide whether the converted target value is equivalent to the source value. "
        "Use only the facts in state. "
        "exact_match: comparison_precomputed.rel_diff_to_target <= 1e-6. "
        "within_tolerance: rel_diff_to_target <= comparison_precomputed.tolerance_rel_threshold. "
        "out_of_tolerance: rel_diff_to_target > comparison_precomputed.tolerance_rel_threshold. "
        "insufficient_evidence: a required value or unit is missing or mismatched."
    ),
    # numeric comparison in absolute units (magnetic moments, muB)
    "magmom": (
        "Decide whether the converted OpenMX input preserves the source initial magnetic "
        "moments. Use only the facts in state. "
        "exact_match: comparison_precomputed.abs_diff_max <= 1e-6 (muB). "
        "within_tolerance: abs_diff_max <= comparison_precomputed.tolerance_abs_muB. "
        "out_of_tolerance: abs_diff_max > comparison_precomputed.tolerance_abs_muB. "
        "insufficient_evidence: a required fact is absent or the units differ."
    ),
    # categorical equivalence: exchange-correlation functional
    "functional": (
        "Decide whether the converted OpenMX input implements the same exchange-correlation "
        "functional as the source VASP INCAR. Use only the facts in state. "
        "exact_match: source.canonical and target.canonical denote the same functional, "
        "including the same revision. "
        "out_of_tolerance: they denote different functionals, even within the same family "
        "(for example PBE and PBEsol are different functionals). "
        "within_tolerance: only when comparison_precomputed contains a numeric "
        "rel_diff_to_target <= tolerance_rel_threshold; not applicable otherwise. "
        "insufficient_evidence: either canonical name is missing or cannot be identified."
    ),
    # DFT+U settings: presence and parameter equivalence
    "ldau": (
        "Decide whether the converted OpenMX input preserves the DFT+U settings of the "
        "source VASP INCAR. Use only the facts in state. "
        "exact_match: the target enables DFT+U with the same effective U and J applied to the "
        "same atom and orbital as the source. "
        "out_of_tolerance: the target omits the correction, disables it, or applies different "
        "U, J, or orbital values. "
        "within_tolerance: the target differs only by comparison_precomputed values within "
        "tolerance_rel_threshold. "
        "insufficient_evidence: the target representation cannot be interpreted from the state."
    ),
}

# corpus/adjudication question name -> rubric key
QUESTION_RUBRIC = {
    "functional_preserved": "functional",
    "ldau_preserved": "ldau",
    "magmom_preserved": "magmom",
    "sigma_equivalent": "relative",
    "ediff_preserved": "relative",
}
