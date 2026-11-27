"""System One judge for VASP -> OpenMX conversions.

Public surface:

* :func:`judge_pair` — adjudicate an INCAR/.dat pair, returning per-parameter
  dispositions (accept / reject / abstain / unresolved).
* :mod:`omx_tools.judge.states` — normalized-fact builders (code computes).
* :mod:`omx_tools.judge.rubrics` — rubric texts (the model adjudicates).
* :mod:`omx_tools.judge.client` — ``/v1/systemone`` HTTP client.
* :mod:`omx_tools.judge.calibration` — Platt constants and bands.

The judge is an instrument, not the verdict: probabilities allocate audit
budget; the code/engine gates keep final authority.
"""

from omx_tools.judge.adapter import judge_pair, judge_questions
from omx_tools.judge.states import Question, build_questions

__all__ = ["judge_pair", "judge_questions", "Question", "build_questions"]
