"""Judge adapter — the only seam between the RSI loop and the decision model.

Rules this module enforces (settled design, do not relax):

1. **Code owns the veto.** An incomplete or unparsable state is ``unresolved``
   and is never sent to the model. Structural completeness is not a model
   question.
2. **Crisp presence questions are code-decided** (``rubric is None``).
3. **The model's probability is not a score.** It selects a disposition band
   (accept / reject / abstain) and allocates slow-judge budget. The adapter
   never averages probabilities into a fitness value.
4. **Abstain escalates, it does not guess.** ``abstain`` and ``unresolved``
   rows carry ``needs_slow_judge = True``; the slow judge (engine echo, physics
   gates, manual citations) is the authority.
5. **Every decision is auditable.** Rows keep the normalized state, the raw and
   calibrated probability, and the model name, so accepted samples can be
   re-audited and calibration drift can be detected.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from omx_tools.judge import calibration as calib_mod
from omx_tools.judge.client import SystemOneClient, SystemOneError
from omx_tools.judge.states import Question, build_questions


def _parse_incar(path: Path) -> dict[str, Any]:
    from omx_tools.parsers.vasp import parse_incar
    return parse_incar(str(path))


def _disposition(p_cal: float, tau_hi: float, tau_lo: float) -> str:
    if p_cal >= tau_hi:
        return "accept"
    if p_cal <= tau_lo:
        return "reject"
    return "abstain"


def judge_questions(
    questions: list[Question],
    client: SystemOneClient | None = None,
    calibration: calib_mod.Calibration | None = None,
    tau_hi: float | None = None,
    tau_lo: float | None = None,
) -> list[dict[str, Any]]:
    """Adjudicate already-built questions. Split out so tests can use a mock client."""
    hi = tau_hi if tau_hi is not None else (
        calibration.tau_hi if calibration else 0.95)
    lo = tau_lo if tau_lo is not None else (
        calibration.tau_lo if calibration else 0.05)
    if calibration is None and client is not None:
        raise ValueError(
            "a calibration is required to turn model probabilities into dispositions")
    if (client is not None and calibration is not None
            and calibration.model
            and getattr(client, "model", None) != calibration.model):
        raise ValueError(
            f"calibration was fitted for model {calibration.model!r}, "
            f"client is {getattr(client, 'model', None)!r}; Platt constants do not transfer")

    rows: list[dict[str, Any]] = []
    for q in questions:
        row: dict[str, Any] = {
            "question": q.name,
            "rubric": q.rubric,
            "structural_issues": q.structural,
            "reference": q.reference,
            "state": q.state,
        }
        if not q.askable:
            row.update(disposition="unresolved", needs_slow_judge=True,
                       reason="structural: " + "; ".join(q.structural))
            rows.append(row)
            continue
        if q.rubric is None:
            if q.reference is None:
                row.update(disposition="unresolved", needs_slow_judge=True,
                           reason="code-decided question has no reference verdict")
            else:
                row.update(disposition="accept" if q.reference else "reject",
                           needs_slow_judge=False,
                           reason="code-decided presence question")
            rows.append(row)
            continue
        if client is None:
            row.update(disposition="unjudged", needs_slow_judge=False,
                       reason="no judge client configured (states only)")
            rows.append(row)
            continue
        try:
            answer = client.ask(q.state, q.rubric, question=q.name)
        except SystemOneError as exc:
            row.update(disposition="unresolved", needs_slow_judge=True,
                       reason=f"judge unavailable: {exc}")
            rows.append(row)
            continue
        p_raw = answer.p_equivalent
        p_cal = calibration.apply(p_raw, q.name) if calibration else p_raw
        disposition = _disposition(p_cal, hi, lo)
        # Canary: the model's argmax class disagreeing with the probability band
        # is an audit signal even when the band is decisive.
        choice_equivalent = answer.choice in ("exact_match", "within_tolerance")
        inconsistent = (disposition == "accept" and not choice_equivalent) or \
                       (disposition == "reject" and choice_equivalent)
        row.update(
            choice=answer.choice,
            probabilities=answer.probabilities,
            p_equivalent_raw=round(p_raw, 6),
            p_equivalent_calibrated=round(p_cal, 6),
            latency_ms=round(answer.latency_ms, 1),
            disposition=disposition,
            inconsistent=inconsistent,
            needs_slow_judge=(disposition == "abstain" or inconsistent),
        )
        rows.append(row)
    return rows


def judge_pair(
    incar_path: str | Path,
    dat_path: str | Path,
    client: SystemOneClient | None = None,
    calibration: calib_mod.Calibration | None = None,
    tau_hi: float | None = None,
    tau_lo: float | None = None,
) -> dict[str, Any]:
    """Judge an INCAR -> OpenMX .dat conversion and return dispositions per parameter."""
    from omx_tools.parsers.openmx import parse_dat

    incar_path, dat_path = Path(incar_path), Path(dat_path)
    incar = _parse_incar(incar_path)
    dat_text = dat_path.read_text(encoding="utf-8", errors="replace")
    dat = parse_dat(str(dat_path))
    questions = build_questions(incar, dat_text, dat)
    rows = judge_questions(questions, client=client, calibration=calibration,
                           tau_hi=tau_hi, tau_lo=tau_lo)
    summary = {"accept": 0, "reject": 0, "abstain": 0, "unresolved": 0, "unjudged": 0}
    for r in rows:
        summary[r["disposition"]] += 1
    return {
        "incar": str(incar_path),
        "dat": str(dat_path),
        "model": getattr(client, "model", None),
        "calibrated": calibration is not None,
        "tau_hi": tau_hi if tau_hi is not None else (
            calibration.tau_hi if calibration else None),
        "tau_lo": tau_lo if tau_lo is not None else (
            calibration.tau_lo if calibration else None),
        "questions": rows,
        "summary": summary,
        # NOTE: no aggregate probability. Dispositions are the output; the
        # probability is audit metadata and must not become a fitness score.
    }
