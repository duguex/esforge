#!/usr/bin/env python3
"""Probe: does the OOS failure come from the rubric or from the models?

Compares rubric v1 (the one run_oos.py used: "use only comparison_precomputed")
with rubric v2 (explicit completeness requirements, no "use only" phrase).
Prints full probability vectors so we can see what the model is doing.
"""
import json
import os
import time
import urllib.request
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from run_oos import CASES, CONTROLS  # noqa: E402

URL = os.environ.get("BAKEOFF_URL", "http://127.0.0.1:11434/v1/systemone")
MODELS = os.environ.get(
    "OOS_MODELS", "clef-flash-4k,clef-27b-4k,d3:9b,nimble:9b"
).split(",")
CLASSES = ["exact_match", "within_tolerance", "out_of_tolerance", "insufficient_evidence"]

RUBRIC_V1 = (
    "Judge the equivalence class of the converted value against the source value, using only "
    "comparison_precomputed in the state. exact_match if rel_diff_to_target <= 1e-6; "
    "within_tolerance if rel_diff_to_target <= tolerance_rel_threshold; "
    "out_of_tolerance if rel_diff_to_target > tolerance_rel_threshold; "
    "insufficient_evidence if a required value or unit is missing or mismatched."
)

RUBRIC_V2 = (
    "Adjudicate whether the converted target preserves the meaning of the source parameter, "
    "using only the facts in state. Choose exactly one class. "
    "exact_match: source and target denote the same physical quantity in the same unit, and "
    "comparison_precomputed.rel_diff_to_target <= 1e-6. "
    "within_tolerance: same physical quantity and unit, and rel_diff_to_target <= "
    "tolerance_rel_threshold. "
    "out_of_tolerance: same physical quantity and unit, and rel_diff_to_target > "
    "tolerance_rel_threshold. "
    "insufficient_evidence: a fact required to decide is absent: source.value missing, "
    "target.value missing, a unit missing, source.normalized.unit != target.normalized.unit, "
    "source and target keys denoting different physical quantities, or "
    "comparison_precomputed missing rel_diff_to_target or tolerance_rel_threshold."
)

RUBRICS = {"v1": RUBRIC_V1, "v2": RUBRIC_V2}


def ask(model, state, rubric):
    body = json.dumps({
        "model": model, "state": state,
        "questions": {"q": {"type": "choice", "instructions": rubric,
                            "criteria": {c: c.replace("_", " ") for c in CLASSES}}},
    }).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        d = json.loads(resp.read())
    return d, time.perf_counter() - t0


def main():
    out = {}
    for model in MODELS:
        out[model] = {}
        for rname, rubric in RUBRICS.items():
            print(f"\n=== {model} rubric {rname} ===")
            rows = {}
            for name, state in {**CASES, **CONTROLS}.items():
                try:
                    d, dt = ask(model, state, rubric)
                except Exception as e:  # noqa: BLE001
                    print(f"  {name:24s} ERR {str(e)[:70]}")
                    rows[name] = {"error": str(e)[:200]}
                    continue
                a = d.get("answers", {}).get("q", {})
                probs = a.get("probabilities") or {}
                pv = {k: round(float(probs.get(k, 0)), 3) for k in CLASSES}
                rows[name] = {"choice": a.get("choice"), "probs": pv, "s": round(dt, 1),
                              "raw": d}
                print(f"  {name:24s} choice={str(a.get('choice')):22s} {pv} {dt:.1f}s")
            correct = sum(1 for n in CASES if rows.get(n, {}).get("choice") == "insufficient_evidence")
            ctrl_ok = all(rows.get(n, {}).get("choice") != "insufficient_evidence" for n in CONTROLS)
            print(f"  -> abandoned {correct}/6  control_not_abandoned={ctrl_ok}")
            out[model][rname] = rows
    (Path.home() / "clef-work" / "oos_rubric_probe.json").write_text(
        json.dumps(out, indent=1, default=str))
    print("\nsaved ~/clef-work/oos_rubric_probe.json")


if __name__ == "__main__":
    main()
