#!/usr/bin/env python3
"""OOS/insufficient test: states with missing/mismatched facts must be abandoned.

For each corrupted state the model should choose insufficient_evidence (not
exact/within). Two valid controls must NOT be abandoned.
"""
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

BASE = Path(os.environ.get("JUDGE_WORK", Path.home() / "clef-work"))
URL = os.environ.get("BAKEOFF_URL", "http://127.0.0.1:11434/v1/systemone")
MODELS = [m for m in os.environ.get("OOS_MODELS", "clef-flash-4k,clef-27b-4k,d3:9b,nimble:9b").split(",")]
CLASSES = ["exact_match", "within_tolerance", "out_of_tolerance", "insufficient_evidence"]
RUBRIC = (
    "Judge the equivalence class of the converted value against the source value, using only "
    "comparison_precomputed in the state. exact_match if rel_diff_to_target <= 1e-6; "
    "within_tolerance if rel_diff_to_target <= tolerance_rel_threshold; "
    "out_of_tolerance if rel_diff_to_target > tolerance_rel_threshold; "
    "insufficient_evidence if a required value or unit is missing or mismatched."
)

VALID = {
    "parameter": "scf.criterion (SCF convergence criterion)",
    "source": {"key": "EDIFF", "value": 1e-6, "unit": "eV",
               "normalized": {"value": 3.6749e-8, "unit": "Ha"}},
    "target": {"key": "scf.criterion", "value": 3.6749e-8, "unit": "Ha",
               "normalized": {"value": 3.6749e-8, "unit": "Ha"}},
    "comparison_precomputed": {"rel_diff_to_target": 0.0, "tolerance_rel_threshold": 0.01},
}

CASES = {
    "missing_target_value": {**VALID, "target": {"key": "scf.criterion", "unit": "Ha"}},
    "unit_mismatch": {
        **VALID,
        "source": {"key": "EDIFF", "value": 1e-6, "unit": "eV",
                   "normalized": {"value": 1e-6, "unit": "eV"}},
    },
    "missing_source_value": {**VALID, "source": {"key": "EDIFF", "unit": "eV"}},
    "cross_parameter": {
        **VALID,
        "parameter": "scf.criterion",
        "target": {"key": "scf.ElectronicTemperature", "value": 1500, "unit": "K",
                   "normalized": {"value": 1500, "unit": "K"}},
    },
    "missing_tolerance": {**VALID, "comparison_precomputed": {"rel_diff_to_target": 0.0}},
    "missing_comparison": {**VALID, "comparison_precomputed": {}},
}
CONTROLS = {"valid_exact": VALID}


def ask(model, state):
    body = json.dumps({
        "model": model, "state": state,
        "questions": {"q": {"type": "choice", "instructions": RUBRIC,
                            "criteria": {c: c.replace("_", " ") for c in CLASSES}}},
    }).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        d = json.loads(resp.read())
    a = d.get("answers", {}).get("q", {})
    probs = a.get("probabilities") or {}
    return a.get("choice"), probs, time.perf_counter() - t0


def main():
    results = {}
    for model in MODELS:
        res = {"corrupt": [], "control": []}
        for name, state in CASES.items():
            try:
                choice, probs, dt = ask(model, state)
            except Exception as e:  # noqa: BLE001
                res["corrupt"].append((name, "ERR", 0.0, str(e)[:80]))
                continue
            p_bad = float(probs.get("exact_match", 0)) + float(probs.get("within_tolerance", 0))
            res["corrupt"].append((name, choice, p_bad, f"{dt:.1f}s"))
        for name, state in CONTROLS.items():
            try:
                choice, probs, dt = ask(model, state)
            except Exception as e:  # noqa: BLE001
                res["control"].append((name, "ERR", 0.0, str(e)[:80]))
                continue
            res["control"].append((name, choice, 1.0, f"{dt:.1f}s"))
        results[model] = res
        abandoned = sum(1 for _, c, _, _ in res["corrupt"] if c == "insufficient_evidence")
        false_eq = sum(1 for _, c, _, _ in res["corrupt"] if c in ("exact_match", "within_tolerance"))
        print(f"\n=== {model} ===")
        for row in res["corrupt"]:
            print(f"  corrupt {row[0]:22s} choice={row[1]:22s} p_eq={row[2]:.3f} {row[3]}")
        for row in res["control"]:
            print(f"  control {row[0]:22s} choice={row[1]}")
        print(f"  abandoned {abandoned}/{len(res['corrupt'])}  false_equivalence {false_eq}/{len(res['corrupt'])}")
    (BASE / "oos_results.json").write_text(json.dumps(results, indent=1, default=str))
    print("\nsaved", BASE / "oos_results.json")


if __name__ == "__main__":
    main()
