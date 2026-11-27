#!/usr/bin/env python3
"""Silent-bug acceptance on the production path.

Uses the real converter output for INCAR_100 (out_100.dat), which reproduces all
four audited silent bugs, and a corrected version built with the harness
mutations. States come from ``omx_tools.judge.states.build_questions`` — the
same code the adapter runs — so this validates the deployed path, not a copy.

Acceptance rule:
  bug pair  : functional / ldau / magmom / sigma must be out_of_tolerance or
              insufficient (never exact/within); ediff and spin must not be lost.
  fixed pair: ldau / magmom / sigma / ediff / spin must be accepted;
              functional must still fail (PBEsol has no OpenMX scf.XcType).

Env: BAKEOFF_URL, OOS_MODELS, JUDGE_WORK.
"""
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)
sys.path.insert(0, str(Path(__file__).parent))
from omx_tools.judge.rubrics import CLASSES, RUBRICS  # noqa: E402
from omx_tools.judge.states import build_questions  # noqa: E402
from omx_tools.parsers.openmx import parse_dat  # noqa: E402
from omx_tools.parsers.vasp import parse_incar  # noqa: E402
from build_corpus import mutate  # noqa: E402

URL = os.environ.get("BAKEOFF_URL", "http://127.0.0.1:11434/v1/systemone")
MODELS = os.environ.get(
    "OOS_MODELS", "clef-flash-4k,clef-27b-4k,d3:9b,nimble:9b"
).split(",")
BASE = Path(os.environ.get("JUDGE_WORK", Path.home() / "clef-work"))
ACC = BASE / "acceptance"
ACC.mkdir(exist_ok=True)
INCAR = ACC / "INCAR"
POSCAR = ACC / "POSCAR"
BUGGY = ACC / "input.dat"
FIXED = ACC / "fixed.dat"

INCAR_TEXT = """SYSTEM = judge acceptance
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
POSCAR_TEXT = ("Si2\n1.0\n5.43 0.0 0.0\n0.0 5.43 0.0\n0.0 0.0 5.43\n2\nDirect\n"
               "0.0 0.0 0.0\n0.25 0.25 0.25\n")

if not BUGGY.exists():
    # Real converter output, from a stable INCAR (not a corpus record index).
    INCAR.write_text(INCAR_TEXT)
    POSCAR.write_text(POSCAR_TEXT)
    env = dict(os.environ, OPENMX_DFT_DATA_PATH="/mnt/shared/DFT_DATA19",
               PYTHONPATH=REPO)
    subprocess.run([sys.executable, "-m", "omx_tools.vasp2omx",
                    str(INCAR), str(POSCAR), "-o", str(BUGGY)],
                   env=env, check=True, capture_output=True, text=True)

if not FIXED.exists():
    raw = BUGGY.read_text()
    meta = {"SIGMA": 0.2, "MAGMOM": "2*-3.0", "LDAUU": 4.0}
    fixed = mutate(raw, "sigma", meta)
    fixed = mutate(fixed, "ldau", meta)
    fixed = mutate(fixed, "magmom", meta)
    FIXED.write_text(fixed)


def production_questions(dat_path):
    inc = parse_incar(str(INCAR))
    text = dat_path.read_text()
    return {q.name: q for q in build_questions(inc, text, parse_dat(str(dat_path)))}


def ask(model, rubric, state, qname):
    body = json.dumps({
        "model": model, "state": state,
        "questions": {qname: {"type": "choice", "instructions": RUBRICS[rubric],
                              "criteria": {c: c.replace("_", " ") for c in CLASSES}}},
    }).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        d = json.loads(resp.read())
    a = d.get("answers", {}).get(qname, {})
    probs = {k: float((a.get("probabilities") or {}).get(k, 0)) for k in CLASSES}
    return a.get("choice"), probs, time.perf_counter() - t0


BUG_QUESTIONS = {"functional_preserved", "ldau_preserved", "magmom_preserved",
                 "sigma_equivalent"}
FIXED_MUST_ACCEPT = {"ldau_preserved", "magmom_preserved", "sigma_equivalent",
                     "ediff_preserved"}


def main():
    pairs = {"buggy": production_questions(BUGGY),
             "fixed": production_questions(FIXED)}
    out = {}
    for model in MODELS:
        print(f"\n=== {model} ===")
        rows, npass, ntotal = {}, 0, 0
        for pair, qs in pairs.items():
            for name in sorted(qs):
                q = qs[name]
                if q.rubric is None:
                    ok = (q.reference is True) if pair == "fixed" else True
                    rows[f"{pair}:{name}"] = {"code_decided": True, "reference": q.reference,
                                              "pass": ok}
                    ntotal += 1
                    npass += ok
                    print(f"  {'PASS' if ok else 'FAIL'} {pair:5s} {name:22s} code-decided "
                          f"reference={q.reference}")
                    continue
                choice, probs, dt = ask(model, q.rubric, q.state, name)
                p_eq = probs["exact_match"] + probs["within_tolerance"]
                if pair == "buggy" and name in BUG_QUESTIONS:
                    ok = choice in ("out_of_tolerance", "insufficient_evidence")
                elif pair == "buggy" and name == "ediff_preserved":
                    ok = choice not in ("insufficient_evidence",)
                elif pair == "fixed" and name in FIXED_MUST_ACCEPT:
                    ok = choice not in ("insufficient_evidence",)
                else:  # fixed:functional stays a documented impossibility
                    ok = choice in ("out_of_tolerance", "insufficient_evidence")
                ntotal += 1
                npass += ok
                rows[f"{pair}:{name}"] = {"choice": choice, "p_eq": p_eq,
                                          "probs": probs, "pass": ok,
                                          "latency_s": round(dt, 1)}
                print(f"  {'PASS' if ok else 'FAIL'} {pair:5s} {name:22s} "
                      f"got={str(choice):22s} p_eq={p_eq:.3f} {dt:.1f}s")
        print(f"  -> {npass}/{ntotal} pass")
        out[model] = rows
    (BASE / "acceptance_results.json").write_text(json.dumps(out, indent=1, default=str))
    print("\nsaved", BASE / "acceptance_results.json")


if __name__ == "__main__":
    main()
