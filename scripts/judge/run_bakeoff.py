#!/usr/bin/env python3
"""Bake-off runner: same choice-protocol calibration against any /v1/systemone model.

Reads $CORPUS_PATH (default ~/clef-work/corpus_bakeoff.jsonl; the judge corpus is
corpus_v2.jsonl). Built once by build_corpus.py; no pymatgen needed here.
Env: BAKEOFF_URL, BAKEOFF_MODEL, BAKEOFF_LIMIT, BAKEOFF_QUESTIONS,
     BAKEOFF_OUT, CORPUS_PATH, JUDGE_WORK.
"""
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from metrics import auc, ece  # noqa: E402
from omx_tools.judge.rubrics import CLASSES, QUESTION_RUBRIC, RUBRICS  # noqa: E402

BASE = Path(os.environ.get("JUDGE_WORK", Path.home() / "clef-work"))
URL = os.environ.get("BAKEOFF_URL", "http://127.0.0.1:11434/v1/systemone")
MODEL = os.environ.get("BAKEOFF_MODEL", "clef-flash:9b")
LIMIT = int(os.environ.get("BAKEOFF_LIMIT", "0"))
CORPUS = os.environ.get("CORPUS_PATH", str(BASE / "corpus_bakeoff.jsonl"))
QUESTIONS = [q for q in os.environ.get("BAKEOFF_QUESTIONS", "").split(",") if q]
OUT = os.environ.get("BAKEOFF_OUT")


def run_one(r):
    out = []
    for q, state in r["states"].items():
        if QUESTIONS and q not in QUESTIONS:
            continue
        rubric = RUBRICS[QUESTION_RUBRIC.get(q, "relative")]
        body = json.dumps({
            "model": MODEL, "state": state,
            "questions": {q: {"type": "choice", "instructions": rubric,
                              "criteria": {c: c.replace("_", " ") for c in CLASSES}}},
        }).encode()
        req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                d = json.loads(resp.read())
        except Exception as e:  # noqa: BLE001
            out.append({"id": r["id"], "question": q, "error": str(e)[:120]})
            continue
        a = d.get("answers", {}).get(q, {})
        probs = a.get("probabilities") or {}
        out.append({
            "id": r["id"], "question": q, "truth": bool(r["labels"].get(q)),
            "p_equivalent": float(probs.get("exact_match", 0)) + float(probs.get("within_tolerance", 0)),
            "choice": a.get("choice"), "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        })
    return out


def main():
    rows = [json.loads(l) for l in open(CORPUS)]
    if LIMIT > 0:
        rows = rows[:LIMIT]
    results, errs = [], 0
    with ThreadPoolExecutor(max_workers=2) as ex:
        for batch in ex.map(run_one, rows):
            for item in batch:
                if "error" in item:
                    errs += 1
                else:
                    results.append(item)
    print(f"model={MODEL} corpus={Path(CORPUS).name} records={len(results)} errors={errs}")
    by_q = {}
    for r in results:
        by_q.setdefault(r["question"], []).append(r)
    print(f"{'question':24s} {'n':>4s} {'pos':>4s} {'acc':>6s} {'ECE':>6s} {'AUC':>6s} {'brier':>7s}")
    pooled = []
    for q in sorted(by_q):
        rows_q = by_q[q]
        pairs = [(x["p_equivalent"], x["truth"]) for x in rows_q]
        n = len(pairs)
        acc = sum((p >= 0.5) == t for p, t in pairs) / n
        brier = sum((p - t) ** 2 for p, t in pairs) / n
        pooled += pairs
        a = f"{auc(pairs):.3f}" if auc(pairs) is not None else "  -  "
        print(f"{q:24s} {n:4d} {sum(t for _, t in pairs):4d} {acc:6.3f} {ece(pairs):6.3f} {a} {brier:7.4f}")
    if pooled:
        n = len(pooled)
        acc = sum((p >= 0.5) == t for p, t in pooled) / n
        brier = sum((p - t) ** 2 for p, t in pooled) / n
        a = f"{auc(pooled):.3f}" if auc(pooled) is not None else "  -  "
        print(f"{'ALL':24s} {n:4d} {sum(t for _, t in pooled):4d} {acc:6.3f} {ece(pooled):6.3f} {a} {brier:7.4f}")
    tag = Path(CORPUS).stem.replace("corpus_", "")
    out = Path(OUT) if OUT else BASE / f"bakeoff_{tag}_{MODEL.replace(':','_').replace('/','_')}.jsonl"
    with open(out, "w") as f:
        for item in results:
            f.write(json.dumps(item) + "\n")
    print("saved", out)


if __name__ == "__main__":
    main()
