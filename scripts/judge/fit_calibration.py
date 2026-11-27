#!/usr/bin/env python3
"""Fit calibration constants on corpus_v2 bake-off results and report held-out behaviour.

Split is by *base record id* (the number before the mutation suffix) so a
conversion and its paired mutation never straddle train/test.

Per question type and pooled:
  - Platt scaling on p_equivalent: p' = sigmoid(a * logit(p) + b), fitted by Newton on train
  - test ECE / AUC / accuracy raw vs calibrated
  - operating-point table: false-accept rate (negatives with p' >= tau_hi) and coverage
    for p' >= tau_hi (accept) / p' <= tau_lo (reject) / middle = abstain

Usage: python3 fit_calibration.py results_clef-flash-4k.jsonl [more.jsonl ...]
Writes calibration.json next to the first results file.
"""
import hashlib
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from metrics import auc, ece  # noqa: E402

EPS = 1e-6


def logit(p):
    p = min(max(p, EPS), 1 - EPS)
    return math.log(p / (1 - p))


def sigmoid(z):
    if z >= 0:
        return 1 / (1 + math.exp(-z))
    e = math.exp(z)
    return e / (1 + e)


def fit_platt(pairs):
    """Newton fit of p' = sigmoid(a*logit(p)) — slope only, anchored at 0.5.

    A free intercept fitted on bimodal data (positives ~0.9, negatives ~0.1)
    moves p_raw=0.5 to near-certainty and silently closes the abstain band.
    Anchoring 0.5 -> 0.5 keeps "the model is undecided" meaning "abstain".
    """
    xs = [logit(p) for p, _ in pairs]
    ys = [1.0 if t else 0.0 for _, t in pairs]
    a = 1.0
    for _ in range(200):
        g = 0.0
        h = 1e-9
        for x, y in zip(xs, ys):
            s = sigmoid(a * x)
            g += (s - y) * x
            h += s * (1 - s) * x * x
        da = g / h
        a -= da
        if abs(da) < 1e-10:
            break
    return a, 0.0


def is_train(base):
    h = int(hashlib.md5(str(base).encode()).hexdigest(), 16)
    return h % 10 < 7


def report(name, pairs_raw, ab):
    a, b = ab
    cal = [(sigmoid(a * logit(p) + b), t) for p, t in pairs_raw]
    n = len(cal)
    pos = sum(t for _, t in cal)
    neg = n - pos
    acc_raw = sum((p >= 0.5) == t for p, t in pairs_raw) / n
    acc_cal = sum((p >= 0.5) == t for p, t in cal) / n
    auc_raw = auc(pairs_raw)
    auc_cal = auc(cal)
    print(f"\n[{name}] n={n} pos={pos} neg={neg} a={a:.3f} b={b:.3f}")
    print(f"  raw   acc={acc_raw:.3f} ECE={ece(pairs_raw):.3f} AUC={auc_raw if auc_raw is None else round(auc_raw,3)}")
    print(f"  cal   acc={acc_cal:.3f} ECE={ece(cal):.3f} AUC={auc_cal if auc_cal is None else round(auc_cal,3)}")
    rows = []
    for tau_hi in (0.90, 0.95, 0.98, 0.99):
        fa = sum(1 for p, t in cal if not t and p >= tau_hi)
        cov = sum(1 for p, _ in cal if p >= tau_hi or p <= 1 - tau_hi) / n
        rows.append((tau_hi, fa, neg, (fa / neg if neg else 0.0), cov))
    print("  tau_hi  false_accept  negatives  FA_rate  coverage")
    for tau_hi, fa, negn, rate, cov in rows:
        print(f"  {tau_hi:.2f}    {fa:3d}          {negn:3d}       {rate:.3f}    {cov:.3f}")
    return {"n": n, "pos": pos, "a": a, "b": b,
            "acc_raw": acc_raw, "acc_cal": acc_cal,
            "ece_raw": ece(pairs_raw), "ece_cal": ece(cal),
            "auc_raw": auc_raw, "auc_cal": auc_cal,
            "operating": [{"tau_hi": t, "false_accept": fa, "negatives": ng,
                           "fa_rate": r, "coverage": c} for t, fa, ng, r, c in rows]}


def main():
    files = sys.argv[1:]
    if not files:
        print(__doc__)
        sys.exit(1)
    rows = []
    for f in files:
        rows += [json.loads(l) for l in open(f)]
    by_q = {}
    for r in rows:
        if "error" in r:
            continue
        base = str(r["id"]).split("_")[0]
        by_q.setdefault(r["question"], []).append(
            (base, float(r["p_equivalent"]), bool(r["truth"])))

    out = {}
    pooled_train, pooled_test = [], []
    for q in sorted(by_q):
        train = [(p, t) for base, p, t in by_q[q] if is_train(base)]
        test = [(p, t) for base, p, t in by_q[q] if not is_train(base)]
        pooled_train += train
        pooled_test += test
        if not train or not test or len({t for _, t in train}) < 2:
            print(f"\n[{q}] skipped (train={len(train)} test={len(test)} classes={len({t for _, t in train})})")
            continue
        ab = fit_platt(train)
        out[q] = report(q, test, ab)
        out[q]["split"] = {"train": len(train), "test": len(test)}

    if pooled_train and pooled_test:
        ab = fit_platt(pooled_train)
        out["_pooled"] = report("ALL (pooled)", pooled_test, ab)
        out["_pooled"]["split"] = {"train": len(pooled_train), "test": len(pooled_test)}

    pooled = out.pop("_pooled", None)
    model = Path(files[0]).stem.replace("bakeoff_v2_", "").replace("bakeoff_", "")
    payload = {
        "model": model.replace("_", ":", 1) if "_" in model else model,
        "created": "2026-11-27",
        "corpus": "corpus_v2.jsonl",
        "anchored_at": 0.5,
        "tau_hi": float(os.environ.get("TAU_HI", "0.95")),
        "tau_lo": float(os.environ.get("TAU_LO", "0.05")),
        "questions": {q: {"a": round(v["a"], 6), "b": round(v["b"], 6),
                          "n_train": v["split"]["train"], "n_test": v["split"]["test"],
                          "ece_test": round(v["ece_cal"], 6),
                          "auc_test": v["auc_cal"]}
                      for q, v in out.items()},
        "pooled": ({"a": round(pooled["a"], 6), "b": round(pooled["b"], 6),
                    "n_train": pooled["split"]["train"], "n_test": pooled["split"]["test"]}
                   if pooled else None),
    }
    dest = Path(files[0]).with_name(f"calibration_v2_{model}.json")
    dest.write_text(json.dumps(payload, indent=1))
    print("\nsaved", dest)


if __name__ == "__main__":
    main()
