"""Calibration constants and the Platt transform for judge probabilities.

Model probabilities are never a fitness score. Calibration exists so the
adapter's abstention bands mean what they say: ``p >= tau_hi`` is an accept
band with a measured false-accept rate, not a claim of correctness.

Schema of a calibration file (produced by the bake-off harness)::

    {
      "model": "clef-flash-4k",
      "created": "2026-11-27",
      "corpus": "corpus_v2.jsonl",
      "anchored_at": 0.5,
      "tau_hi": 0.95,
      "tau_lo": 0.05,
      "questions": {"<question name>": {"a": 2.1, "b": 0.0, ...}},
      "pooled": {"a": 1.8, "b": 0.0}
    }

``p_calibrated = sigmoid(a * logit(p_raw) + b)``.

The shipped constants use a slope-only fit (``b = 0``) anchored at 0.5: a raw
probability of 0.5 stays 0.5. Corpus probabilities are bimodal (near 0.9 and
0.1), so a free intercept would move 0.5 to near-certainty and silently close
the abstain band; the anchor keeps "the model is undecided" meaning "abstain".
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_PATH = Path(__file__).with_name("calibration.json")
EPS = 1e-6


def logit(p: float) -> float:
    p = min(max(float(p), EPS), 1.0 - EPS)
    return math.log(p / (1.0 - p))


def sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


@dataclass
class Calibration:
    model: str
    tau_hi: float = 0.95
    tau_lo: float = 0.05
    questions: dict[str, dict] = field(default_factory=dict)
    pooled: dict | None = None
    meta: dict = field(default_factory=dict)

    def params(self, question: str) -> dict | None:
        return self.questions.get(question) or self.pooled

    def apply(self, p_raw: float, question: str) -> float:
        params = self.params(question)
        if not params:
            return float(p_raw)
        return sigmoid(params["a"] * logit(p_raw) + params["b"])


def load(path: str | Path | None = None) -> Calibration | None:
    p = Path(path) if path else DEFAULT_PATH
    if not p.is_file():
        return None
    data = json.loads(p.read_text())
    return Calibration(
        model=str(data.get("model", "")),
        tau_hi=float(data.get("tau_hi", 0.95)),
        tau_lo=float(data.get("tau_lo", 0.05)),
        questions=dict(data.get("questions") or {}),
        pooled=data.get("pooled"),
        meta={k: v for k, v in data.items()
              if k not in ("model", "tau_hi", "tau_lo", "questions", "pooled")},
    )
