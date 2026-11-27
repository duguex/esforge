"""Minimal client for the System One ``/v1/systemone`` endpoint.

Ollama serves decision models on ``/v1/systemone`` (v0.35.0+; local models
v0.40.5+ for cloud variants). One request carries one state and the questions
that share it; our questions each have their own state, so the client sends one
question per request.

No retries beyond a single caller-visible error: a missing judge must degrade to
"unresolved" in the adapter, never to a silent default verdict.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from omx_tools.judge.rubrics import CLASSES, RUBRICS


class SystemOneError(RuntimeError):
    """The judge endpoint failed or returned an unusable answer."""


@dataclass
class Answer:
    choice: str | None
    probabilities: dict[str, float]
    latency_ms: float

    @property
    def p_equivalent(self) -> float:
        return (self.probabilities.get("exact_match", 0.0)
                + self.probabilities.get("within_tolerance", 0.0))


class SystemOneClient:
    """Ask a single decision model one choice question at a time."""

    def __init__(self, url: str = "http://127.0.0.1:11434/v1/systemone",
                 model: str = "clef-flash-4k", timeout: float = 120.0):
        self.url = url
        self.model = model
        self.timeout = timeout

    def ask(self, state: dict[str, Any], rubric: str,
            question: str = "q") -> Answer:
        instructions = RUBRICS[rubric]
        body = json.dumps({
            "model": self.model,
            "state": state,
            "questions": {
                question: {
                    "type": "choice",
                    "instructions": instructions,
                    "criteria": {c: c.replace("_", " ") for c in CLASSES},
                }
            },
        }).encode()
        req = urllib.request.Request(
            self.url, data=body, headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                payload = json.loads(resp.read())
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise SystemOneError(f"systemone request failed: {exc}") from exc
        latency_ms = (time.perf_counter() - t0) * 1000.0
        answer = (payload.get("answers") or {}).get(question) or {}
        probs = answer.get("probabilities")
        if not isinstance(probs, dict):
            raise SystemOneError("systemone response has no probability vector")
        return Answer(
            choice=answer.get("choice"),
            probabilities={k: float(probs.get(k, 0.0)) for k in CLASSES},
            latency_ms=latency_ms,
        )
