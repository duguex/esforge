#!/usr/bin/env python3
"""Recompute corpus labels/states from the saved INCAR/.dat files.

Needed when the state builder changes: no converter run, no new mutations —
just re-parse the files that corpus_v2.jsonl already references.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_corpus import labels_and_states  # noqa: E402

p = Path.home() / "clef-work" / "corpus_v2.jsonl"
rows = [json.loads(line) for line in open(p)]
missing = 0
for r in rows:
    if not Path(r["incar"]).is_file() or not Path(r["dat"]).is_file():
        missing += 1
        continue
    labels, states = labels_and_states(r["incar"], r["dat"])
    r["labels"] = labels
    r["states"] = states
with open(p, "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print(f"refreshed {len(rows)} records ({missing} missing files) -> {p}")
