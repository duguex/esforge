# Judge authority boundary: the model adjudicates, code decides

**Status:** accepted (2026-11-27)

The RSI loop needs a fast verifier that, for every VASP→OpenMX conversion
candidate, says which source parameters were preserved. We use a local System One
decision model (Cloudflare Clef: `clef-flash-4k` hot path, `clef-27b-4k` arbiter)
over code-normalized states. The model must not become the decision-maker.

**Decision.** Code builds the **state** (same-unit facts, canonical names,
precomputed difference and tolerance) and owns structural completeness: an
incomplete or unparsable state is `unresolved` and is never sent to the model.
The model answers a four-class choice (`exact_match / within_tolerance /
out_of_tolerance / insufficient_evidence`); a calibration transform maps
`P(equivalent)` to **bands** (`accept / reject / abstain`). Probabilities only
allocate slow-judge audit budget — they never enter the fitness score. Final
authority stays with the slow judge (engine echo, physics gates, manual
citations).

## Considered options

- **The model also decides presence/structural questions.** Rejected by
  measurement (2026-11-27): on six corrupted states (missing values/units/
  tolerance, cross-parameter) `clef-flash-4k` abandoned 1/6, `d3:9b` 0/6,
  `nimble:9b` 0/6, and `clef-27b-4k` 1/6 under the first rubric — rising to 5/6
  only when the rubric was rewritten to spell out completeness. Structural
  checks are code's job; the model is not a schema validator.
- **Use raw model probabilities as the decision.** Rejected: corpus
  probabilities are bimodal (≈0.9 vs ≈0.1), so a free-intercept Platt fit moves
  a genuinely uncertain raw 0.5 to ≈0.999 and silently closes the abstain band.
  The shipped calibration is slope-only, anchored at 0.5.

## Consequences

- Calibration is per decision model and must be refit on drift (new tags,
  species, engine versions); the adapter refuses a calibration fitted for
  another model.
- Every disposition keeps its state and raw/calibrated probability so accepted
  samples can be re-audited and drift detected.
- A parameter whose state cannot be built fails closed (no model call, no silent
  accept).
