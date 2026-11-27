# Judge authority boundary: the model adjudicates, code decides

**Status:** accepted (2026-11-27)

The RSI loop needs a fast verifier that, for every VASP→OpenMX conversion
candidate, says which source parameters were preserved. We use a local System One
decision model (Cloudflare Clef: `clef-27b`, Q4_K_M at `num_ctx 10240`) over
code-normalized states. The 9B `clef-flash-4k` hot path was retired 2026-11-27
(see Deployment update). The model must not become the decision-maker.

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
  tolerance, cross-parameter) the 9B `clef-flash-4k` abandoned 1/6, `d3:9b` 0/6,
  `nimble:9b` 0/6, and `clef-27b` (then tagged `-4k`) 1/6 under the first
  rubric — rising to 5/6 only when the rubric was rewritten to spell out
  completeness. Structural
  checks are code's job; the model is not a schema validator.
- **Use raw model probabilities as the decision.** Rejected: corpus
  probabilities are bimodal (≈0.9 vs ≈0.1), so a free-intercept Platt fit moves
  a genuinely uncertain raw 0.5 to ≈0.999 and silently closes the abstain band.
  The shipped calibration is slope-only, anchored at 0.5.

## Deployment update (2026-11-27)

The judge runs a single decision model: `clef-27b` (Q4_K_M) at `num_ctx 10240`.
The 9B `clef-flash-4k` hot path is retired. On the Jev Decision Index 0.4.1 the
9B scored 35.0 on new domains against 45.1 for the 27B, while both are top-10
on the tools category (0.971 vs 0.965); the 27B answers a production-sized
state (~110–155 tokens) in about 0.54 s warm on this GPU. One resident model
also removes the hot/arbiter split. The calibration coefficients are unchanged
(same weights) and relabelled to `clef-27b`; `calibration_clef-flash-4k.json` is
kept as historical evidence.

Context is a measured ceiling on the 32 GB card: 10,240 is the conservative
100%-GPU setting, 11,264 leaves about 2.7 GB free, 12,288 is the hard 100%-GPU
limit, and 13,312 offloads 15% to CPU. `/v1/systemone` rejects text+schema over
64 KiB and never truncates, so an over-limit state fails closed to `unresolved`.

## Consequences

- Calibration is per decision model and must be refit on drift (new tags,
  species, engine versions); the adapter refuses a calibration fitted for
  another model.
- Every disposition keeps its state and raw/calibrated probability so accepted
  samples can be re-audited and drift detected.
- A parameter whose state cannot be built fails closed (no model call, no silent
  accept).
