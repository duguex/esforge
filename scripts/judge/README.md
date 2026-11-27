# Judge calibration harness

Reproduces the calibration files shipped in `omx_tools/judge/` and the evidence
behind [`docs/adr/0001-judge-authority-boundary.md`](../../docs/adr/0001-judge-authority-boundary.md).

## What each script does

| Script | Role |
|---|---|
| `build_corpus.py` | Convert 200 synthetic Si₂ INCARs with the real `omx_tools.vasp2omx`, emit every applicable paired mutation, and write `$JUDGE_WORK/corpus_v2.jsonl` (labels + normalized states from the production `omx_tools.judge.states`) |
| `refresh_corpus.py` | Re-derive labels/states from the saved INCAR/.dat files (no converter run) after a state-builder change |
| `run_bakeoff.py` | Ask any `/v1/systemone` model the four-class choice questions (`BAKEOFF_MODEL`, `BAKEOFF_QUESTIONS`, `BAKEOFF_OUT`) |
| `fit_calibration.py` | Split by base record, fit the 0.5-anchored slope, report held-out ECE/AUC/false-accept, write `calibration_v2_<model>.json` |
| `run_acceptance.py` | Silent-bug acceptance on the production path (real converter output plus a corrected file), four models by default |
| `run_oos.py`, `probe_oos_rubrics.py` | The corrupted-state tests behind ADR-0001's rejected "model owns structure" option |

## Requirements

- Python with pymatgen (the repo's test env, e.g. `~/.conda/envs/pydefect`).
- The OpenMX 2019 pseudopotential database; the builder sets
  `OPENMX_DFT_DATA_PATH=/mnt/shared/DFT_DATA19`.
- A `/v1/systemone` endpoint (Ollama) with the decision models
  (`clef-flash-4k`, `clef-27b-4k`; these are the shipped hot path and arbiter).
  The bake-off also compared `d3:9b` and `nimble:9b`; they are not used by the
  judge and were removed locally. To reproduce the four-model comparison, pull
  them again and pass `OOS_MODELS="clef-flash-4k,clef-27b-4k,d3:9b,nimble:9b"`.

## Environment

- `JUDGE_WORK` — corpus, work files, results (default `~/clef-work`).
- `BAKEOFF_URL` (default `http://127.0.0.1:11434/v1/systemone`),
  `BAKEOFF_MODEL`, `BAKEOFF_QUESTIONS`, `BAKEOFF_OUT`, `CORPUS_PATH`,
  `OOS_MODELS`, `TAU_HI`, `TAU_LO`.

## Reproduce the shipped constants

```bash
cd path/to/vasp_wiki/scripts/judge
PY=/path/to/python-with-pymatgen
$PY build_corpus.py 200                      # 989 records, 3128 questions
CORPUS_PATH=$JUDGE_WORK/corpus_v2.jsonl BAKEOFF_MODEL=clef-flash-4k \
    python3 run_bakeoff.py
python3 fit_calibration.py $JUDGE_WORK/bakeoff_v2_clef-flash-4k.jsonl
# copy the result over omx_tools/judge/calibration.json (hot path) or
# calibration_clef-27b-4k.json (arbiter)
```

## Rules the calibration encodes

- Calibration is per model; the adapter refuses a calibration fitted for another.
- The fit is slope-only (`b=0`), anchored at 0.5: a raw 0.5 stays 0.5, so the
  abstain band survives. A free intercept on bimodal data closes it.
- The corpus is synthetic and Si-only; new species or tags require refitting.
