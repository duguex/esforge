# esforge — Electronic Structure Forge

Knowledge, inputs, and advice for DFT codes.

Bridge **natural language / agents** to DFT **knowledge**, **input generation**, **cross-code conversion**, and **advice on existing inputs**. **VASP** and **OpenMX** are first-class; the layout extends to QE, CASTEP, etc.

### Project goals

| Goal | What it means | Primary surface |
|------|----------------|-----------------|
| **Know** | Query manuals/wiki/tags without inventing parameters | `vasp-query`, `omx-db` |
| **Generate** | Templates → INCAR / `.dat` (+ optional KPOINTS/POTCAR) | `vasp-gen`, `omx-gen` |
| **Convert** | VASP ↔ OpenMX via semantic IR | `vasp2omx`, `omp2vasp`, `esforge convert` |
| **Advise** | Review **existing** inputs; lint + **knowledge-backed** suggestions; optional safe fix loop | `esforge semantic advise` / `gen-advise` |
| **Self-consistent map** | VASP ⇄ semantic ⇄ OpenMX under declared equivalence | `esforge semantic roundtrip` / `cross` |

**esforge** (Electronic Structure Forge) is the project and primary unified CLI name.
`dft` remains a compatibility alias for the same CLI, and `vasp-guard` remains the
dedicated VASP guard CLI. The standalone `vasp-*`, `omx-*`, and conversion commands
remain available.

**Not a DFT engine** (does not run VASP/OpenMX). Heavy workflows stay with **pymatgen / vaspkit / pydefect** (GT + checklist).

```
User / Agent
        │
        ▼
   Skill + CLI (search, gen, convert, lint, semantic)
        │
   ┌────┴────┐
   ▼         ▼
vasp_query  omx_tools
   │         │
   └────┬────┘
        ▼
  semantic IR + mapping  ← lint / round-trip / cross-code
```

## Documentation roles

| Audience | File | Role |
|----------|------|------|
| Humans | This README | Install, quick start, structure |
| Coding agents | [AGENTS.md](AGENTS.md) | **Canonical** agent rules (short) |
| Claude Code | [CLAUDE.md](CLAUDE.md) | Adapter + `@AGENTS.md` — **not** a second rulebook |
| Deep conventions | [docs/agent-conventions.md](docs/agent-conventions.md) | Architecture & patterns |
| CLI / gotchas | [docs/agent-lessons.md](docs/agent-lessons.md) | Ex-CLAUDE detail |

## Currently integrated

| Code | Package | Knowledge | Input gen | Conversion | Advise existing inputs |
|------|---------|-----------|-----------|------------|------------------------|
| **VASP** | `vasp_query/` + semantic | tags + wiki + configs | `vasp-gen` | vasp2omx | `esforge semantic lint` |
| **OpenMX** | `omx_tools/` | manual DB + examples | `omx-gen` | omp2vasp | `esforge semantic lint-omx` |

## Architecture for adding a new DFT code

1. **Create a package** (e.g. `castep_tools/`)
2. **Index its manual** — parse HTML/PDF docs into structured JSON + FTS5 db
3. **Write the parsers** — input file → typed dict (like `parsers/vasp.py`)
4. **Write the writers** — typed dict → input file (like `writers/openmx.py`)
5. **Extend the mapping schema** — add CAStep parameters to `schemas/*.json`
6. **Register a Skill** — `skills/castep-tools/SKILL.md`

Shared infrastructure (`dft_utils/`) handles: version envelope, debug logging, JSON error format, search algorithm.

## Quick start

```bash
# Primary unified CLI; `dft` is a compatibility alias
esforge capabilities
esforge vasp tag ENCUT
esforge preflight --dir ./calc
# dft capabilities                  # compatibility alias
# vasp-guard capabilities           # dedicated guard CLI

# Knowledge
vasp-query search "energy cutoff for transition metals"
vasp-query rag "hybrid functional ENCUT"
ESFORGE_RERANK=1 vasp-query hybrid "NEB"  # optional NVIDIA NIM reranking
omx-db rag "how to tune SCF mixing for metallic systems"
omx-db example Kerker --json

# Advise loop (lint → knowledge → optional safe fix)
esforge semantic advise INCAR
esforge semantic advise INCAR --fix -o INCAR.fixed
esforge semantic gen-advise -t scf_metal
esforge semantic lint INCAR                # rules only

# Semantic IR
esforge semantic show INCAR
esforge semantic roundtrip INCAR
esforge semantic cross INCAR

# Generate / convert
vasp-gen POSCAR -t relax --kspacing 0.3 -o calc/
omx-gen structure.cif -t scf_band -o calc.dat
vasp2omx INCAR POSCAR -o input.dat
omp2vasp input.dat -o INCAR
```

**CLI is not a DFT engine or an integration dependency** (it does not embed VASP/OpenMX).
Semantic search uses NVIDIA NIM when `NVIDIA_API_KEY` is available (environment or
`~/.bashrc`), then local Ollama, then sentence-transformers. Set
`ESFORGE_EMBED_BACKEND` to force `nvidia_nim`, `ollama`, or `sentence_transformers`;
`ESFORGE_RERANK=1` enables optional NIM reranking, which falls back to normal
fusion order if the service is unavailable.
Production verification is delegated through the CRISP Python facade; optional local
**compatibility/testing** scripts (containers) live under `scripts/` and are documented
in WORKFLOWS §6–10.

- E2E / advise: §6 · OpenMX Si Ecoh: §7 · official engine tests: §8  
- True cross-engine: §9 · Ecoh/gates: §10 · KS eigenvalues: §11 · a_eq: §12  

```bash
python3 scripts/run_cross_gates.py --check-only --elements Si C
```

Full walkthroughs: [`docs/WORKFLOWS.md`](docs/WORKFLOWS.md).

## Installation

```bash
pip install -e .                       # core (pydantic)
pip install -e ".[vasp]"               # VASP search + semantic
pip install -e ".[omx]"                # OpenMX gen + conversion
pip install -e ".[all]"                # everything
```

## Project structure

```
esforge/
├── dft_utils/          # shared: version, debug_log, die_json
├── vasp_query/         # VASP package
├── omx_tools/          # OpenMX package
├── skills/             # Hermes Skill files (one per code)
├── schemas/            # cross-code parameter mapping
├── openmx.db           # OpenMX manual database
└── aliases.json        # domain abbreviation maps
```
