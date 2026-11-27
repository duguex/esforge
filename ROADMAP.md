# Future Work — dft-tools Roadmap

Current: `dft-tools v0.3.x` — VASP + OpenMX plugins; semantic IR; **input advice**;
optional **engine verification** scripts (containers).

**Product goals:** know · generate · convert · **advise existing inputs** · self-consistent VASP⇄semantic⇄OpenMX maps.  
GT: pymatgen / vaspkit checklist / pydefect boundary (not reimplemented here).

Status refreshed: **2026-07-14**. Items 1–4 + semantic Phases 1–4 + lint/advise +
cross physics gates (P0/P1) are **done**.

---

## Done (recent)

- CLI symmetry, `vasp-gen` suite (KPOINTS/POTCAR), OpenMX example corpus  
- Semantic Phases 1–4 (round-trip, IR, cross-grade, GT probes)  
- **`dft semantic lint` / `advise` / `gen-advise`** — rules + knowledge + optional safe fix  
- Si8 E2E + OpenMX Si Ecoh demo; official OpenMX `-runtest` + VASP container suite harness  
- **True cross-engine** (`cross_engine_examples.py`) + **ΔE Ecoh Si/C** + **gates** (`run_cross_gates.py`)  
- **`dft semantic judge`** — System One judge for converted pairs: normalized states,
  calibrated bands, structural fail-closed; single `clef-27b` model (Q4_K_M, 10K
  context), 9B hot path retired 2026-11-27
  (`docs/adr/0001-judge-authority-boundary.md`)  

**Next stage:** wire the judge into the RSI verifier loop (propose → convert → judge →
slow gates), and fix the four audited converter silent bugs
(GGA=PS→PBE warning, LDAU/MAGMOM/SIGMA preservation) using the judge as evidence — tracked as #26.

---

## Done

### Item 1: Rebuild VASP data — done

Data files under `vasp_query/data/` use `_version: 0.3.0` envelopes (including `aliases.json`).

### Item 2: Fix `_search_fts5` row_factory — done

`omx_tools/database.py` sets `sqlite3.Row`; hybrid debug shows `FTS5: N hits`. Covered by `tests/test_regressions.py`.

### Item 3: Unify semantic search backend — done

`dft_utils/embedding.py` with Ollama primary + sentence-transformers fallback. Both VASP hybrid search and OpenMX semantic/RAG use `embed()` / `embed_numpy()`.

### Item 4: End-to-end workflow examples — done

`docs/WORKFLOWS.md` + README links. Framework docs: `docs/ADDING_A_CODE.md`, `dft_utils/templates/code_skeleton/`.

### Framework (PLAN Phase 0–5) — done

Shared `dft_utils` (search, embedding, protocol, CLI, convert, error, version), plugins for `vasp`/`omx`, unified `dft` CLI, converter registry, agent docs.

---


## Item 4b: Expand input advice (lint) — ongoing

**Goal:** Broader, higher-signal suggestions on **user-provided** INCAR / `.dat` without auto-mutating files by default.

| Direction | Notes |
|-----------|--------|
| More VASP rules | Element-aware ENCUT vs ENMAX, k-mesh density vs metal/insulator, hybrid/DFT+U consistency |
| Knowledge coupling | Attach `vasp-query` / `omx-db` snippets into lint `suggestion` payloads |
| Optional `--fix` | Emit patched INCAR only on request |
| OpenMX rules | Expand beyond cutoff / mixing / opt maxIter |

**Acceptance:** lint report always JSON with `severity/code/message/suggestion/tags`; exit ≠ 0 on errors only.

## Item 5: Add third DFT code + harden onboarding (～3-5 days)

### Goal

Add **Quantum ESPRESSO** or **CASTEP** as the third plugin to validate extensibility.

### Standardization deliverables

| Artifact | What to add |
|----------|-------------|
| `docs/ADDING_A_CODE.md` | Gotchas from third integration |
| `dft_utils/templates/code_skeleton/` | Fill gaps found in practice |
| `dft_utils/protocol.py` | Any missing `CodePlugin` fields |
| `dft_utils/cli.py` | New subcommand patterns if needed |
| `pyproject.toml` | Third package include |
| `AGENTS.md` | Extension lessons |

### Suggested first target: Quantum ESPRESSO

**Minimal:** PWscf variable table → FTS5; `dft qe search "ecutwfc"`; register plugin.  
**Full:** parser/writer, ASE-mediated convert, `qe-gen`.

### Acceptance

```bash
dft --list-codes | grep qe
dft qe search "ecutwfc"
# optional full:
dft convert qe:vasp pw.in -o INCAR
```

---

## Item 6: Post-processing (～1 week)

### Goal

Output analysis: energy, forces, stress, SCF traces.

```
dft_utils/extract/   # or top-level extract/
  vasp.py            # OUTCAR, OSZICAR, vasprun.xml
  openmx.py          # .EV, .md, .ene
```

### CLI sketch

```bash
dft extract vasp:outcar OUTCAR --json
dft extract omx:ev Si8.EV --json
```

Reuse ideas from `legacy_scripts/` INCAR/OUTCAR parsers. Can proceed in parallel with Item 5.

---

## Optional polish

| Item | Notes |
|------|--------|
| Root `schemas/` move | PLAN Phase 4 leftover; converters already registered |
| Hybrid ranking | Broad terms still rank Index high |
| GitHub rename | Remote still `vasp_incar`; local dir `vasp_wiki` |

---

## Summary

| # | Item | Status |
|---|------|--------|
| 1 | Rebuild VASP data | **done** |
| 2 | FTS5 row_factory | **done** |
| 3 | Ollama embedding unify | **done** |
| 4 | Workflow examples | **done** |
| 4b | Expand input advice | **ongoing** (loop exists; more rules optional) |
| 5 | Third DFT code | **open** (backlog) |
| 6 | Post-processing extract | **open** (backlog) |
| — | Cross physics gates P0/P1 | **done** |

## Cross physics gates (done 2026-07)

- **P0** `scripts/run_cross_gates.py`: hard `|Ecoh_V−Ecoh_O| ≤ 0.15 eV` (Si, C) + cross_engine cases `Ndia2` / `Graphite4`
- **P1** C diamond Ecoh alongside Si (`scripts/cross_delta_ecoh.py --element Si|C`)
- Check-only (no SCF): `python3 scripts/run_cross_gates.py --check-only --elements Si C`
- **KS eigenvalues Si/C**: `scripts/cross_band.py`
- **a_eq + crystal force gates**: `cross_aeq.py`, force Δ on Ndia2/Graphite4
- Artifacts: `docs/benchmarks/cross_gates/`, `cross_delta_ecoh_{si,c}/`, `cross_engine/`
- Mapping note: ENCUT ↔ `scf.energycutoff` is **÷2 / ×2 heuristic**, not physical eV↔Ry

