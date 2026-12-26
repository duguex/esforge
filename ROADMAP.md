# Future Work — esforge Roadmap

Current: **`esforge v0.4.0`** (formerly `dft-tools` / `vasp_wiki` + `vasp_guard`) — unified ADR-0012 pure-Agent CLI (`esforge`, with `dft` and `vasp-guard` compatibility aliases) for **VASP**, **OpenMX**, and **ORCA 7 (`orca_qc`)** built on Pydantic v2 `CalcIR v0.4.0`.

Status refreshed: **2026-12-17**.

---

## Done (v0.4.0 Convergence)

- **Unified IR & Contracts (`01751af`, `1eaa5ff`, `262cb6e`)**:
  - Pydantic v2 `CalcIR v0.4.0` with hard isolation between read-only `code_native` snapshots and `PROTECTED_TAGS`-gated `overrides`, plus `charge_q ↔ NELECT` and `GGA=PS` semantic fixes.
  - Pure-machine ADR-0012 CLI (`agent_tools.envelope/v2`, `capabilities/v1`, `--schema`, `--unsafe-override`, output budget flags, `-H/--human` removed).
- **VASP Guard Integration (`0f25078`)**:
  - Merged deterministic 4-file `compiler`, `decompiler`, 18-rule `preflight`, `veteran_audit`, and license-isolated `verify` (`700/700` round-trip semantic idempotence, `699/700` preflight).
  - Refreshed VASP Wiki corpus to **1,307 pages / 1,968 FTS5 docs** (`6d82ea5`).
- **OpenMX (`78366b6`)**:
  - Fixed all 4 audited silent converter bugs (`GGA=PS`, `LDAU`, `MAGMOM`, `SIGMA`), added `omx_tools/compiler.py` and `omx_tools/preflight.py`, passing `run_cross_gates.py`.
- **ORCA 7 (`orca_qc`, `f566be0`)**:
  - Added `orca_qc` plugin skeleton, parser, compiler, preflight, and FTS5 KB; parsed the 1,834-page ORCA 7.0.0 manual via `mineru_wrapper` into `orca_qc/data/orca_qc_7.db` (3,375 chunks, gitignored).
- **NVIDIA NIM Retrieval (`8af19ce`)**:
  - Switched primary embedding backend to `nvidia/nemotron-3.5-embed-8b` (4096-dim) with optional `nvidia/nemotron-3.5-rerank-8b` reranking; rebuilt VASP Wiki (`1968 x 4096`) and OpenMX (`281 x 4096`) vector indices (`pytest tests/`: 466 passed, 0 failed).

---

## Completed Phase 5 (2026-12-17)

### 5.1 ORCA 7 Vector Index & Production Depth — completed
- Added 4096-dim NVIDIA NIM chunk embeddings, hybrid retrieval, and optional reranking (`1802585`).
- Expanded advanced-method parsing/compilation and cross-parameter preflight, including open-shell HFC/ZFS native round-trips (`bc15b6a`).

### 5.2 VASP `CalcSpec` Native Coverage Expansion — completed
- Promoted seven high-frequency tags (`NELMIN`, `AMIX`/`BMIX`, `AMIX_MAG`/`BMIX_MAG`, `LDAUPRINT`, `GGA_COMPAT`) to first-class `CalcSpec` fields with protected-axis and legacy-override handling (`db9248d`).
- Corpus-wide coverage percentage remains a measurement follow-up; this milestone completed the typed-field migration rather than claiming an unmeasured coverage gain.

### 5.3 Production `esforge verify` → `crisp` Integration — completed
- Added `esforge verify` with `null`/`crisp` runners, mandatory `!paid` scheduling tag, paid 101/113 partition rejection, idempotency receipts, one-shot `--job-id` observation, and ADR-0012 M7 async delivery metadata.
- Added lazy `crisp_api` failure handling (`CRISP_API_UNAVAILABLE`) and terminal VASP OUTCAR / OpenMX preflight analysis.
- Validated copied read-only real samples: 215-atom VASP C/N defect supercell preflight + decompile/compile round-trip passed; 216-atom OpenMX C/N defect supercell source preflight + compiler/preflight passed; TCNE anion doublet ORCA compile/preflight/CalcIR round-trip passed (65 electrons, one unpaired).
- Added `tests/test_verify_crisp_e2e.py` covering the CLI, mocked CRISP async loop, missing facade, paid-partition guard, OpenMX supercell, and ORCA open-shell round-trip.

---

## Next / Mid-Term Backlog

- **Fourth Code Plugin**: Onboard **Quantum ESPRESSO** or **CP2K / PySCF** following `docs/ADDING_A_CODE.md` to validate cross-code `CalcIR v0.4` alignment (e.g., periodic defect VASP/OpenMX ↔ molecular cluster ORCA 7).
- **Post-Processing Extractors**: Unified output/observable extraction schemas across VASP, OpenMX, and ORCA 7.
