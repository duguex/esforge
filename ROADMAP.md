# Future Work — esforge Roadmap

Current: **`esforge v0.4.0`** (formerly `dft-tools` / `vasp_wiki` + `vasp_guard`) — unified ADR-0012 pure-Agent CLI (`esforge`, with `dft` and `vasp-guard` compatibility aliases) for **VASP**, **OpenMX**, and **ORCA 7 (`orca_qc`)** built on Pydantic v2 `CalcIR v0.4.0`.

Status refreshed: **2026-12-16**.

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

## Active & Near-Term

### 1. ORCA 7 (`orca_qc`) Vector Index & Production Depth
- Add 4096-dim NVIDIA NIM chunk embeddings (`chunk_embeddings` table) + hybrid/rerank search to `orca_qc/search.py` and rebuild `orca_qc/data/orca_qc_7.db`.
- Expand `orca_qc` keyword vocabulary, cross-parameter `preflight` rules (basis/aux-basis matching, `%pal`/`%maxcore` memory & core checks), and `CalcIR v0.4` mappings for routine workflows (double-hybrids, DLPNO-CCSD(T), NEVPT2, open-shell HFC/ZFS).

### 2. VASP `CalcSpec` Native Coverage Expansion
- Promote highest-frequency unmanaged tags from the 700-dir corpus audit into first-class `CalcSpec` fields (`NELMIN`, `AMIX`/`BMIX`, `AMIX_MAG`/`BMIX_MAG`, `LDAUPRINT`, `GGA_COMPAT`) to raise 100%-override-free directory coverage beyond 31.3%.

### 3. Production `esforge verify` → `crisp` Integration
- Wire `esforge compile` / `preflight` / `verify` into active research pipelines (`zfs_and_force`, `qh9`) and add real supercell regression coverage for `omx_tools`.

---

## Mid-Term Backlog

- **Fourth Code Plugin**: Onboard **Quantum ESPRESSO** or **CP2K / PySCF** following `docs/ADDING_A_CODE.md` to validate cross-code `CalcIR v0.4` alignment (e.g., periodic defect VASP/OpenMX ↔ molecular cluster ORCA 7).
- **Post-Processing Extractors**: Unified output/observable extraction schemas across VASP, OpenMX, and ORCA 7.
