# `codes/` — Canonical Thin Code Adapters

All shared infrastructure lives **once** in `dft_utils/`:
- `dft_utils.ir` (`CalcIR v0.4.0`)
- `dft_utils.search` (`SQLiteFts5Backend`, `SQLiteEmbeddingBackend`, `hybrid_search`, `embedding_identity`)
- `dft_utils.elements` (`ATOMIC_NUMBERS`)
- `dft_utils.agent_contract` (`envelope/v2`, output budgets)
- `dft_utils.verify` (async `crisp` / `null` verification runners)

Each subpackage under `codes/` adapts a single calculation code:
- `codes/vasp` — unifies `vasp_query` + `vasp_guard`
- `codes/openmx` — wraps `omx_tools`
- `codes/orca_qc` — wraps `orca_qc`

Unified agent entry point:
```bash
esforge kb search --code <vasp|omx|orca_qc> "<query>" --limit 5
```

Adding a 4th code (e.g. Quantum ESPRESSO, CP2K, PySCF) requires only a thin adapter here + corpus DB, **never** a new standalone `*_tools` repo or bespoke search CLI.
