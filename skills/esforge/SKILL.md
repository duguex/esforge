---
name: esforge
description: Unified ADR-0012 electronic-structure CLI (VASP, OpenMX, ORCA 7 / orca_qc) for verified input templates, bounded KB search, and preflight validation.
---

# esforge — Fast 3-Step Workflow

Use `esforge` (pure machine JSON) in at most **3 tool calls** when a matching template exists:

1. **Fetch template once (do NOT run `capabilities` or `kb search` first if a template matches)**:
   ```bash
   esforge template --code <code> --kind <kind>
   ```
   Valid `(--code, --kind)` pairs:
   - `vasp`: `static`
   - `omx`: `molecule_pbe`, `dftu_collinear`
   - `orca_qc`: `double_hybrid`, `nevpt2`, `uks_hfc`

2. **Write the adapted input file** (`orca.inp`, `openmx.dat`, or `INCAR`) directly from the template's `.artifacts.content`, adjusting only the requested geometry, charge/multiplicity, basis/functional/memory, or cell/cutoff/k-grid/U values.
   - Use `esforge kb search --code <code> "<query>" --max-chars 400` **only** when the user asks for an option/keyword not already shown in the template.

3. **Run preflight once before finishing**:
   ```bash
   esforge preflight --code <code> --dir .
   ```
   Stop as soon as `"ok": true` and `errors` is empty. Fix and re-run only if preflight reports an error.
