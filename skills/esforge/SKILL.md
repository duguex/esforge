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
   - **The input file is the deliverable: it MUST exist on disk before you run preflight.** Never end a task without writing it.
   - Use `esforge kb search --code <code> "<query>" --max-chars 400` **only** when the user asks for an option/keyword not already shown in the template.
   - **KB budget: at most 2 searches.** If the answer is still unclear, pick the closest template-consistent setting, write the file, and let preflight validate it. Do not loop over keyword variants.

3. **Run preflight once before finishing**:
   ```bash
   esforge preflight --code <code> --dir .
   ```
   Stop as soon as `"ok": true` and `errors` is empty. Fix and re-run only if preflight reports an error.

## Debugging rules
- Preflight is the only validator. Do **not** run `esforge --help`, `preflight --help`, or read/inspect esforge source code to debug.
- If preflight reports a missing file you cannot generate (e.g. `POTCAR`), state that in your final answer instead of investigating the CLI.
- If preflight reports `missing <input file>`, you skipped step 2 — write the file, then re-run preflight.
