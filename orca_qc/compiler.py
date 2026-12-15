"""Deterministic ORCA 7 compiler for code-neutral ``CalcIR``."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Sequence

from dft_utils.ir import CalcIR

from .parser import Atom, _is_basis_token, parse_input

_TASK_KEYWORDS = {
    "static": "", "relax_ions": "Opt", "relax_cell": "Opt",
    "freq": "Freq", "md": "MD",
}
_XC_KEYWORDS = {"pbe": "PBE", "pbe0": "PBE0", "r2scan": "r2SCAN", "hse06": "HSE06"}
_VDW_KEYWORDS = {"none": "", "d3": "D3", "d3bj": "D3BJ", "d4": "D4"}
_PROTECTED_OVERRIDES = {
    "xc", "method", "basis", "task", "opt", "freq", "charge", "multiplicity",
    "xyz", "xyzfile", "vdw", "d3", "d3bj", "d4", "spin", "pal", "nprocs",
    "maxcore", "scf", "code_native", "orca.inp", "input",
}
_CORE_SIMPLE = (
    {"opt", "optts", "freq", "numfreq", "sp", "md", "tightopt", "verytightopt",
     "pbe", "pbe0", "r2scan", "hse06", "d3", "d3bj", "d4"}
    | _PROTECTED_OVERRIDES
)


def _validate_overrides(overrides: dict[str, Any]) -> dict[str, Any]:
    for key in overrides:
        normalized = str(key).strip().lower()
        if normalized not in {"orca_simple", "nprocs", "maxcore"}:
            raise ValueError(
                f"ORCA override {key!r} is protected or unknown; allowed keys: "
                "orca_simple, nprocs, maxcore"
            )
    simple = overrides.get("orca_simple", [])
    if not isinstance(simple, (list, tuple)):
        raise ValueError("orca_simple override must be a list of ORCA keywords")
    for item in simple:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("orca_simple entries must be non-empty strings")
        token = item.strip()
        if token.lower() in _CORE_SIMPLE or re.match(
            r"^(def2|cc-|aug-cc|lanl|sarc|ma-def|zora-def|pcseg)", token, re.I
        ):
            raise ValueError(f"ORCA override keyword {token!r} would bypass protected intent")
        if any(char in token for char in "\n\r*%"):
            raise ValueError("orca_simple entries must be single-line keywords without block markers")
    return overrides


def _structure_from_ir(ir: CalcIR, calc_dir: Path,
                       structure: Sequence[Atom] | None) -> list[Atom]:
    if structure is not None:
        atoms = [atom if isinstance(atom, Atom) else Atom(*atom) for atom in structure]
        if not atoms:
            raise ValueError("structure must contain at least one atom")
        return atoms
    if ir.structure_ref:
        ref = Path(ir.structure_ref)
        candidates = [ref] if ref.is_absolute() else [calc_dir / ref, ref]
        for candidate in candidates:
            if candidate.is_file():
                if candidate.suffix.lower() == ".inp":
                    return parse_input(candidate).atoms
                from .parser import read_xyz_file
                return read_xyz_file(candidate)[0]
        raise ValueError(f"structure_ref does not exist: {ir.structure_ref!r}")
    existing = calc_dir / "orca.inp"
    if existing.is_file():
        atoms = parse_input(existing).atoms
        if atoms:
            return atoms
    raise ValueError("compile requires structure atoms, a valid structure_ref, or an existing orca.inp structure")


def _multiplicity(ir: CalcIR) -> int:
    spin = ir.physics.spin
    if spin.nupdown is None:
        return 1 if spin.mode in {"off", "soc"} else 2
    if spin.mode in {"off", "soc"} and spin.nupdown == 0:
        return 1
    # nupdown = N_alpha - N_beta = (multiplicity - 1) / 2.
    value = 2 * abs(float(spin.nupdown)) + 1
    rounded = round(value)
    if rounded < 1 or abs(value - rounded) > 1e-6:
        raise ValueError(f"spin.nupdown={spin.nupdown!r} does not correspond to an integer multiplicity")
    return rounded


def compile(ir: CalcIR, calc_dir: Path, *, input_name: str = "orca.inp",
            structure: Sequence[Atom] | None = None, nprocs: int | None = None,
            maxcore_mb: int | None = None) -> Path:
    """Compile typed intent into a deterministic ``orca.inp`` and return its path.

    ``ir.code_native`` is intentionally never read. Raw native snapshots must
    be restored through an explicit same-code workflow, not merged here.
    """
    calc_dir = Path(calc_dir)
    calc_dir.mkdir(parents=True, exist_ok=True)
    overrides = _validate_overrides(ir.overrides)
    try:
        task_keyword = _TASK_KEYWORDS[ir.task]
        xc_keyword = _XC_KEYWORDS[str(ir.physics.xc).lower()]
    except KeyError as exc:
        raise ValueError(f"unsupported ORCA calculation intent: {exc.args[0]!r}") from exc
    try:
        vdw_keyword = _VDW_KEYWORDS[ir.physics.vdw]
    except KeyError as exc:
        raise ValueError(f"unsupported ORCA dispersion method: {ir.physics.vdw!r}") from exc

    # Keep a basis set and native runtime/scf settings only from an explicit
    # same-code input. They are read from the parsed file, never code_native.
    basis = "def2-SVP"
    pal_nprocs = nprocs if nprocs is not None else overrides.get("nprocs")
    maxcore = maxcore_mb if maxcore_mb is not None else overrides.get("maxcore", 1000)
    max_iter = ir.physics.max_scf
    source_path = calc_dir / input_name
    if source_path.is_file():
        previous = parse_input(source_path)
        # Preserve the source basis on same-code recompilation. It is read
        # from the parsed input, never from a code_native restoration dict.
        for token in previous.simple:
            if _is_basis_token(token):
                basis = token
                break
        if previous.blocks.get("pal"):
            for line in previous.blocks["pal"]:
                match = re.search(r"\bnprocs\s+(\d+)", line, re.I)
                if match and pal_nprocs is None:
                    pal_nprocs = int(match.group(1))
        if previous.blocks.get("maxcore") and maxcore_mb is None and "maxcore" not in overrides:
            try:
                maxcore = int(previous.blocks["maxcore"][-1].split()[0])
            except (ValueError, IndexError):
                pass
        if previous.blocks.get("scf") and max_iter is None:
            for line in previous.blocks["scf"]:
                match = re.search(r"\bMaxIter\s+(\d+)", line, re.I)
                if match:
                    max_iter = int(match.group(1))
    if pal_nprocs is not None and int(pal_nprocs) <= 0:
        raise ValueError("nprocs must be a positive integer")
    simple = [xc_keyword, basis]
    if task_keyword:
        simple.append(task_keyword)
    if vdw_keyword:
        simple.append(vdw_keyword)
    if ir.physics.accuracy == "tight":
        simple.append("TightSCF")
        if ir.task.startswith("relax"):
            simple.append("TightOpt")
    simple.extend(overrides.get("orca_simple", []))
    lines = ["! " + " ".join(simple)]
    if pal_nprocs is not None:
        lines.extend(["", "%pal", f"  nprocs {int(pal_nprocs)}", "end"])
    lines.extend(["", "%maxcore", f"  {int(maxcore)}", "end"])
    if max_iter is not None:
        if int(max_iter) <= 0:
            raise ValueError("max_scf must be positive")
        lines.extend(["", "%scf", f"  MaxIter {int(max_iter)}", "end"])
    atoms = _structure_from_ir(ir, calc_dir, structure)
    charge = ir.physics.charge_q
    if float(charge).is_integer() is False:
        raise ValueError("ORCA charge_q must be an integer")
    lines.extend(["", f"* xyz {int(charge)} {_multiplicity(ir)}"])
    lines.extend(atom.as_xyz() for atom in atoms)
    lines.append("*")
    path = calc_dir / input_name
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
