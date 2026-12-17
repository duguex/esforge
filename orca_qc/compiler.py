"""Deterministic ORCA 7 compiler for code-neutral ``CalcIR``."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Sequence

from dft_utils.ir import CalcIR

from .parser import Atom, _NATIVE_BLOCK_NAMES, _XC_ALIASES, _is_basis_token, parse_input

_TASK_KEYWORDS = {
    "static": "", "relax_ions": "Opt", "relax_cell": "Opt",
    "freq": "Freq", "md": "MD", "hyperfine": "HFC", "zfs": "ZFS",
}
_XC_KEYWORDS = {
    "pbe": "PBE", "pbe0": "PBE0", "r2scan": "r2SCAN", "hse06": "HSE06",
    "rpbe": "RPBE", "blyp": "BLYP", "tpssh": "TPSSH", "m06l": "M06L",
    "r2scan_3c": "r2SCAN-3c", "b3lyp": "B3LYP", "pbeh3c": "PBEh-3c", "lda": "LDA",
    "wb97x_d3": "wB97X-D3", "wb97x_d4": "wB97X-D4",
    "b2plyp": "B2PLYP", "pwpb95": "PWPB95", "dsd_pbeb95": "DSD-PBEB95",
    "dlpno_ccsd_t": "DLPNO-CCSD(T)", "dlpno_ccsd_t1": "DLPNO-CCSD(T1)",
    "nevpt2": "NEVPT2", "casscf": "CASSCF",
}
# Native simple-input flags that may be restored losslessly alongside typed
# intent. Core task/method/basis keywords are reconstructed from the IR instead.
_RESTORABLE_SIMPLE = {
    "uks", "uhf", "rks", "rhf", "rijcosx", "rijk", "ri-jk", "ri-mp2",
    "ri-mp2rijk", "tddft", "eprnmr", "slowconv", "loosescf", "normalconv",
    "veryslowconv", "verystrongscf", "strongscf", "smallscf", "normalscf",
}
_VDW_KEYWORDS = {"none": "", "d3": "D3", "d3bj": "D3BJ", "d4": "D4"}
_PROTECTED_OVERRIDES = {
    "xc", "method", "basis", "task", "opt", "freq", "charge", "multiplicity",
    "xyz", "xyzfile", "vdw", "d3", "d3bj", "d4", "spin", "pal", "nprocs",
    "maxcore", "scf", "code_native", "orca.inp", "input",
}
_CORE_SIMPLE = (
    {"opt", "optts", "freq", "numfreq", "sp", "md", "tightopt", "verytightopt",
     "pbe", "pbe0", "r2scan", "hse06", "d3", "d3bj", "d4",
     "b3lyp", "wb97x-d3", "wb97x-d4", "b2plyp", "pwpb95", "dsd-pbeb95",
     "dlpno-ccsd(t)", "dlpno-ccsd(t1)", "nevpt2", "sc-nevpt2", "fic-nevpt2",
     "dlpno-nevpt2", "casscf", "uks", "uhf", "hfc", "zfs"}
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


def _native_snapshot(ir: CalcIR) -> dict[str, Any]:
    """Return validated ORCA-owned restoration data, never overrides.

    The nested snapshot is treated as untrusted input: only known scientific
    block names and non-core simple tokens are accepted, and block terminators
    or section markers cannot escape their block.
    """
    raw = ir.code_native.orca_qc
    if not isinstance(raw, Mapping):
        raise ValueError("code_native.orca_qc must be a mapping")
    return raw


def _native_simple_tokens(native: dict[str, Any], multiplicity: int, basis: str) -> list[str]:
    source = native.get("simple", [])
    if not isinstance(source, (list, tuple)):
        raise ValueError("code_native.orca_qc.simple must be a list")
    restored: list[str] = []
    for value in source:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("code_native.orca_qc.simple entries must be non-empty strings")
        token = value.strip()
        low = token.lower()
        if low in _XC_ALIASES:
            # Preserve method spellings such as SC-NEVPT2 vs FIC-NEVPT2.
            restored.append(token)
        elif low in _RESTORABLE_SIMPLE and low not in {"uks", "uhf"}:
            restored.append(token)
        elif low in {"uks", "uhf"} and multiplicity > 1:
            restored.append(token)
        elif _is_basis_token(token) and token != basis and not re.search(r"\s", token):
            # Explicit /J, /C, /JK and AutoAux slots are method-level input.
            restored.append(token)
    return restored


def _native_blocks(native: dict[str, Any], *, post_coords: bool = False) -> list[str]:
    raw = native.get("blocks", {})
    if not isinstance(raw, Mapping):
        raise ValueError("code_native.orca_qc.blocks must be a mapping")
    lines: list[str] = []
    for name, body in raw.items():
        low = str(name).lower()
        if low not in _NATIVE_BLOCK_NAMES or low in {"pal", "maxcore", "scf"}:
            continue
        if (low == "eprnmr") != post_coords:
            continue
        if not isinstance(body, (list, tuple)) or any(not isinstance(line, str) for line in body):
            raise ValueError(f"native ORCA block %{low} must contain text lines")
        # The parser stores the original block header as the first line.
        body = list(body)
        if body and body[0].strip().lower() == low:
            body.pop(0)
        lines.extend(["", f"%{low}"])
        for line in body:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.lower() == "end" or line.startswith(("!", "*", "%")):
                raise ValueError(f"native ORCA block %{low} contains an invalid section marker")
            lines.append("  " + line)
        lines.append("end")
    return lines


def compile(ir: CalcIR, calc_dir: Path, *, input_name: str = "orca.inp",
            structure: Sequence[Atom] | None = None, nprocs: int | None = None,
            maxcore_mb: int | None = None) -> Path:
    """Compile typed intent into a deterministic ``orca.inp`` and return its path.

    Only ``code_native.orca_qc`` is read, and only for validated same-code
    restoration. VASP/OpenMX snapshots and compile ``overrides`` remain
    isolated from each other and are never merged.
    """
    calc_dir = Path(calc_dir)
    calc_dir.mkdir(parents=True, exist_ok=True)
    overrides = _validate_overrides(ir.overrides)
    native = _native_snapshot(ir)
    multiplicity = _multiplicity(ir)
    try:
        task_keyword = _TASK_KEYWORDS[ir.task]
        xc_keyword = _XC_KEYWORDS[str(ir.physics.xc).lower()]
    except KeyError as exc:
        raise ValueError(f"unsupported ORCA calculation intent: {exc.args[0]!r}") from exc
    try:
        vdw_keyword = _VDW_KEYWORDS[ir.physics.vdw]
    except KeyError as exc:
        raise ValueError(f"unsupported ORCA dispersion method: {ir.physics.vdw!r}") from exc

    # Keep a basis set and native runtime/scf settings from typed intent or an
    # explicit same-code snapshot/source. They are never compile overrides.
    basis = native.get("basis", "def2-SVP")
    if (not isinstance(basis, str) or not _is_basis_token(basis)
            or re.search(r"\s", basis)):
        raise ValueError("code_native.orca_qc.basis must be an ORCA basis-set keyword")
    pal_nprocs = nprocs if nprocs is not None else overrides.get("nprocs")
    maxcore = maxcore_mb if maxcore_mb is not None else overrides.get("maxcore")
    if maxcore is None:
        raw_mc = native.get("blocks", {}).get("maxcore", [])
        if isinstance(raw_mc, (list, tuple)):
            for line in reversed(raw_mc):
                tokens = str(line).split()
                if tokens and tokens[0].lower() == "maxcore":
                    tokens = tokens[1:]
                if tokens:
                    try:
                        maxcore = int(tokens[0])
                        break
                    except ValueError:
                        pass
    if maxcore is None:
        maxcore = 1000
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
            for line in reversed(previous.blocks["maxcore"]):
                tokens = line.split()
                if tokens and tokens[0].lower() == "maxcore":
                    tokens = tokens[1:]
                if tokens:
                    try:
                        maxcore = int(tokens[0])
                        break
                    except ValueError:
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
    restored = _native_simple_tokens(native, multiplicity, basis)
    xc_name = str(ir.physics.xc).lower()
    original_method = next(
        (token for token in restored if _XC_ALIASES.get(token.lower()) == xc_name),
        xc_keyword,
    )
    simple[0] = original_method
    restored = [token for token in restored if _XC_ALIASES.get(token.lower()) != xc_name]
    simple.extend(restored)
    simple.extend(overrides.get("orca_simple", []))
    lines = ["! " + " ".join(simple)]
    if pal_nprocs is not None:
        lines.extend(["", "%pal", f"  nprocs {int(pal_nprocs)}", "end"])
    lines.extend(["", f"%maxcore {int(maxcore)}"])
    lines.extend(_native_blocks(native, post_coords=False))
    if max_iter is not None:
        if int(max_iter) <= 0:
            raise ValueError("max_scf must be positive")
        lines.extend(["", "%scf", f"  MaxIter {int(max_iter)}", "end"])
    atoms = _structure_from_ir(ir, calc_dir, structure)
    charge = ir.physics.charge_q
    if float(charge).is_integer() is False:
        raise ValueError("ORCA charge_q must be an integer")
    lines.extend(["", f"* xyz {int(charge)} {multiplicity}"])
    lines.extend(atom.as_xyz() for atom in atoms)
    lines.append("*")
    lines.extend(_native_blocks(native, post_coords=True))
    path = calc_dir / input_name
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
