"""Parse ORCA 7 simple-input files into the cross-code ``CalcIR``.

This is a deterministic structural parser, not an ORCA execution frontend.
Unknown keywords are retained in ``provenance.unmapped`` and native blocks
are recorded only as a read-only provenance snapshot, never compile input.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dft_utils.ir import CalcIR


_XC_ALIASES = {
    "pbe": "pbe", "pbe0": "pbe0", "rpbe": "rpbe", "b-lyp": "blyp",
    "blyp": "blyp", "tpssh": "tpssh", "m06l": "m06l", "r2scan": "r2scan",
    "r2scan-3c": "r2scan_3c", "hse06": "hse06", "b3lyp": "b3lyp",
    "pbeh3c": "pbeh3c", "lda": "lda",
}
_TASK_ALIASES = {
    "opt": "relax_ions", "optts": "relax_ions", "freq": "freq",
    "numfreq": "freq", "tightopt": "relax_ions", "verytightopt": "relax_ions",
    "sp": "static", "md": "md",
}
_VDW_ALIASES = {"d3": "d3", "d3bj": "d3bj", "d4": "d4"}
_TIGHT_TOKENS = {"tightscf", "tightopt", "verytightscf", "verytightopt"}
_NATIVE_BLOCK_NAMES = {"pal", "maxcore", "scf", "geom", "md", "freq", "basis", "cpcm"}


@dataclass
class Atom:
    symbol: str
    x: float
    y: float
    z: float

    def as_xyz(self) -> str:
        return f"{self.symbol:2s} {self.x: .12f} {self.y: .12f} {self.z: .12f}"


@dataclass
class OrcaInput:
    simple: list[str] = field(default_factory=list)
    blocks: dict[str, list[str]] = field(default_factory=dict)
    atoms: list[Atom] = field(default_factory=list)
    charge: int | None = None
    multiplicity: int | None = None
    xyz_file: str | None = None
    source: str | None = None


def _parse_atom_line(line: str, lineno: int) -> Atom:
    fields = line.split()
    if len(fields) < 4:
        raise ValueError(f"line {lineno}: expected '<element> x y z', got {line!r}")
    symbol = fields[0].strip().capitalize()
    if not re.fullmatch(r"[A-Z][a-z]?", symbol):
        raise ValueError(f"line {lineno}: invalid element {fields[0]!r}")
    try:
        coords = [float(value) for value in fields[1:4]]
    except ValueError as exc:
        raise ValueError(f"line {lineno}: invalid Cartesian coordinate") from exc
    return Atom(symbol, *coords)


def _resolve_xyz(path: Path, root: Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else root / candidate


def read_xyz_file(path: Path) -> tuple[list[Atom], int, int]:
    """Read a local XYZ file (atom count + comment + coordinates)."""
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 3:
        raise ValueError(f"XYZ file {path} must contain an atom count, comment and coordinates")
    try:
        count = int(lines[0].strip())
    except ValueError as exc:
        raise ValueError(f"XYZ file {path}: first line must be an atom count") from exc
    if count <= 0 or len(lines) < count + 2:
        raise ValueError(f"XYZ file {path}: atom count {count} does not match available coordinates")
    atoms = [_parse_atom_line(line, i + 3) for i, line in enumerate(lines[2:count + 2])]
    return atoms, 0, 1


def parse_input_text(text: str, *, source: str | Path | None = None,
                     xyz_root: Path | None = None) -> OrcaInput:
    """Parse ORCA ``!``/``%``/``*`` syntax without executing ORCA."""
    result = OrcaInput(source=str(source) if source is not None else None)
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        raw = lines[i]
        stripped = raw.strip()
        i += 1
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("!"):
            # A second ! line is legal continuation of the simple input.
            result.simple.extend(stripped.lstrip("!").strip().split())
            continue
        if stripped.startswith("%"):
            parts = stripped[1:].split(None, 1)
            name = parts[0].lower() if parts else ""
            if not name:
                raise ValueError(f"line {i}: malformed '%' block")
            if name not in _NATIVE_BLOCK_NAMES:
                raise ValueError(f"line {i}: unsupported ORCA block '%{name}'")
            body: list[str] = []
            while i < len(lines):
                line = lines[i].strip()
                i += 1
                if line.lower() == "end":
                    break
                if line and not line.startswith("#"):
                    body.append(line)
            else:
                raise ValueError(f"unterminated '%{name}' block")
            result.blocks.setdefault(name, []).append(stripped[1:])
            result.blocks[name].extend(body)
            continue
        if stripped.startswith("*"):
            parts = stripped[1:].split()
            if not parts or parts[0].lower() not in {"xyz", "xyzfile"}:
                raise ValueError(f"line {i}: expected '* xyz' or '* xyzfile'")
            kind = parts[0].lower()
            if result.atoms or result.xyz_file or result.charge is not None:
                raise ValueError(f"line {i}: multiple coordinate blocks are not supported")
            if len(parts) < 3:
                raise ValueError(f"line {i}: '* {kind}' requires charge and multiplicity")
            try:
                result.charge, result.multiplicity = int(parts[1]), int(parts[2])
            except ValueError as exc:
                raise ValueError(f"line {i}: charge and multiplicity must be integers") from exc
            if kind == "xyzfile":
                if len(parts) < 4:
                    raise ValueError(f"line {i}: '* xyzfile' requires a filename")
                result.xyz_file = parts[3]
                # Charge/multiplicity come from the block header, not the XYZ comment.
                atoms, _, _ = read_xyz_file(_resolve_xyz(parts[3], Path(xyz_root or ".")))
                result.atoms = atoms
            else:
                coords: list[str] = []
                while i < len(lines):
                    line = lines[i].strip()
                    if line.lower() == "*":
                        i += 1
                        break
                    if line and not line.startswith("#"):
                        coords.append(lines[i])
                    i += 1
                else:
                    raise ValueError("unterminated '* xyz' coordinate block")
                result.atoms = [_parse_atom_line(line, i - len(coords) + n + 1)
                                for n, line in enumerate(coords)]
                if not result.atoms:
                    raise ValueError("'* xyz' coordinate block is empty")
    return result


def parse_input(path: str | Path) -> OrcaInput:
    path = Path(path)
    return parse_input_text(path.read_text(encoding="utf-8"), source=path, xyz_root=path.parent)


def _tokens_match(token: str, candidates: set[str]) -> bool:
    return token.lower() in candidates


def _is_basis_token(token: str) -> bool:
    low = token.lower()
    return bool(re.match(r"^(def2|cc-|aug-cc|lanl|sarc|ma-def|zora-def|pcseg|def-|sto|dunn|m02|m06|6-31|loose)", low)
                or low in {"svp", "tzvp", "dz", "tz", "qz", "minis"})


def decompile(calc_dir: Path, input_name: str = "orca.inp", **kwargs: Any) -> CalcIR:
    """Extract code-neutral calculation intent from ``orca.inp``.

    Extra keyword arguments are accepted for plugin API symmetry and ignored.
    Native ``%`` blocks are snapshotted in provenance, never emitted as
    compiler overrides. ``structure_ref`` points at the inline structure only
    when the original file is available; coordinates remain in the source.
    """
    calc_dir = Path(calc_dir)
    path = calc_dir / input_name
    parsed = parse_input(path)
    xc = "pbe"
    vdw = "none"
    task = "static"
    basis: str | None = None
    extras: list[str] = []
    accuracy = "tight" if any(_tokens_match(t, _TIGHT_TOKENS) for t in parsed.simple) else "standard"
    for token in parsed.simple:
        low = token.lower()
        if low in _XC_ALIASES:
            xc = _XC_ALIASES[low]
        elif low in _TASK_ALIASES:
            new_task = _TASK_ALIASES[low]
            if task != "static" and new_task != task:
                raise ValueError(f"conflicting ORCA tasks: {task} and {new_task}")
            task = new_task
        elif low in _VDW_ALIASES:
            new_vdw = _VDW_ALIASES[low]
            if vdw != "none" and new_vdw != vdw:
                raise ValueError(f"conflicting ORCA dispersion methods: {vdw} and {new_vdw}")
            vdw = new_vdw
        elif low in _TIGHT_TOKENS or low in {"smallscf", "normalscf", "strongscf"}:
            continue
        elif basis is None and _is_basis_token(token):
            basis = token
        else:
            extras.append(token)
    mult = parsed.multiplicity if parsed.multiplicity is not None else 1
    spin_mode = "off" if mult == 1 else "collinear"
    provenance_notes = []
    if extras:
        provenance_notes.append("unmapped ORCA simple-input tokens: " + " ".join(extras))
    if parsed.blocks:
        provenance_notes.append("ORCA native snapshot (provenance only): " +
                                json.dumps(parsed.blocks, sort_keys=True, ensure_ascii=False))
    if basis:
        provenance_notes.append("ORCA basis set: " + basis)
    return CalcIR.model_validate({
        "schema": "dft_calc_ir", "version": "0.4.0", "system": path.stem,
        "task": task, "structure_ref": str(path) if parsed.atoms else parsed.xyz_file,
        "physics": {
            "xc": xc, "vdw": vdw, "charge_q": float(parsed.charge or 0),
            "spin": {"mode": spin_mode, "nupdown": (mult - 1) / 2},
            "accuracy": accuracy,
        },
        "provenance": {
            "source_code": "orca_qc",
            "unmapped": extras,
            "notes": provenance_notes,
        },
    })
