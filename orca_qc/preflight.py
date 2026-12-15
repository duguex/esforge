"""Static physical and syntax preflight for ORCA 7 inputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .parser import OrcaInput, parse_input, parse_input_text

# IUPAC atomic numbers for elements 1..118; used only for electron parity.
_ATOMIC_NUMBERS = {
    "H": 1, "He": 2, "Li": 3, "Be": 4, "B": 5, "C": 6, "N": 7, "O": 8,
    "F": 9, "Ne": 10, "Na": 11, "Mg": 12, "Al": 13, "Si": 14, "P": 15,
    "S": 16, "Cl": 17, "Ar": 18, "K": 19, "Ca": 20, "Sc": 21, "Ti": 22,
    "V": 23, "Cr": 24, "Mn": 25, "Fe": 26, "Co": 27, "Ni": 28, "Cu": 29,
    "Zn": 30, "Ga": 31, "Ge": 32, "As": 33, "Se": 34, "Br": 35, "Kr": 36,
    "Rb": 37, "Sr": 38, "Y": 39, "Zr": 40, "Nb": 41, "Mo": 42, "Tc": 43,
    "Ru": 44, "Rh": 45, "Pd": 46, "Ag": 47, "Cd": 48, "In": 49, "Sn": 50,
    "Sb": 51, "Te": 52, "I": 53, "Xe": 54, "Cs": 55, "Ba": 56, "La": 57,
    "Ce": 58, "Pr": 59, "Nd": 60, "Pm": 61, "Sm": 62, "Eu": 63, "Gd": 64,
    "Tb": 65, "Dy": 66, "Ho": 67, "Er": 68, "Tm": 69, "Yb": 70, "Lu": 71,
    "Hf": 72, "Ta": 73, "W": 74, "Re": 75, "Os": 76, "Ir": 77, "Pt": 78,
    "Au": 79, "Hg": 80, "Tl": 81, "Pb": 82, "Bi": 83, "Po": 84, "At": 85,
    "Rn": 86, "Fr": 87, "Ra": 88, "Ac": 89, "Th": 90, "Pa": 91, "U": 92,
    "Np": 93, "Pu": 94, "Am": 95, "Cm": 96, "Bk": 97, "Cf": 98, "Es": 99,
    "Fm": 100, "Md": 101, "No": 102, "Lr": 103, "Rf": 104, "Db": 105,
    "Sg": 106, "Bh": 107, "Hs": 108, "Mt": 109, "Ds": 110, "Rg": 111,
    "Cn": 112, "Nh": 113, "Fl": 114, "Mc": 115, "Lv": 116, "Ts": 117,
    "Og": 118,
}
_METHODS = {
    "pbe", "pbe0", "r2scan", "hse06", "rpbe", "b3lyp", "tpssh", "m06l",
    "blyp", "b-lyp", "lda",
}
_TASKS = {"opt", "optts", "freq", "numfreq", "sp", "md"}
_DISPERSION = {"d3", "d3bj", "d4"}


def _unique_conflicts(tokens: list[str], group: set[str], label: str) -> list[str]:
    seen: list[str] = []
    for token in tokens:
        low = token.lower()
        if low in group and low not in seen:
            seen.append(low)
    if len(seen) > 1:
        return [f"conflicting {label} keywords: {', '.join(seen)}"]
    return []


def _runtime_settings(parsed: OrcaInput, errors: list[str], warnings: list[str],
                      summary: dict[str, Any]) -> None:
    nprocs: int | None = None
    maxcore: int | None = None
    for line in parsed.blocks.get("pal", []):
        parts = line.split()
        for index, part in enumerate(parts[:-1]):
            if part.lower() == "nprocs":
                try:
                    nprocs = int(parts[index + 1])
                except ValueError:
                    errors.append("%pal nprocs must be a positive integer")
    for line in parsed.blocks.get("maxcore", []):
        if line.strip().lower() == "maxcore":
            continue
        try:
            maxcore = int(line.split()[0])
        except (ValueError, IndexError):
            errors.append("%maxcore requires an integer memory value in MB")
    if nprocs is not None:
        summary["nprocs"] = nprocs
        if nprocs <= 0:
            errors.append("%pal nprocs must be greater than zero")
    if maxcore is not None:
        summary["maxcore_mb"] = maxcore
        if maxcore <= 0:
            errors.append("%maxcore must be greater than zero")
        elif maxcore < 500:
            warnings.append(f"%maxcore {maxcore} MB is low; consider at least 500 MB")
        elif maxcore > 64000:
            warnings.append(f"%maxcore {maxcore} MB exceeds 64000 MB; verify per-node memory")


def run_preflight(calc_dir: Path, input_name: str = "orca.inp", **kwargs: Any) -> dict[str, Any]:
    """Return a structured preflight report without executing ORCA.

    Checks coordinate presence, integer charge/multiplicity, electron-count
    parity, simple-input task/method consistency and resource declarations.
    """
    calc_dir = Path(calc_dir)
    errors: list[str] = []
    warnings: list[str] = []
    summary: dict[str, Any] = {}
    try:
        parsed = parse_input_text((calc_dir / input_name).read_text(encoding="utf-8"),
                                  source=calc_dir / input_name, xyz_root=calc_dir)
    except (OSError, ValueError) as exc:
        errors.append(str(exc))
        parsed = None
    if parsed is not None:
        if not parsed.atoms:
            errors.append("missing '* xyz' or '* xyzfile' coordinate block")
        if parsed.charge is None:
            errors.append("missing integer charge in coordinate block")
        else:
            summary["charge"] = parsed.charge
        if parsed.multiplicity is None:
            errors.append("missing integer multiplicity in coordinate block")
        else:
            summary["multiplicity"] = parsed.multiplicity
            if parsed.multiplicity < 1:
                errors.append("multiplicity must be at least 1")
        if parsed.atoms and parsed.charge is not None and parsed.multiplicity is not None:
            unknown = sorted({atom.symbol for atom in parsed.atoms if atom.symbol not in _ATOMIC_NUMBERS})
            if unknown:
                errors.append("cannot determine atomic number for: " + ", ".join(unknown))
            else:
                neutral_z = sum(_ATOMIC_NUMBERS[atom.symbol] for atom in parsed.atoms)
                electrons = neutral_z - parsed.charge
                unpaired = parsed.multiplicity - 1
                summary.update({"neutral_electrons": neutral_z, "electrons": electrons,
                                "unpaired_electrons": unpaired})
                if electrons < 0:
                    errors.append("charge removes more electrons than the structure contains")
                elif parsed.multiplicity >= 1 and (electrons - unpaired) % 2:
                    errors.append(
                        f"electron-count parity mismatch: {electrons} electrons require "
                        f"odd multiplicity, got {parsed.multiplicity}"
                    )
        _runtime_settings(parsed, errors, warnings, summary)
        if not parsed.simple:
            errors.append("missing '!' simple-input line")
        errors.extend(_unique_conflicts(parsed.simple, _METHODS, "XC/method"))
        errors.extend(_unique_conflicts(parsed.simple, _TASKS, "task"))
        errors.extend(_unique_conflicts(parsed.simple, _DISPERSION, "dispersion"))
        # A basis is optional in ORCA, but conflicting repeated basis tokens
        # should be visible rather than silently resolved by the executable.
        basis_like = [t for t in parsed.simple if t.lower().startswith(("def2", "cc-", "aug-cc"))]
        if len(set(basis_like)) > 1:
            errors.append("conflicting basis-set keywords: " + ", ".join(basis_like))
    summary["atom_count"] = len(parsed.atoms) if parsed is not None else 0
    return {"ok": not errors, "errors": errors, "warnings": warnings, "summary": summary}
