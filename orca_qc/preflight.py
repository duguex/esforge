"""Static physical and syntax preflight for ORCA 7 inputs."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from dft_utils.elements import ATOMIC_NUMBERS as _ATOMIC_NUMBERS
from .parser import OrcaInput, _is_basis_token, parse_input, parse_input_text

_METHODS = {
    "pbe", "pbe0", "r2scan", "hse06", "rpbe", "b3lyp", "tpssh", "m06l",
    "blyp", "b-lyp", "lda", "wb97x-d3", "wb97x-d4", "b2plyp", "pwpb95",
    "dsd-pbeb95", "dlpno-ccsd(t)", "dlpno-ccsd(t1)", "casscf", "nevpt2",
    "sc-nevpt2", "fic-nevpt2", "dlpno-nevpt2",
}
_DOUBLE_HYBRIDS = {"b2plyp", "pwpb95", "dsd-pbeb95"}
_DLPNO_METHODS = {"dlpno-ccsd(t)", "dlpno-ccsd(t1)"}
_NEVPT2_METHODS = {"nevpt2", "sc-nevpt2", "fic-nevpt2", "dlpno-nevpt2"}
_TASKS = {"opt", "optts", "freq", "numfreq", "sp", "md", "hfc", "zfs"}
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
        tokens = line.split()
        if not tokens:
            continue
        if tokens[0].lower() == "maxcore":
            tokens = tokens[1:]
        if not tokens:
            continue
        try:
            maxcore = int(tokens[0])
        except ValueError:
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
        raw_budget = os.environ.get("ORCA_MAX_TOTAL_MB", "128000")
        try:
            budget = int(raw_budget)
        except ValueError:
            budget = 128000
            warnings.append("ORCA_MAX_TOTAL_MB must be an integer; using 128000 MB default")
        if budget <= 0:
            budget = 128000
            warnings.append("ORCA_MAX_TOTAL_MB must be positive; using 128000 MB default")
        summary["max_total_mb"] = budget
        if nprocs is not None and nprocs > 0:
            total = nprocs * maxcore
            summary["requested_total_mb"] = total
            if total > budget:
                errors.append(
                    f"%pal nprocs ({nprocs}) * %maxcore ({maxcore} MB) requests "
                    f"{total} MB total, exceeding ORCA_MAX_TOTAL_MB={budget} MB; "
                    f"reduce %maxcore to at most {budget // nprocs} MB per rank"
                )


def _simple_flags(parsed: OrcaInput) -> dict[str, str]:
    """Normalize relevant simple-input flags, retaining RI spelling variants."""
    flags: dict[str, str] = {}
    for token in parsed.simple:
        low = token.lower()
        if low in {"rijk", "ri-jk"}:
            flags["rijk"] = token
        elif low == "ri-mp2":
            flags["rimp2"] = token
        elif low == "ri-mp2rijk":
            flags["rimp2"] = token
            flags["rijk"] = token
        else:
            flags[low] = token
    return flags


def _auxiliary_basis_checks(parsed: OrcaInput, flags: dict[str, str],
                            errors: list[str],
                            suggestions: list[dict[str, str]]) -> None:
    tokens = [token.lower() for token in parsed.simple]
    bases = [token for token in parsed.simple if _is_basis_token(token)]
    joined = " ".join(tokens)
    has_autoaux = "autoaux" in tokens or "newauxj" in joined or "newauxjk" in joined
    # ORCA's attached /J, /JK and /C slots are explicit auxiliary selections.
    has_j = has_autoaux or any(
        re.search(r"/j(?:k)?$", basis) for basis in bases
    ) or any(re.search(r"/(?:j|jk)$", token) for token in tokens)
    has_c = has_autoaux or any(re.search(r"/c$", token) for token in tokens)
    checks: list[tuple[bool, str]] = []
    if "rijcosx" in flags:
        checks.append((has_j, "RIJCOSX"))
    if "rijk" in flags:
        checks.append((has_j, "RI-JK/RIJK"))
    if "rimp2" in flags:
        checks.append((has_c, "RI-MP2"))
    if _DOUBLE_HYBRIDS & flags.keys() or _DLPNO_METHODS & flags.keys():
        checks.append((has_c, flags.get("method", "correlated method") if "method" in flags
                       else next(iter((_DOUBLE_HYBRIDS | _DLPNO_METHODS) & flags.keys()))))
    for present, method in checks:
        if present:
            continue
        errors.append(
            f"{method} requires an explicit auxiliary basis: use AutoAux, a /J or /JK "
            "slot for RIJCOSX/RI-JK, or a /C slot for MP2/double-hybrid/DLPNO correlation"
        )
        suggestions.append({
            "code": "ORCA_MISSING_AUX_BASIS",
            "fix_hint": f"Add AutoAux or the matching auxiliary basis for {method} to '!'.",
            "suggested_command": "! " + " ".join(parsed.simple) + " AutoAux",
        })


def _active_space_and_spin_checks(parsed: OrcaInput, flags: dict[str, str],
                                  warnings: list[str], suggestions: list[dict[str, str]]) -> None:
    methods = flags.keys() & _METHODS
    casscf_body = "\n".join(parsed.blocks.get("casscf", [])).lower()
    pt_in_block = bool(re.search(r"\bptmethod\s+(?:sc|fic|dlpno)[_-]nevpt2\b", casscf_body))
    needs_active = bool(methods & ({"casscf"} | _NEVPT2_METHODS)) or pt_in_block
    if needs_active:
        missing = [key for key in ("nel", "norb")
                   if not re.search(rf"^\s*{key}\s*(?:=\s*)?[1-9]\d*\b", casscf_body, re.M)]
        if "casscf" not in parsed.blocks:
            missing.append("%casscf block")
        if missing:
            method = ("NEVPT2" if pt_in_block else
                      next(iter(methods), "NEVPT2"))
            warnings.append(
                f"{method} needs a %casscf active space; missing " + ", ".join(missing)
            )
            suggestions.append({
                "code": "ORCA_MISSING_ACTIVE_SPACE",
                "fix_hint": "Define %casscf with positive integer nel and norb matching the active space.",
                "suggested_command": "%casscf\n  nel <active electrons>\n  norb <active orbitals>\nend",
            })
    if parsed.multiplicity == 1 and ({"uks", "uhf"} & flags.keys()):
        warnings.append("UKS/UHF with multiplicity 1 is a closed-shell input; use RKS/RHF or remove UKS/UHF")
    hfc = "hfc" in flags or "zfs" in flags
    if hfc:
        eprnmr = "\n".join(parsed.blocks.get("eprnmr", [])).lower()
        if not eprnmr:
            warnings.append(
                "HFC/ZFS requested without %eprnmr; add Nuclei selections for HFC (aiso/adip/aorb) "
                "or D/DSOC/DTensor for ZFS to request the desired tensors"
            )
            suggestions.append({
                "code": "ORCA_MISSING_EPRNMR",
                "fix_hint": "Add %eprnmr Nuclei = all { aiso, adip } for HFC or D/DSOC/DTensor for ZFS.",
                "suggested_command": "%eprnmr\n  Nuclei = all { aiso, adip }\nend",
            })
        basis_text = " ".join(parsed.simple).lower()
        recommended = re.search(r"(?:pch-|epr-ii|epr-iii|dkh|zora|sarc-zora|zora-def2)", basis_text)
        relativistic = bool(re.search(r"\b(?:dkh|zora)\b", basis_text)) or any(
            re.search(r"\b(?:dkh|zora)\b", line.lower())
            for line in parsed.blocks.get("rel", [])
        )
        if not recommended:
            warnings.append(
                "HFC/ZFS sensitivity: prefer a core-property/relativistic basis such as pcH-*, "
                "EPR-II/EPR-III, or DKH/ZORA-adapted basis and verify spin-orbit/core effects"
            )
        elif not relativistic:
            warnings.append("HFC/ZFS requested: consider DKH or ZORA scalar relativity with the selected basis")


def run_preflight(calc_dir: Path, input_name: str = "orca.inp", **kwargs: Any) -> dict[str, Any]:
    """Return a structured preflight report without executing ORCA.

    Checks coordinate presence, integer charge/multiplicity, electron-count
    parity, simple-input task/method consistency and resource declarations.
    """
    calc_dir = Path(calc_dir)
    errors: list[str] = []
    warnings: list[str] = []
    suggestions: list[dict[str, str]] = []
    summary: dict[str, Any] = {}
    raw_text = ""
    try:
        raw_text = (calc_dir / input_name).read_text(encoding="utf-8")
        parsed = parse_input_text(raw_text, source=calc_dir / input_name, xyz_root=calc_dir)
    except (OSError, ValueError) as exc:
        errors.append(str(exc))
        parsed = None
    if parsed is not None:
        if not parsed.atoms:
            errors.append("missing '* xyz' or '* xyzfile' coordinate block")
        if parsed.blocks.get("eprnmr"):
            eprnmr_body = "\n".join(parsed.blocks["eprnmr"]).lower()
            if "nuclei" in eprnmr_body:
                epr_pos = re.search(r"^\s*%eprnmr\b", raw_text, re.I | re.M)
                xyz_pos = re.search(r"^\s*\*\s*(?:xyz|xyzfile)\b", raw_text, re.I | re.M)
                if epr_pos and xyz_pos and epr_pos.start() < xyz_pos.start():
                    errors.append(
                        "%eprnmr block with Nuclei must appear after '* xyz'/'* xyzfile' coordinates in ORCA 7"
                    )
                    suggestions.append({
                        "code": "ORCA_EPRNMR_BEFORE_COORDS",
                        "fix_hint": "Move the %eprnmr block below the '* xyz ... *' coordinate block.",
                    })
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
        flags = _simple_flags(parsed)
        summary["method"] = next((token for token in parsed.simple if token.lower() in _METHODS), None)
        _auxiliary_basis_checks(parsed, flags, errors, suggestions)
        # Catch NewECP statements missing their closing `end` (fatal ORCA 7 parser error).
        for line in parsed.blocks.get("basis", []):
            stripped = line.split("#", 1)[0].strip()
            if re.match(r"^newecp\b", stripped, re.IGNORECASE) and not re.search(r"\bend\s*$", stripped, re.IGNORECASE):
                errors.append(
                    f"unclosed NewECP statement in %basis: {stripped!r}"
                )
                suggestions.append({
                    "code": "ORCA_UNCLOSED_NEWECP",
                    "fix_hint": "Close each NewECP statement inside %basis with 'end', e.g. `NewECP Pt \"def2-ECP\" end` (or omit NewECP since def2-* auto-assigns ECPs).",
                })
        _active_space_and_spin_checks(parsed, flags, warnings, suggestions)
        # A basis is optional in ORCA, but conflicting repeated basis tokens
        # should be visible rather than silently resolved by the executable.
        basis_like = [
            token for token in parsed.simple
            if token.lower().startswith(("def2", "cc-", "aug-cc"))
            and not re.search(r"/(?:c|j|jk)$", token.lower())
        ]
        if len(set(basis_like)) > 1:
            errors.append("conflicting basis-set keywords: " + ", ".join(basis_like))
    summary["atom_count"] = len(parsed.atoms) if parsed is not None else 0
    report: dict[str, Any] = {
        "ok": not errors, "errors": errors, "warnings": warnings, "summary": summary,
    }
    if suggestions:
        report["suggestions"] = suggestions
    return report
