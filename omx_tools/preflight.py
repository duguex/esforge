"""Layer 2: Deterministic cross-file OpenMX invariant preflight checker.

Mirrors :mod:`vasp_guard.preflight`: read-only, deterministic, fail-closed on
missing/unsupported facts, returning::

    {"ok": bool, "errors": [...], "warnings": [...], "summary": {...}}

Checks (Issue #26 / Phase 2):
- XC representability: ``pbesol`` / ``GGA-PBeSol`` → ``XC_PBESOL_UNSUPPORTED``
  (OpenMX ``scf.XcType`` supports only ``LDA|LSDA-CA|LSDA-PW|GGA-PBE``).
- DFT+U representability: ``LDAUTYPE=2`` (Dudarev) → ``scf.Hubbard.U on``,
  ``scf.DFTU.Type 1`` and consistent ``<Hubbard.U.values>`` (U_eff = U - J).
- MAGMOM: atom count, coordinate spin columns 6/7, ``moment = up - down``,
  ``up + down = valence electron count`` and ``scf.SpinPolarization On``.
- SIGMA (eV) → ``scf.ElectronicTemperature`` (K) consistency via
  ``SIGMA / 8.617333262e-5``.
- ``DATA.PATH`` / ``VPS`` / ``PAO`` basis files and template validity.
"""

from __future__ import annotations

import json
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from omx_tools.mapping import (
    ELEMENTS_PER_ORB,
    KB_EV_PER_K,
    VALID_OPENMX_XC,
    _xc_from_gga,
    expand_magmom_for_atoms,
    parse_magmom_spec,
)

PKG_DIR = Path(__file__).resolve().parent
SCHEMA_PATH = PKG_DIR / "schemas" / "keywords.json"
TEMPLATES_PATH = PKG_DIR / "schemas" / "templates.json"

_DEF_RE = re.compile(
    r"<Definition\.of\.Atomic\.Species[^\n]*\n(.*?)\n?\s*Definition\.of\.Atomic\.Species>",
    re.S,
)
_ATOMS_RE = re.compile(
    r"<Atoms\.SpeciesAndCoordinates[^\n]*\n(.*?)\n?\s*Atoms\.SpeciesAndCoordinates>",
    re.S,
)
_HUBBARD_RE = re.compile(
    r"<Hubbard\.U\.values[^\n]*\n(.*?)\n?\s*Hubbard\.U\.values>", re.S
)
_VALENCE_RE = re.compile(r"^\s*valence\.electron\s+([-+0-9.eEdD]+)", re.M)

_MAGMOM_TOL = 0.10
_SIGMA_REL_TOL = 0.10
_LDAU_REL_TOL = 1e-3


@lru_cache(maxsize=1)
def _keywords() -> dict[str, Any]:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _templates() -> dict[str, Any]:
    return json.loads(TEMPLATES_PATH.read_text(encoding="utf-8"))


def _parse_value_str(s: str) -> Any:
    s = s.strip()
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        pass
    return s


def _parse_dat_scalars(dat_text: str, keywords: dict[str, Any]) -> dict[str, Any]:
    """Scalar keywords (non-block) matching ``parsers.openmx.parse_dat``."""
    result: dict[str, Any] = {}
    in_block = False
    for raw_line in dat_text.splitlines():
        line = raw_line.split("#", 1)[0]
        line = line.strip()
        if not line:
            continue
        if line.startswith("<") and not line.startswith("<<"):
            in_block = True
            continue
        if line.endswith(">"):
            in_block = False
            continue
        if in_block:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        kw_str, val_str = parts
        entry = keywords.get(kw_str.strip())
        if not entry:
            continue
        ase_key = entry.get("ase_key")
        if not ase_key:
            continue
        result[ase_key] = _parse_value_str(val_str)
    return result


def _parse_species_definition(dat_text: str) -> tuple[list[dict[str, str]], list[str]]:
    rows: list[dict[str, str]] = []
    issues: list[str] = []
    m = _DEF_RE.search(dat_text)
    if not m:
        return rows, issues
    for line in m.group(1).splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        f = line.split()
        if len(f) < 3:
            issues.append(f"malformed Definition.of.Atomic.Species line: {line!r}")
            continue
        rows.append({"name": f[0], "basis": f[1], "vps": f[2]})
    return rows, issues


def _parse_atoms_block(dat_text: str) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    issues: list[str] = []
    m = _ATOMS_RE.search(dat_text)
    if not m:
        return rows, issues
    for line in m.group(1).splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        f = line.split()
        if len(f) < 5 or not f[0].isdigit():
            continue
        row: dict[str, Any] = {"index": int(f[0]), "species": f[1]}
        try:
            row["x"], row["y"], row["z"] = float(f[2]), float(f[3]), float(f[4])
        except ValueError:
            issues.append(f"malformed coordinate line for atom {f[0]}")
            continue
        if len(f) >= 7:
            try:
                row["up"], row["down"] = float(f[5]), float(f[6])
            except ValueError:
                issues.append(f"malformed spin up/down counts for atom {f[0]}")
        rows.append(row)
    return rows, issues


def _parse_hubbard_block(dat_text: str) -> dict[str, dict[str, float]] | None:
    m = _HUBBARD_RE.search(dat_text)
    if not m:
        return None
    out: dict[str, dict[str, float]] = {}
    for line in m.group(1).splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        f = line.split()
        if len(f) < 3:
            continue
        species, vals = f[0], {}
        i = 1
        while i + 1 < len(f):
            orb, val = f[i], f[i + 1]
            if not re.fullmatch(r"\d*[spdf]", orb):
                raise ValueError(f"unexpected orbital token {orb!r} in Hubbard.U.values")
            vals[orb] = float(val)
            i += 2
        if vals:
            out[species] = vals
    if not out:
        raise ValueError("Hubbard.U.values block contains no species lines")
    return out


def _read_vps_valence(data_path: str | Path | None, vps_token: str | None) -> float | None:
    if not data_path or not vps_token:
        return None
    dp = Path(str(data_path)).expanduser()
    vps_dir = dp / "VPS"
    name = vps_token if str(vps_token).endswith(".vps") else f"{vps_token}.vps"
    cand = vps_dir / name
    if cand.is_file():
        m = _VALENCE_RE.search(cand.read_text(encoding="utf-8", errors="replace"))
        if m:
            try:
                return float(m.group(1).replace("D", "E").replace("d", "e"))
            except ValueError:
                pass
    info = dp / "vps_info.txt"
    if info.is_file():
        token = str(vps_token).removesuffix(".vps")
        for line in info.read_text(encoding="utf-8", errors="replace").splitlines():
            f = line.split()
            if len(f) >= 2 and f[0] == token:
                try:
                    return float(f[1])
                except ValueError:
                    pass
    return None


def _lookup_key(d: Any, species: str) -> Any:
    if not isinstance(d, dict):
        return None
    if species in d:
        return d[species]
    up = species.upper()
    for k, v in d.items():
        if str(k).upper() == up:
            return v
    return None


def _requested_ldau_species(
    req_dft_u: dict[str, Any], atom_species: list[str]
) -> dict[str, dict[str, Any]]:
    per = req_dft_u.get("per_species")
    if isinstance(per, dict):
        return per
    species = list(dict.fromkeys(atom_species))
    u_map = req_dft_u.get("u_values")
    j_map = req_dft_u.get("j_values")
    l_map = req_dft_u.get("l_values")
    out: dict[str, dict[str, Any]] = {}
    for sp in species:
        u_raw = _lookup_key(u_map, sp)
        l_raw = _lookup_key(l_map, sp)
        if u_raw is None or l_raw is None:
            continue
        j_raw = _lookup_key(j_map, sp)
        try:
            l_i = int(l_raw)
            u_f = float(u_raw)
            j_f = 0.0 if j_raw is None else float(j_raw)
        except (TypeError, ValueError):
            continue
        orb = None if l_i < 0 else f"1{ELEMENTS_PER_ORB[l_i]}"
        out[sp] = {
            "L": l_i,
            "orbital": orb,
            "U_eV": u_f,
            "J_eV": j_f,
            "effective_U_eV": 0.0 if l_i < 0 else u_f - j_f,
        }
    return out


def validate_dat_text(
    dat_text: str,
    *,
    manifest: dict[str, Any] | None = None,
    data_path: str | None = None,
    calc_dir: Path | str | None = None,
    keywords: dict[str, Any] | None = None,
    templates: dict[str, Any] | None = None,
    expected_sigma_eV: float | None = None,
    expected_xc: str | None = None,
    expected_magmom: Any = None,
    expected_dft_u: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate OpenMX ``.dat`` text (optionally against a compile manifest)."""
    keywords = keywords or _keywords()
    templates = templates or _templates()
    manifest = manifest or {}
    requested = dict(manifest.get("requested") or {})
    if hasattr(requested.get("dft_u"), "model_dump"):
        requested["dft_u"] = requested["dft_u"].model_dump()
    if expected_sigma_eV is not None:
        requested["sigma_eV"] = expected_sigma_eV
    if expected_xc is not None:
        requested["xc"] = expected_xc
    if expected_magmom is not None:
        requested["init_magmom"] = expected_magmom
    if expected_dft_u is not None:
        requested["dft_u"] = expected_dft_u

    findings: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    dat_label = "input.dat"

    def add_error(
        code: str,
        message: str,
        suggested_command: str,
        evidence: dict[str, Any] | None = None,
    ) -> None:
        findings.append(
            {
                "severity": "error",
                "code": code,
                "message": message,
                "suggested_command": suggested_command,
                "evidence": evidence or {},
            }
        )

    def add_warning(
        code: str, message: str, evidence: dict[str, Any] | None = None
    ) -> None:
        warnings.append(
            {
                "severity": "warning",
                "code": code,
                "message": message,
                "evidence": evidence or {},
            }
        )

    dat = _parse_dat_scalars(dat_text, keywords)
    def_rows, def_issues = _parse_species_definition(dat_text)
    atom_rows, atom_issues = _parse_atoms_block(dat_text)

    summary: dict[str, Any] = {
        "data_path": None,
        "template": manifest.get("template"),
        "n_atoms": len(atom_rows),
        "n_species": len(def_rows),
        "xc": None,
        "electronic_temperature_K": None,
        "hubbard_on": False,
        "dftu_type": None,
        "spinpolarization": dat.get("scf_spinpolarization"),
        "manifest": bool(manifest),
    }

    if not dat_text.strip():
        add_error("DAT_EMPTY", "OpenMX .dat content is empty", f"ls -la {dat_label}")
    for msg in def_issues:
        add_error(
            "SPECIES_BLOCK_PARSE_ERROR",
            msg,
            f"grep -n 'Definition.of.Atomic.Species' {dat_label}",
        )
    for msg in atom_issues:
        add_error(
            "ATOMS_BLOCK_PARSE_ERROR",
            msg,
            f"grep -n 'Atoms.SpeciesAndCoordinates' {dat_label}",
        )
    if not _DEF_RE.search(dat_text):
        add_error(
            "SPECIES_BLOCK_MISSING",
            "Missing <Definition.of.Atomic.Species> block",
            f"grep -n 'Definition.of.Atomic.Species' {dat_label}",
        )
    elif not def_rows:
        add_error(
            "SPECIES_BLOCK_EMPTY",
            "<Definition.of.Atomic.Species> block has no species rows",
            f"grep -n 'Definition.of.Atomic.Species' {dat_label}",
        )
    if not _ATOMS_RE.search(dat_text):
        add_error(
            "ATOMS_BLOCK_MISSING",
            "Missing <Atoms.SpeciesAndCoordinates> block",
            f"grep -n 'Atoms.SpeciesAndCoordinates' {dat_label}",
        )
    elif not atom_rows:
        add_error(
            "ATOMS_BLOCK_EMPTY",
            "<Atoms.SpeciesAndCoordinates> block has no atom rows",
            f"grep -n 'Atoms.SpeciesAndCoordinates' {dat_label}",
        )

    # ── Atom/species counts ──────────────────────────────────────────────
    if dat.get("atoms_number") is not None:
        try:
            n_decl = int(dat["atoms_number"])
            if n_decl != len(atom_rows):
                add_error(
                    "ATOM_COUNT_MISMATCH",
                    f"Atoms.Number={n_decl} but coordinate block has {len(atom_rows)} atoms",
                    f"grep -n 'Atoms.Number' {dat_label}",
                    {"atoms_number": n_decl, "coordinate_atoms": len(atom_rows)},
                )
        except (TypeError, ValueError):
            add_error(
                "ATOMS_NUMBER_INVALID",
                f"Atoms.Number={dat.get('atoms_number')!r} is not an integer",
                f"grep -n 'Atoms.Number' {dat_label}",
            )
    if dat.get("species_number") is not None:
        try:
            n_sp_decl = int(dat["species_number"])
            if n_sp_decl != len(def_rows):
                add_error(
                    "SPECIES_COUNT_MISMATCH",
                    f"Species.Number={n_sp_decl} but Definition block has {len(def_rows)} species",
                    f"grep -n 'Species.Number' {dat_label}",
                    {"species_number": n_sp_decl, "definition_species": len(def_rows)},
                )
        except (TypeError, ValueError):
            add_error(
                "SPECIES_NUMBER_INVALID",
                f"Species.Number={dat.get('species_number')!r} is not an integer",
                f"grep -n 'Species.Number' {dat_label}",
            )
    defined = {r["name"] for r in def_rows}
    if defined:
        undefined = sorted({r["species"] for r in atom_rows if r["species"] not in defined})
        if undefined:
            add_error(
                "UNDEFINED_SPECIES",
                f"Coordinate block uses species not in Definition.of.Atomic.Species: {undefined}",
                f"grep -n 'Definition.of.Atomic.Species' {dat_label}",
                {"undefined": undefined, "defined": sorted(defined)},
            )

    # ── DATA.PATH / VPS / PAO basis ──────────────────────────────────────
    dp_raw = data_path or dat.get("data_path") or manifest.get("data_path")
    dp: Path | None = None
    if not dp_raw:
        add_error(
            "DATA_PATH_MISSING",
            "DATA.PATH is not set in the .dat file",
            f"grep -n 'DATA.PATH' {dat_label}",
        )
    else:
        dp = Path(str(dp_raw)).expanduser()
        if not dp.is_dir():
            add_error(
                "DATA_PATH_NOT_FOUND",
                f"DATA.PATH directory does not exist: {dp_raw}",
                f"ls -la {dp_raw}",
                {"data_path": str(dp_raw)},
            )
            dp = None
    summary["data_path"] = str(dp) if dp is not None else (str(dp_raw) if dp_raw else None)
    vps_dir = pao_dir = None
    if dp is not None:
        vps_dir = dp / "VPS"
        pao_dir = dp / "PAO"
        if not vps_dir.is_dir():
            add_error(
                "VPS_DIR_NOT_FOUND",
                f"VPS directory not found under DATA.PATH: {vps_dir}",
                f"ls -la {dp}",
                {"vps_dir": str(vps_dir)},
            )
            vps_dir = None
        if not pao_dir.is_dir():
            add_error(
                "PAO_DIR_NOT_FOUND",
                f"PAO basis directory not found under DATA.PATH: {pao_dir}",
                f"ls -la {dp}",
                {"pao_dir": str(pao_dir)},
            )
            pao_dir = None
    for row in def_rows:
        name, basis, vps = row["name"], row["basis"], row["vps"]
        if vps_dir is not None:
            cands = [vps_dir / vps, vps_dir / f"{vps}.vps"]
            if not any(c.is_file() for c in cands):
                add_error(
                    "VPS_NOT_FOUND",
                    f"VPS pseudopotential for species {name!r} not found: {vps}",
                    f"ls {vps_dir}",
                    {"species": name, "vps": vps, "vps_dir": str(vps_dir)},
                )
        if pao_dir is not None and basis:
            base = basis.split("-", 1)[0]
            cands = [pao_dir / basis, pao_dir / f"{basis}.pao", pao_dir / f"{base}.pao"]
            if not any(c.is_file() for c in cands):
                add_error(
                    "BASIS_NOT_FOUND",
                    f"PAO basis for species {name!r} not found: {basis}",
                    f"ls {pao_dir}",
                    {"species": name, "basis": basis, "pao_dir": str(pao_dir)},
                )

    tmpl_name = manifest.get("template")
    if tmpl_name is not None and tmpl_name not in templates:
        add_error(
            "TEMPLATE_NOT_FOUND",
            f"Compile manifest references unknown OpenMX template {tmpl_name!r}",
            f"python -m omx_tools.generator --list-templates",
            {"template": tmpl_name, "available": sorted(templates)},
        )

    # ── XC representability ──────────────────────────────────────────────
    xctype_raw = dat.get("scf_xctype")
    xctype = None if xctype_raw is None else str(xctype_raw).strip()
    summary["xc"] = xctype
    valid_xcs = {v.upper() for v in VALID_OPENMX_XC}
    req_xc_raw = requested.get("xc")
    req_xc = None
    if req_xc_raw is not None:
        req_xc = _xc_from_gga(req_xc_raw)
        if isinstance(req_xc_raw, str):
            cleaned = (
                req_xc_raw.strip().lower().replace("_", "-").replace("=", "-")
            )
            cleaned = cleaned.removeprefix("gga-")
            if cleaned in ("ps", "pbesol", "pbe-sol"):
                req_xc = "pbesol"
    pbesol_flagged = False
    if xctype is None:
        add_warning(
            "XC_MISSING",
            "scf.XcType is not present in .dat; OpenMX has no documented default",
            {"dat": dat_label},
        )
    else:
        up = xctype.upper()
        if up not in valid_xcs:
            if "PBESOL" in up or up in ("PS", "GGA-PS"):
                add_error(
                    "XC_PBESOL_UNSUPPORTED",
                    "VASP GGA=PS is PBEsol; OpenMX scf.XcType supports only "
                    "LDA|LSDA-CA|LSDA-PW|GGA-PBE. PBEsol is never silently "
                    "substituted with GGA-PBE.",
                    f"grep -n 'scf.XcType' {dat_label}",
                    {"emitted_xc": xctype, "valid_values": list(VALID_OPENMX_XC)},
                )
                pbesol_flagged = True
            else:
                add_error(
                    "XC_UNSUPPORTED",
                    f"scf.XcType={xctype!r} is not supported by OpenMX "
                    f"(valid: {', '.join(VALID_OPENMX_XC)})",
                    f"grep -n 'scf.XcType' {dat_label}",
                    {"emitted_xc": xctype, "valid_values": list(VALID_OPENMX_XC)},
                )
    if req_xc == "pbesol":
        if not pbesol_flagged:
            add_error(
                "XC_PBESOL_UNSUPPORTED",
                "Requested VASP GGA=PS is PBEsol, which has no OpenMX scf.XcType "
                f"(supported: {', '.join(VALID_OPENMX_XC)}); conversion must "
                "warn/refuse and never silently substitute GGA-PBE.",
                f"grep -n 'scf.XcType' {dat_label}",
                {"requested_xc": req_xc_raw, "emitted_xc": xctype},
            )
            pbesol_flagged = True
    elif req_xc is not None:
        expected_lit = {
            "pbe": "GGA-PBE",
            "lda": "LDA-CA",
        }.get(req_xc)
        if expected_lit is None:
            add_error(
                "XC_UNSUPPORTED",
                f"Requested functional {req_xc_raw!r} has no OpenMX scf.XcType "
                f"(valid: {', '.join(VALID_OPENMX_XC)})",
                f"grep -n 'scf.XcType' {dat_label}",
                {"requested_xc": req_xc_raw},
            )
        elif xctype is not None and xctype.upper() != expected_lit.upper():
            add_error(
                "XC_MISMATCH",
                f"Requested functional {req_xc_raw!r} should map to {expected_lit}, "
                f"but .dat has scf.XcType={xctype!r}",
                f"grep -n 'scf.XcType' {dat_label}",
                {"requested_xc": req_xc_raw, "expected": expected_lit, "emitted": xctype},
            )

    # ── SIGMA → scf.ElectronicTemperature ───────────────────────────────
    te_raw = dat.get("scf_electronictemperature")
    te: float | None = None
    if te_raw is not None:
        try:
            te = float(te_raw)
            summary["electronic_temperature_K"] = te
        except (TypeError, ValueError):
            add_error(
                "ELECTRONIC_TEMPERATURE_INVALID",
                f"scf.ElectronicTemperature={te_raw!r} is not numeric",
                f"grep -n 'scf.ElectronicTemperature' {dat_label}",
            )
    sigma_raw = requested.get("sigma_eV")
    if sigma_raw is not None:
        try:
            sig = float(sigma_raw)
        except (TypeError, ValueError):
            add_error(
                "SIGMA_INVALID",
                f"Requested SIGMA={sigma_raw!r} is not numeric",
                f"grep -n 'SIGMA' /path/to/INCAR",
            )
            sig = None
        if sig is not None:
            if sig < 0:
                add_error(
                    "SIGMA_NEGATIVE",
                    f"SIGMA={sig} eV must be non-negative",
                    "grep -n 'SIGMA' /path/to/INCAR",
                    {"sigma_eV": sig},
                )
            else:
                expected_k = sig / KB_EV_PER_K
                actual_k = 300.0 if te is None else te  # OpenMX default = 300 K
                if expected_k == 0.0:
                    ok_temp = abs(actual_k) <= 1e-9
                    rel = None if ok_temp else float("inf")
                else:
                    rel = abs(actual_k - expected_k) / expected_k
                    ok_temp = rel <= _SIGMA_REL_TOL
                if not ok_temp:
                    add_error(
                        "SIGMA_TEMPERATURE_MISMATCH",
                        f"scf.ElectronicTemperature={actual_k} K does not match "
                        f"SIGMA={sig} eV -> {expected_k:.2f} K "
                        f"(SIGMA / {KB_EV_PER_K})",
                        f"grep -n 'scf.ElectronicTemperature' {dat_label}",
                        {
                            "sigma_eV": sig,
                            "expected_K": expected_k,
                            "actual_K": actual_k,
                            "rel_diff": rel,
                            "tolerance_rel": _SIGMA_REL_TOL,
                        },
                    )
                elif rel is not None and rel > 0.01:
                    add_warning(
                        "SIGMA_TEMPERATURE_ROUNDING",
                        f"scf.ElectronicTemperature={actual_k} K vs expected "
                        f"{expected_k:.2f} K (rel diff {rel:.3f})",
                        {"sigma_eV": sig, "expected_K": expected_k, "actual_K": actual_k},
                    )
        if str(requested.get("smearing_mode", "")).lower() == "tetrahedron":
            add_warning(
                "SIGMA_TETRAHEDRON_IGNORED",
                "VASP ISMEAR=-5 (tetrahedron) ignores SIGMA for occupations",
            )
    elif te is not None and te < 0:
        add_error(
            "ELECTRONIC_TEMPERATURE_INVALID",
            f"scf.ElectronicTemperature={te} K is negative",
            f"grep -n 'scf.ElectronicTemperature' {dat_label}",
        )

    if re.search(r"(?im)^\s*scf\.so\.switch\b", dat_text):
        add_error(
            "OPENMX_INVALID_SOC_KEYWORD",
            "scf.SO.Switch is not a valid OpenMX 4.0 keyword; use 'scf.SpinOrbit.Coupling on'",
            f"sed -i 's/scf.SO.Switch/scf.SpinOrbit.Coupling/I' {dat_label}",
        )

    # ── MAGMOM / spin columns ────────────────────────────────────────────
    spinpol_raw = dat.get("scf_spinpolarization")
    spinpol = str(spinpol_raw or "").strip().lower()
    if spinpol and spinpol not in ("off", "on", "nc"):
        add_error(
            "SPIN_POLARIZATION_INVALID",
            f"scf.SpinPolarization={spinpol_raw!r} is invalid; expected one of: off, on, nc",
            f"grep -n -i 'scf.SpinPolarization' {dat_label}",
            {"value": spinpol_raw},
        )
    spin_on = spinpol.startswith("on") or spinpol in ("true", "1")
    req_magmom = requested.get("init_magmom")
    missing_spin_rows = [
        r for r in atom_rows if "up" not in r or "down" not in r
    ]
    if missing_spin_rows and (
        spin_on or req_magmom is not None
        or str(requested.get("spin_mode", "")).lower() == "collinear"
    ):
        add_error(
            "SPIN_COLUMNS_MISSING",
            "<Atoms.SpeciesAndCoordinates> lacks initial up/down electron counts "
            f"(columns 6/7) for {len(missing_spin_rows)} atom(s)",
            f"grep -n 'Atoms.SpeciesAndCoordinates' {dat_label}",
            {"n_missing": len(missing_spin_rows)},
        )
    elif missing_spin_rows:
        add_warning(
            "SPIN_COLUMNS_MISSING",
            "<Atoms.SpeciesAndCoordinates> lacks initial up/down electron counts "
            f"(columns 6/7) for {len(missing_spin_rows)} atom(s)",
            {"n_missing": len(missing_spin_rows)},
        )

    target_moments: list[float] | None = None
    if req_magmom is not None:
        if isinstance(req_magmom, dict):
            target_moments = expand_magmom_for_atoms(
                req_magmom, [r["species"] for r in atom_rows]
            )
            if target_moments is None:
                add_error(
                    "MAGMOM_UNREPRESENTABLE",
                    "Requested MAGMOM cannot be expanded to one scalar moment per atom",
                    f"grep -n 'MAGMOM' /path/to/INCAR",
                    {"requested": req_magmom},
                )
        elif isinstance(req_magmom, (list, tuple)):
            try:
                parsed = [float(x) for x in req_magmom]
            except (TypeError, ValueError):
                parsed = None
            if parsed is None:
                add_error(
                    "MAGMOM_UNREPRESENTABLE",
                    "Requested MAGMOM contains non-numeric moments",
                    f"grep -n 'MAGMOM' /path/to/INCAR",
                )
            elif len(parsed) != len(atom_rows):
                add_error(
                    "MAGMOM_ATOM_COUNT_MISMATCH",
                    f"MAGMOM has {len(parsed)} moments but coordinate block has "
                    f"{len(atom_rows)} atoms",
                    f"grep -n 'MAGMOM' /path/to/INCAR",
                    {"magmom_count": len(parsed), "n_atoms": len(atom_rows)},
                )
            else:
                target_moments = parsed
        else:
            parsed = parse_magmom_spec(req_magmom)
            if parsed is None:
                add_error(
                    "MAGMOM_UNREPRESENTABLE",
                    f"Requested MAGMOM={req_magmom!r} could not be parsed",
                    f"grep -n 'MAGMOM' /path/to/INCAR",
                )
            elif len(parsed) != len(atom_rows):
                add_error(
                    "MAGMOM_ATOM_COUNT_MISMATCH",
                    f"MAGMOM has {len(parsed)} moments but coordinate block has "
                    f"{len(atom_rows)} atoms",
                    f"grep -n 'MAGMOM' /path/to/INCAR",
                    {"magmom_count": len(parsed), "n_atoms": len(atom_rows)},
                )
            else:
                target_moments = parsed
        if req_magmom is not None and not spin_on:
            add_error(
                "SPIN_POLARIZATION_OFF",
                "MAGMOM requires scf.SpinPolarization On in the OpenMX .dat",
                f"grep -n 'scf.SpinPolarization' {dat_label}",
                {"scf_spinpolarization": spinpol_raw},
            )

    if target_moments is not None and not missing_spin_rows and atom_rows:
        moments = [r["up"] - r["down"] for r in atom_rows]
        maxd = max([abs(m - t) for m, t in zip(moments, target_moments)] + [0.0])
        if maxd > _MAGMOM_TOL:
            add_error(
                "MAGMOM_MISMATCH",
                f"Initial up-down moments differ from requested MAGMOM by up to "
                f"{maxd:.3f} uB (tolerance {_MAGMOM_TOL} uB)",
                f"grep -n 'Atoms.SpeciesAndCoordinates' {dat_label}",
                {
                    "requested_moments": target_moments,
                    "observed_moments": moments,
                    "max_abs_diff": maxd,
                    "tolerance_abs_muB": _MAGMOM_TOL,
                },
            )

    valences: dict[str, float | None] = {
        row["name"]: _read_vps_valence(dp, row["vps"]) for row in def_rows
    }
    for r in atom_rows:
        if "up" not in r or "down" not in r:
            continue
        up, down = r["up"], r["down"]
        if not (math.isfinite(up) and math.isfinite(down)):
            add_error(
                "SPIN_COUNTS_NONFINITE",
                f"Atom {r['index']} ({r['species']}) has non-finite spin counts",
                f"grep -n 'Atoms.SpeciesAndCoordinates' {dat_label}",
            )
            continue
        if up < -1e-9 or down < -1e-9:
            add_error(
                "SPIN_COUNT_NEGATIVE",
                f"Atom {r['index']} ({r['species']}) has negative spin electron "
                f"count: up={up}, down={down}",
                f"grep -n 'Atoms.SpeciesAndCoordinates' {dat_label}",
                {"atom": r["index"], "up": up, "down": down},
            )
        val = valences.get(r["species"])
        if val is not None:
            total = up + down
            if abs(total - val) > 0.05:
                evidence = {
                    "atom": r["index"],
                    "species": r["species"],
                    "up_plus_down": total,
                    "valence_electrons": val,
                }
                if spin_on or req_magmom is not None:
                    add_error(
                        "SPIN_ELECTRON_COUNT_MISMATCH",
                        f"Atom {r['index']} ({r['species']}): up+down={total} does "
                        f"not equal valence electron count {val}",
                        f"grep -n 'Atoms.SpeciesAndCoordinates' {dat_label}",
                        evidence,
                    )
                else:
                    add_warning(
                        "SPIN_ELECTRON_COUNT_MISMATCH",
                        f"Atom {r['index']} ({r['species']}): up+down={total} vs "
                        f"valence electron count {val}",
                        evidence,
                    )

    # ── LDAU / Hubbard ───────────────────────────────────────────────────
    hubbard_on = str(dat.get("scf_hubbard_u", "off")).strip().lower() in (
        "true", "on", "1",
    )
    summary["hubbard_on"] = hubbard_on
    dftu_raw = dat.get("scf_dftu_type")
    dftu_type: int | None = None
    if dftu_raw is not None:
        try:
            dftu_type = int(dftu_raw)
            summary["dftu_type"] = dftu_type
        except (TypeError, ValueError):
            add_error(
                "DFTU_TYPE_INVALID",
                f"scf.DFTU.Type={dftu_raw!r} is not an integer",
                f"grep -n 'scf.DFTU.Type' {dat_label}",
            )
    try:
        hubbard_block = _parse_hubbard_block(dat_text)
    except ValueError as exc:
        add_error(
            "HUBBARD_BLOCK_MALFORMED",
            f"<Hubbard.U.values> malformed: {exc}",
            f"grep -n 'Hubbard.U.values' {dat_label}",
        )
        hubbard_block = None

    req_dft_u = requested.get("dft_u")
    if req_dft_u is not None:
        if hasattr(req_dft_u, "model_dump"):
            req_dft_u = req_dft_u.model_dump()
        ldautype_raw = req_dft_u.get("ldautype", 2) if isinstance(req_dft_u, dict) else 2
        try:
            ldautype = int(ldautype_raw)
        except (TypeError, ValueError):
            ldautype = None
        if ldautype != 2:
            add_error(
                "LDAU_UNSUPPORTED",
                f"LDAUTYPE={ldautype_raw} is not the Dudarev simplified form "
                "(LDAUTYPE=2 -> OpenMX scf.DFTU.Type 1); cannot represent in OpenMX",
                f"grep -n 'LDAU' /path/to/INCAR",
                {"ldautype": ldautype_raw},
            )
        else:
            if not hubbard_on:
                add_error(
                    "HUBBARD_MISSING",
                    "Requested DFT+U (LDAUTYPE=2) requires scf.Hubbard.U on in .dat",
                    f"grep -n 'scf.Hubbard.U' {dat_label}",
                )
            if dftu_type is None:
                add_error(
                    "DFTU_TYPE_MISSING",
                    "Requested DFT+U requires scf.DFTU.Type 1 in .dat",
                    f"grep -n 'scf.DFTU.Type' {dat_label}",
                )
            elif dftu_type != 1:
                add_error(
                    "DFTU_TYPE_UNSUPPORTED",
                    f"scf.DFTU.Type={dftu_type}; only the Dudarev form (1, matching "
                    "VASP LDAUTYPE=2) is modelled",
                    f"grep -n 'scf.DFTU.Type' {dat_label}",
                    {"dftu_type": dftu_type},
                )
            if hubbard_block is None:
                add_error(
                    "HUBBARD_VALUES_MISSING",
                    "Requested DFT+U is missing a valid <Hubbard.U.values> block",
                    f"grep -n 'Hubbard.U.values' {dat_label}",
                )
            else:
                per_expected = _requested_ldau_species(
                    req_dft_u if isinstance(req_dft_u, dict) else {},
                    [r["species"] for r in atom_rows],
                )
                for sp, exp in per_expected.items():
                    orb = exp.get("orbital")
                    if orb is None:
                        continue
                    eff = float(exp.get("effective_U_eV", 0.0))
                    if sp not in hubbard_block:
                        add_error(
                            "HUBBARD_SPECIES_MISSING",
                            f"<Hubbard.U.values> is missing species {sp!r}",
                            f"grep -n '{sp}' {dat_label}",
                            {"species": sp},
                        )
                        continue
                    vals = hubbard_block[sp]
                    candidates = sorted(k for k in vals if k.endswith(str(orb)[-1]))
                    if not candidates:
                        add_error(
                            "HUBBARD_ORBITAL_MISSING",
                            f"{sp}: no {orb} orbital value in <Hubbard.U.values>",
                            f"grep -n '{sp}' {dat_label}",
                            {"species": sp, "orbital": orb},
                        )
                        continue
                    got = vals[candidates[0]]
                    tol = max(abs(eff) * _LDAU_REL_TOL, 1e-9)
                    if abs(got - eff) > tol:
                        add_error(
                            "HUBBARD_U_MISMATCH",
                            f"{sp} {candidates[0]}: Hubbard U={got} eV != expected "
                            f"effective U={eff} eV (LDAUU-LDAUJ)",
                            f"grep -n '{sp}' {dat_label}",
                            {
                                "species": sp,
                                "orbital": candidates[0],
                                "expected_eV": eff,
                                "actual_eV": got,
                            },
                        )
    elif hubbard_on:
        if hubbard_block is None:
            add_error(
                "HUBBARD_VALUES_MISSING",
                "scf.Hubbard.U is on but a valid <Hubbard.U.values> block is missing",
                f"grep -n 'Hubbard.U.values' {dat_label}",
            )
        if dftu_type is None:
            add_warning(
                "DFTU_TYPE_MISSING",
                "scf.DFTU.Type is absent; OpenMX manual default is 1 (Dudarev)",
            )
        elif dftu_type != 1:
            add_error(
                "DFTU_TYPE_UNSUPPORTED",
                f"scf.DFTU.Type={dftu_type}; only the Dudarev form (1) is modelled",
                f"grep -n 'scf.DFTU.Type' {dat_label}",
                {"dftu_type": dftu_type},
            )
    elif dftu_type is not None and not hubbard_on:
        add_warning(
            "DFTU_TYPE_WITHOUT_HUBBARD",
            "scf.DFTU.Type is set while scf.Hubbard.U is off",
            {"dftu_type": dftu_type},
        )

    return {
        "ok": len(findings) == 0,
        "errors": findings,
        "warnings": warnings,
        "summary": summary,
    }


def run_preflight(
    calc_dir: Path | str,
    *,
    dat_file: str | Path | None = None,
    manifest_path: str | Path | None = None,
    manifest: dict[str, Any] | None = None,
    data_path: str | None = None,
    expected_sigma_eV: float | None = None,
    expected_xc: str | None = None,
    expected_magmom: Any = None,
    expected_dft_u: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate an OpenMX calculation directory (read-only)."""
    calc_dir = Path(calc_dir).expanduser().resolve()
    summary: dict[str, Any] = {"dir": str(calc_dir), "dat": None}

    def _fail(code: str, message: str, suggested: str, evidence: dict | None = None) -> dict:
        return {
            "ok": False,
            "errors": [
                {
                    "severity": "error",
                    "code": code,
                    "message": message,
                    "suggested_command": suggested,
                    "evidence": evidence or {},
                }
            ],
            "warnings": [],
            "summary": summary,
        }

    if not calc_dir.is_dir():
        return _fail(
            "DIR_NOT_FOUND",
            f"directory not found: {calc_dir}",
            f"ls -la {calc_dir.parent}",
        )

    dat_path: Path | None = None
    if dat_file is not None:
        cand = Path(dat_file)
        if not cand.is_absolute():
            cand = calc_dir / cand
        if cand.is_file():
            dat_path = cand.resolve()
    else:
        preferred = calc_dir / "input.dat"
        if preferred.is_file():
            dat_path = preferred.resolve()
        else:
            dats = sorted(calc_dir.glob("*.dat"))
            if dats:
                dat_path = dats[0].resolve()
    extra_warnings: list[dict[str, Any]] = []
    if dat_path is None:
        return _fail(
            "DAT_NOT_FOUND",
            f"no OpenMX .dat file found in {calc_dir}",
            f"ls -la {calc_dir}",
        )
    summary["dat"] = str(dat_path)

    try:
        dat_text = dat_path.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:
        return _fail(
            "DAT_READ_ERROR",
            f"failed to read {dat_path}: {exc}",
            f"head -n 40 {dat_path}",
        )

    if dat_file is None:
        dats = sorted(calc_dir.glob("*.dat"))
        if len(dats) > 1:
            extra_warnings.append(
                {
                    "severity": "warning",
                    "code": "MULTIPLE_DAT_FILES",
                    "message": f"multiple .dat files found; validating {dat_path.name}",
                    "evidence": {"candidates": [p.name for p in dats]},
                }
            )

    mpath: Path | None = None
    if manifest is not None:
        # In-memory manifest overrides on-disk discovery.
        pass
    elif manifest_path is not None:
        cand = Path(manifest_path)
        if not cand.is_absolute():
            cand = calc_dir / cand
        if cand.is_file():
            mpath = cand.resolve()
    else:
        for cand in (
            calc_dir / "compile_manifest.json",
            dat_path.parent / "compile_manifest.json",
        ):
            if cand.is_file():
                mpath = cand.resolve()
                break
        if mpath is None:
            manifests = sorted(calc_dir.glob("*.manifest.json"))
            if manifests:
                mpath = manifests[0].resolve()

    loaded_manifest: dict[str, Any] | None = None
    if manifest is not None:
        loaded_manifest = manifest
    elif mpath is not None:
        try:
            loaded_manifest = json.loads(mpath.read_text(encoding="utf-8"))
            summary["manifest_path"] = str(mpath)
        except Exception as exc:
            extra_warnings.append(
                {
                    "severity": "warning",
                    "code": "MANIFEST_PARSE_ERROR",
                    "message": f"failed to parse compile manifest {mpath}: {exc}",
                    "evidence": {"manifest_path": str(mpath)},
                }
            )

    result = validate_dat_text(
        dat_text,
        manifest=loaded_manifest,
        data_path=data_path,
        calc_dir=calc_dir,
        expected_sigma_eV=expected_sigma_eV,
        expected_xc=expected_xc,
        expected_magmom=expected_magmom,
        expected_dft_u=expected_dft_u,
    )
    if extra_warnings:
        result["warnings"] = extra_warnings + result["warnings"]
    result["summary"] = {**result["summary"], "dir": str(calc_dir), "dat": str(dat_path)}
    if loaded_manifest is not None and mpath is not None:
        result["summary"]["manifest_path"] = str(mpath)
    return result
