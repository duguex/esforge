"""Bidirectional VASP ↔ ASE/OpenMX parameter mapping with round-trip support.

Phase 1 semantic contract (see docs/superpowers/specs/2026-07-14-semantic-roundtrip-design.md):
- Must-preserve tags survive forward→reverse (including NSW=0, ISMEAR, SIGMA).
- OpenMX engine clamps (e.g. md_maxiter≥1) must not destroy reverse fidelity.
- Unmapped / declared-drop tags are reportable via ``return_report=True``.
- Lossy conversions emit structured warnings instead of silently substituting
  a different physics setting (e.g. GGA=PS → PBEsol, not GGA-PBE).

Phase 2 fixes (Issue #26):
- ``SIGMA`` (eV) is converted to ``scf.ElectronicTemperature`` (K) via
  ``SIGMA / k_B``; the exact eV value stays in ``vasp_sigma`` for same-code
  round-trip and is stripped by :func:`for_openmx_writer`.
- ``LDAU`` family is emitted as OpenMX ``scf.Hubbard.U`` / ``scf.DFTU.Type`` +
  ``<Hubbard.U.values>`` (only the Dudarev form ``LDAUTYPE=2`` maps to
  ``scf.DFTU.Type 1``, ``U_eff = LDAUU - LDAUJ``).
- ``MAGMOM`` is no longer a silent drop; it is carried as per-atom initial
  moments and written into ``<Atoms.SpeciesAndCoordinates>`` columns 6/7.
"""

from __future__ import annotations

import math
import re
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

from dft_utils.ir import _xc_from_gga, ispin_to_spin, spin_to_ispin, xc_to_gga

KB_EV_PER_K = 8.617333262e-5
HA_EV = 27.211386245988
BOHR_ANG = 0.529177210903

# OpenMX documentation valid values for scf.XcType (openmx.db §11 / manual §11).
VALID_OPENMX_XC = ("LDA", "LSDA-CA", "LSDA-PW", "GGA-PBE")
ELEMENTS_PER_ORB = {0: "s", 1: "p", 2: "d", 3: "f"}

# Neutral VASP GGA → OpenMX scf.XcType literal. PBEsol is explicitly
# unsupported by OpenMX; carrying the token lets compiler/preflight emit
# XC_PBESOL_UNSUPPORTED instead of silently substituting GGA-PBE.
_NEUTRAL_TO_OMX_XC = {
    "pbe": "GGA-PBE",
    "pw91": "GGA-PW91",
    "lda": "LDA-CA",
    "pbesol": "GGA-PBEsol",
}

_LDAU_TAGS = frozenset({"LDAU", "LDAUTYPE", "LDAUL", "LDAUU", "LDAUJ"})
_HUBBARD_ORB_TOKENS = (
    ("1s", 0), ("2s", 0), ("1p", 1), ("2p", 1),
    ("1d", 2), ("2d", 2), ("1f", 3),
)

_F_BLOCK = {
    "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er",
    "Tm", "Yb", "Lu", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm",
}
_D_BLOCK = {
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
}


def canonical_element_symbol(element: str) -> str:
    """Best-effort chemical symbol from an element/species label."""
    s = str(element).strip()
    m = re.match(r"([A-Z][a-z]?)", s)
    return m.group(1) if m else s


def default_l_for_element(element: str) -> int:
    """Default angular momentum channel for DFT+U (f=3, d=2, else p=1)."""
    c = canonical_element_symbol(element)
    if c in _F_BLOCK:
        return 3
    if c in _D_BLOCK:
        return 2
    return 1


def _warn(warnings: list[dict[str, Any]], code: str, message: str,
          **evidence: Any) -> None:
    warnings.append({"code": code, "message": message, "evidence": evidence})


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    s = str(value).strip().upper().strip(".")
    if s in ("T", "TRUE", "1", "YES", "ON"):
        return True
    if s in ("F", "FALSE", "0", "NO", "OFF", ""):
        return False
    return bool(value)


def _as_raw_list(raw: Any) -> list[Any]:
    if isinstance(raw, (list, tuple)):
        return list(raw)
    if isinstance(raw, str):
        toks = raw.replace(",", " ").split()
        if len(toks) > 1:
            return toks
    return [raw]


def expand_per_species_value(raw: Any, n: int, *, default: Any = None) -> list[Any] | None:
    """Expand a scalar-or-list VASP per-species value to *n* species."""
    if raw is None:
        return [default] * n if default is not None else None
    vals = _as_raw_list(raw)
    if len(vals) == 1 and n > 1:
        vals = vals * n
    if len(vals) != n:
        return None
    return vals


def parse_magmom_spec(raw: Any) -> list[float] | None:
    """Expand a VASP MAGMOM specification into per-atom scalar moments.

    Supports numbers, python lists (pymatgen output), ``N*value`` strings and
    whitespace-separated values. Non-collinear 3-vectors return ``None``
    because OpenMX collinear up/down columns cannot carry them.
    """
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        try:
            v = float(raw)
        except (TypeError, ValueError):
            return None
        return [v] if math.isfinite(v) else None
    if isinstance(raw, (list, tuple)):
        out: list[float] = []
        for item in raw:
            if isinstance(item, dict):
                if "moment" not in item:
                    return None
                item = item["moment"]
            if isinstance(item, (list, tuple)):
                return None
            try:
                v = float(item)
            except (TypeError, ValueError):
                return None
            if not math.isfinite(v):
                return None
            out.append(v)
        return out or None
    s = str(raw).strip()
    if not s:
        return None
    out = []
    for tok in s.replace(",", " ").split():
        if "*" in tok:
            left, right = tok.split("*", 1)
            try:
                n = int(left)
                v = float(right)
            except ValueError:
                return None
            if n < 0 or not math.isfinite(v):
                return None
            out.extend([v] * n)
        else:
            try:
                v = float(tok)
            except ValueError:
                return None
            if not math.isfinite(v):
                return None
            out.append(v)
    return out or None


def parse_ldau_params(params: dict[str, Any]) -> dict[str, Any] | None:
    """Extract the VASP LDAU family from an INCAR dict.

    Returns ``None`` when no LDAU* tag is present; otherwise
    ``{"spec": {...}, "warnings": [...]}`` where ``spec`` is JSON-serializable
    and retains raw per-species values for reverse mapping.
    """
    src = {str(k).upper(): v for k, v in params.items()}
    if not any(tag in src for tag in _LDAU_TAGS):
        return None
    warnings: list[dict[str, Any]] = []
    if "LDAU" in src:
        enabled = _as_bool(src.get("LDAU"))
    else:
        enabled = False
        warnings.append({
            "code": "LDAU_FLAG_MISSING",
            "message": "LDAU arrays present without LDAU=.TRUE.; VASP ignores them",
            "evidence": {"tags": sorted(t for t in _LDAU_TAGS if t in src)},
        })
    ldautype: int | None = 2
    if "LDAUTYPE" in src:
        try:
            ldautype = int(src["LDAUTYPE"])
        except (TypeError, ValueError):
            ldautype = None
            _warn(warnings, "LDAUTYPE_INVALID",
                  f"LDAUTYPE={src['LDAUTYPE']!r} is not an integer")
    if enabled and ldautype != 2:
        _warn(
            warnings,
            "LDAU_UNSUPPORTED",
            f"LDAUTYPE={ldautype} is not the Dudarev simplified form "
            "(LDAUTYPE=2 -> OpenMX scf.DFTU.Type 1); Hubbard.U block will not be emitted",
            ldautype=ldautype,
        )
    spec = {
        "enabled": bool(enabled),
        "ldautype": ldautype,
        "l_values": src.get("LDAUL"),
        "u_values": src.get("LDAUU"),
        "j_values": src.get("LDAUJ"),
    }
    if enabled and ldautype == 2 and (spec["u_values"] is None or spec["l_values"] is None):
        _warn(
            warnings,
            "LDAU_UNREPRESENTABLE",
            "LDAU=.TRUE. with LDAUTYPE=2 requires LDAUL and LDAUU per species",
        )
    return {"spec": spec, "warnings": warnings}


def build_hubbard_rows(
    species_order: list[str],
    l_values: Any,
    u_values: Any,
    j_values: Any,
) -> tuple[list[list[str]] | None, dict[str, dict[str, Any]], list[str]]:
    """Build ``<Hubbard.U.values>`` rows for the Dudarev form.

    Returns ``(rows, per_species, issues)``. ``rows`` contains OpenMX manual
    format tokens ``Element orb value ...`` (U in eV on the ``LDAUL`` orbital,
    effective U = LDAUU - LDAUJ). ``per_species`` records what was intended
    for compiler manifests / preflight cross-checks.
    """
    n = len(species_order)
    l_list = expand_per_species_value(l_values, n)
    u_list = expand_per_species_value(u_values, n)
    j_list = expand_per_species_value(j_values, n, default=0.0)
    if l_list is None or u_list is None or j_list is None:
        return None, {}, [
            f"LDAUL/LDAUU/LDAUJ cannot be aligned with {n} species {list(species_order)}"
        ]

    rows: list[list[str]] = []
    per_species: dict[str, dict[str, Any]] = {}
    issues: list[str] = []
    for sp, l_raw, u_raw, j_raw in zip(species_order, l_list, u_list, j_list):
        try:
            l = int(l_raw)
            u = float(u_raw)
            j = float(j_raw)
            if not (math.isfinite(u) and math.isfinite(j)):
                raise ValueError("non-finite U/J")
        except (TypeError, ValueError):
            issues.append(f"LDAU values unparsable for species {sp}")
            continue
        if l < -1 or l > 3:
            issues.append(f"LDAUL={l} out of range (-1 or 0..3) for species {sp}")
            continue
        eff = 0.0 if l < 0 else u - j
        orbital = None if l < 0 else f"1{ELEMENTS_PER_ORB[l]}"
        per_species[sp] = {
            "L": l,
            "orbital": orbital,
            "U_eV": u,
            "J_eV": j,
            "effective_U_eV": eff,
        }
        tokens: list[str] = [sp]
        for orb_name, orb_l in _HUBBARD_ORB_TOKENS:
            tokens.append(orb_name)
            val = eff if (l >= 0 and orb_l == l and orb_name == orbital) else 0.0
            tokens.append("0.0" if abs(val) < 1e-12 else f"{val:.6g}")
        rows.append(tokens)
    if issues:
        return None, per_species, issues
    return rows, per_species, []


def expand_magmom_for_atoms(spec: Any, symbols: list[str]) -> list[float] | None:
    """Expand CalcIR ``spin.init_magmom`` (or raw MAGMOM) to per-atom moments.

    ``spec`` may be a ``{species: scalar | list}`` mapping (CalcIR v0.4) or a
    raw VASP MAGMOM value. Returns ``None`` when the specification cannot be
    represented as exactly one scalar moment per atom.
    """
    if spec is None:
        return None
    n = len(symbols)
    if n == 0:
        return None
    if isinstance(spec, dict):
        if not spec:
            return None
        norm: dict[str, Any] = {}
        for k, v in spec.items():
            norm[str(k).strip()] = v
        upper = {k.upper(): v for k, v in norm.items()}
        counts: dict[str, int] = {}
        for sp in symbols:
            counts[sp] = counts.get(sp, 0) + 1
        per_species: dict[str, list[float]] = {}
        for sp, cnt in counts.items():
            val = norm.get(sp, upper.get(sp.upper()))
            if val is None:
                val = next(
                    (v for k, v in norm.items() if k.upper() == sp.upper()), None
                )
            if val is None:
                vals = [0.0] * cnt
            else:
                vals_raw = list(val) if isinstance(val, (list, tuple)) else [val] * cnt
                if isinstance(val, (list, tuple)) and len(vals_raw) == 1 and cnt > 1:
                    vals_raw = vals_raw * cnt
                if len(vals_raw) != cnt:
                    return None
                vals = []
                for x in vals_raw:
                    if isinstance(x, (list, tuple, dict)):
                        return None
                    try:
                        f = float(x)
                    except (TypeError, ValueError):
                        return None
                    if not math.isfinite(f):
                        return None
                    vals.append(f)
            per_species[sp] = vals
        out: list[float] = []
        idx = {sp: 0 for sp in counts}
        for sp in symbols:
            out.append(per_species[sp][idx[sp]])
            idx[sp] += 1
        return out
    vals = parse_magmom_spec(spec)
    if vals is None or len(vals) != n:
        return None
    return vals


def _load_mapping_data(mapping: dict) -> dict:
    """Accept raw rule dict or an explicit version envelope."""
    if (
        isinstance(mapping, dict)
        and "_version" in mapping
        and "data" in mapping
        and isinstance(mapping["data"], dict)
    ):
        return mapping["data"]
    return mapping


def load_mapping_table(mapping: dict) -> dict:
    """Public unwrap for JSON envelope or bare rule dict."""
    return _load_mapping_data(mapping)


_MAPPING_DEFAULT_PATH = Path(__file__).resolve().parent.parent / "schemas" / "vasp_to_ase.json"


@lru_cache(maxsize=1)
def default_mapping() -> dict:
    """The single, cached VASP→ASE/OpenMX keyword table.

    ``load_json`` (via ``dft_utils.version.load_data``) already strips the
    ``_version``/``data`` envelope, so the result is ready to pass to
    :func:`forward` / :func:`reverse` without a second unwrap.
    """
    from omx_tools._utils import load_json
    return load_json(str(_MAPPING_DEFAULT_PATH), "vasp_to_ase.json")


def for_openmx_writer(overrides: dict) -> dict:
    """Drop VASP preserve-only keys (``vasp_*``) before ASE OpenMX write."""
    return {
        k: v for k, v in overrides.items()
        if not str(k).startswith("vasp_")
    }


def forward(
    params: dict,
    mapping: dict,
    verbose: bool = False,
    return_report: bool = False,
) -> dict | tuple[dict, dict]:
    """Map VASP INCAR parameters to ASE/OpenMX override keys.

    Parameters
    ----------
    return_report:
        If True, return ``(overrides, report)`` where report has
        ``unmapped`` (list[str]), ``dropped`` (list[{tag, reason}]) and
        ``warnings`` (list[{code, message, evidence}]).
    """
    mapping = _load_mapping_data(mapping)
    overrides: dict[str, Any] = {}
    unmapped: list[str] = []
    dropped: list[dict[str, str]] = []
    warnings: list[dict[str, Any]] = []

    for vasp_key, vasp_val in params.items():
        key = str(vasp_key)
        if key.upper() in _LDAU_TAGS:
            # Handled as a group after the loop (needs cross-tag U_eff).
            continue
        if key not in mapping:
            unmapped.append(key)
            continue

        entry = mapping[key]
        omx_key = entry.get("omx_key")
        if omx_key is None:
            dropped.append({
                "tag": key,
                "reason": entry.get("note") or "declared_drop",
            })
            continue

        convert = entry.get("convert")
        preserve_key = entry.get("preserve_key")
        try:
            if preserve_key:
                # Exact VASP value for reverse (even if omx_key is clamped/lossy)
                overrides[preserve_key] = vasp_val

            if convert == "passthrough":
                overrides[omx_key] = vasp_val

            elif convert == "encut":
                overrides[omx_key] = float(vasp_val) / 2.0

            elif convert == "nsw":
                v = int(vasp_val)
                # OpenMX writer needs ≥1; exact NSW is in preserve_key vasp_nsw
                overrides[omx_key] = max(v, 1)
                if not preserve_key:
                    overrides["vasp_nsw"] = v
                if verbose and v == 0:
                    print(
                        "[INFO] NSW=0 preserved as vasp_nsw; "
                        "md_maxiter=1 for OpenMX writer only",
                        file=sys.stderr,
                    )

            elif convert == "bool":
                overrides[omx_key] = bool(vasp_val)

            elif convert == "spin":
                # VASP ispin → neutral SpinKind (in dft_utils.ir) → OpenMX literal
                token = ispin_to_spin(int(vasp_val))
                overrides[omx_key] = {
                    "off": "Off",
                    "collinear": "On",
                    "noncollinear": "NC",
                }.get(token, "Off")

            elif convert == "xc":
                # VASP GGA code → neutral xc token via _xc_from_gga → OpenMX literal.
                # GGA=PS is PBEsol, never silently collapsed to GGA-PBE.
                neutral = _xc_from_gga(vasp_val) if vasp_val is not None else None
                literal = _NEUTRAL_TO_OMX_XC.get(neutral, vasp_val)
                overrides[omx_key] = literal
                if neutral == "pbesol":
                    _warn(
                        warnings,
                        "XC_PBESOL_UNSUPPORTED",
                        "VASP GGA=PS is PBEsol; OpenMX scf.XcType supports only "
                        "LDA|LSDA-CA|LSDA-PW|GGA-PBE. PBEsol is not silently "
                        "substituted with GGA-PBE; compiler/preflight must flag this.",
                        tag=key,
                        value=str(vasp_val),
                    )

            elif convert == "sigma_to_temp":
                overrides[omx_key] = float(vasp_val) / KB_EV_PER_K

            elif convert == "magmom":
                overrides[omx_key] = vasp_val
                if parse_magmom_spec(vasp_val) is None:
                    _warn(
                        warnings,
                        "MAGMOM_UNREPRESENTABLE",
                        f"MAGMOM={vasp_val!r} could not be parsed as per-atom moments",
                        tag=key,
                        value=str(vasp_val),
                    )

            elif convert == "abs_to_pos":
                overrides[omx_key] = abs(float(vasp_val))

            elif convert == "algo":
                s = str(vasp_val).upper().rstrip(".")
                if s in ("N", "NORMAL", "F", "FAST", "V", "VERYFAST", "D", "DAMPED"):
                    overrides[omx_key] = "Band"
                elif s in ("A", "ALL"):
                    overrides[omx_key] = "Band"
                else:
                    overrides[omx_key] = vasp_val
                if not preserve_key:
                    overrides["vasp_algo"] = vasp_val

            elif convert == "nelect":
                overrides[omx_key] = float(vasp_val)

            elif convert is None:
                # omx_key set but no convert — treat as passthrough
                overrides[omx_key] = vasp_val

        except (ValueError, TypeError, AttributeError) as exc:
            if verbose:
                print(
                    f"[WARN] skipping {vasp_key}={vasp_val}: {exc}",
                    file=sys.stderr,
                )

    ldau = parse_ldau_params(params)
    if ldau is not None:
        spec = ldau["spec"]
        overrides["openmx_ldau"] = spec
        warnings.extend(ldau["warnings"])
        if (
            spec.get("enabled")
            and spec.get("ldautype") == 2
            and spec.get("l_values") is not None
            and spec.get("u_values") is not None
        ):
            overrides["scf_hubbard_u"] = True
            overrides["scf_dftu_type"] = 1

    report = {"unmapped": unmapped, "dropped": dropped, "warnings": warnings}
    if return_report:
        return overrides, report
    return overrides


def _apply_reverse(value, convert_rule, verbose: bool = False):
    """Apply a reverse_convert rule to an ASE value, returning a VASP tag value."""
    try:
        if convert_rule == "spin_rev":
            s = str(value).strip()
            token = {"off": "off", "on": "collinear", "nc": "noncollinear"}.get(
                s.lower()
            )
            if token is None:
                return value
            return spin_to_ispin(token, fallback=value)

        if convert_rule == "xc_rev":
            s = str(value).upper()
            if s in ("PBESOL", "GGA-PBESOL", "GGA-PBE-SOL"):
                return "PS"
            result = xc_to_gga(s)
            # xc_to_gga returns `s` unchanged for unknown -> keep original
            return value if result == s else result

        if convert_rule == "temp_to_sigma":
            return float(value) * KB_EV_PER_K

        if convert_rule == "sigma_to_temp":
            return float(value) / KB_EV_PER_K

        if convert_rule == "negate":
            return -float(value)

        if convert_rule == "algo_rev":
            # Prefer exact preserve via reverse() before calling this
            s = str(value).upper()
            if s == "BAND":
                return "Normal"
            return value

        if convert_rule == "nelect_rev":
            return float(value)

        if convert_rule == "encut_rev":
            return float(value) * 2.0

        if convert_rule == "nsw_rev":
            return int(value)

        return value

    except (ValueError, TypeError, AttributeError) as exc:
        if verbose:
            print(f"[WARN] reverse converting {value}: {exc}", file=sys.stderr)
        return value


def reverse(params: dict, mapping: dict, verbose: bool = False) -> dict:
    """Map ASE/OpenMX override keys back to VASP INCAR tags.

    Prefers ``preserve_key`` values when present so engine clamps do not
    destroy VASP round-trip fidelity.
    """
    mapping = _load_mapping_data(mapping)
    vasp_result: dict[str, Any] = {}

    openmx_ldau = params.get("openmx_ldau")
    if isinstance(openmx_ldau, dict):
        if "enabled" in openmx_ldau:
            vasp_result["LDAU"] = bool(openmx_ldau["enabled"])
        if openmx_ldau.get("ldautype") is not None:
            vasp_result["LDAUTYPE"] = openmx_ldau["ldautype"]
        for src_key, tag in (
            ("l_values", "LDAUL"),
            ("u_values", "LDAUU"),
            ("j_values", "LDAUJ"),
        ):
            if openmx_ldau.get(src_key) is not None:
                vasp_result[tag] = openmx_ldau[src_key]

    if "openmx_magmom" in params:
        vasp_result["MAGMOM"] = params["openmx_magmom"]

    for vasp_key, entry in mapping.items():
        omx_key = entry.get("omx_key")
        if omx_key is None:
            continue
        if vasp_key in vasp_result:
            continue

        preserve_key = entry.get("preserve_key")
        if preserve_key and preserve_key in params:
            vasp_result[vasp_key] = params[preserve_key]
            continue

        # Preserve-style passthrough keys equal omx_key (vasp_ismear, …)
        if omx_key in params and str(omx_key).startswith("vasp_"):
            vasp_result[vasp_key] = params[omx_key]
            continue

        if omx_key not in params:
            continue
        if str(omx_key).startswith("openmx_"):
            # Handled explicitly above (structured aggregate keys).
            continue

        ase_val = params[omx_key]
        reverse_rule = entry.get("reverse_convert")

        if reverse_rule:
            val = _apply_reverse(ase_val, reverse_rule, verbose=verbose)
        else:
            val = ase_val

        vasp_result[vasp_key] = val

    return vasp_result
