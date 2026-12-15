"""Deterministic OpenMX domain compiler: CalcIR → consistent .dat + preflight.

Consumes the code-neutral v0.4 :class:`dft_utils.ir.CalcIR` (or a CalcSpec dict
via ``CalcIR.from_calc_spec``), never merges ``code_native`` snapshots, and
guards axis-managed OpenMX keys against raw ``ir.overrides``.

Phase-2 semantic guarantees (Issue #26):
- GGA=PS stays ``pbesol`` in CalcIR and emits ``XC_PBESOL_UNSUPPORTED``;
  it is never silently converted to GGA-PBE.
- LDAU (``dft_u``) emits ``scf.Hubbard.U on``, ``scf.DFTU.Type 1`` and a
  ``<Hubbard.U.values>`` block with ``U_eff = U - J`` on the ``LDAUL`` orbital.
- ``spin.init_magmom`` emits per-atom up/down electron counts in
  ``<Atoms.SpeciesAndCoordinates>`` columns 6/7 (``moment = up - down``,
  ``up + down = valence electron count``) and ``scf.SpinPolarization On``.
- ``smearing.sigma_eV`` emits ``scf.ElectronicTemperature = sigma_eV / k_B``.
"""

from __future__ import annotations

import json
import math
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from dft_utils.ir import CalcIR, SemanticIR, _xc_from_gga

from omx_tools.mapping import (
    BOHR_ANG,
    HA_EV,
    KB_EV_PER_K,
    VALID_OPENMX_XC,
    build_hubbard_rows,
    default_l_for_element,
    expand_magmom_for_atoms,
)
from omx_tools.preflight import run_preflight, validate_dat_text

PKG_DIR = Path(__file__).resolve().parent
SCHEMA_PATH = PKG_DIR / "schemas" / "keywords.json"
TEMPLATES_PATH = PKG_DIR / "schemas" / "templates.json"

# Keys managed by CalcIR physics axes / structure identity. Raw overrides may
# not silently shadow them.
_PROTECTED_ASE_KEYS = frozenset({
    "scf_xctype",
    "scf_electronictemperature",
    "scf_hubbard_u",
    "scf_dftu_type",
    "hubbard_u_values",
    "scf_spinpolarization",
    "atoms_speciesandcoordinates",
    "atoms_speciesandcoordinates_unit",
    "atoms_number",
    "species_number",
    "definition_of_atomic_species",
    "atoms_unitvectors",
    "atoms_unitvectors_unit",
    "system_name",
    "data_path",
    "scf_system_charge",
})

_SCALAR_ORDER = (
    "scf.Kgrid",
    "scf.maxIter",
    "scf.ElectronicTemperature",
    "scf.energycutoff",
    "scf.criterion",
    "scf.XcType",
    "scf.SpinPolarization",
    "scf.Hubbard.U",
    "scf.DFTU.Type",
    "scf.EigenvalueSolver",
    "scf.Mixing.Type",
    "scf.Mixing.History",
    "scf.Kerker.factor",
    "scf.Max.Mixing.Weight",
    "MD.Type",
    "MD.maxIter",
    "MD.Opt.criterion",
    "MD.TimeStep",
    "MD.Opt.DIIS.History",
    "MD.Opt.StartDIIS",
    "band_dispersion",
)

_FALLBACK_BASIS: dict[str, tuple[float, list[int]]] = {
    "H": (6.0, [3, 2]),
    "C": (6.0, [2, 2, 1]),
    "N": (6.0, [3, 3, 2, 1]),
    "O": (6.0, [3, 3, 2]),
    "Si": (8.0, [2, 2, 1]),
    "Fe": (8.0, [3, 3, 2]),
}

_FALLBACK_VALENCE = {
    "H": 1.0, "He": 2.0, "Li": 1.0, "Be": 2.0, "B": 3.0, "C": 4.0,
    "N": 5.0, "O": 6.0, "F": 7.0, "Ne": 8.0, "Na": 1.0, "Mg": 2.0,
    "Al": 3.0, "Si": 4.0, "P": 5.0, "S": 6.0, "Cl": 7.0, "Ar": 8.0,
}


@lru_cache(maxsize=1)
def _keywords() -> dict[str, Any]:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _templates() -> dict[str, Any]:
    return json.loads(TEMPLATES_PATH.read_text(encoding="utf-8"))


def _build_key_maps(
    keywords: dict[str, Any],
) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    ase_to_omx: dict[str, str] = {}
    omx_to_ase: dict[str, str] = {}
    for omx_key, entry in keywords.items():
        ase = entry.get("ase_key")
        if ase and ase not in ase_to_omx:
            ase_to_omx[ase] = omx_key
        if ase:
            omx_to_ase[omx_key] = ase
    # Prefer manual canonical spellings over duplicate schema aliases.
    for ase, omx in {
        "md_type": "MD.Type",
        "band_dispersion": "Band.dispersion",
    }.items():
        if omx in keywords:
            ase_to_omx[ase] = omx
    omx_lower = {k.lower(): k for k in keywords}
    return ase_to_omx, omx_to_ase, omx_lower


def _coerce_calc_ir(value: Any) -> CalcIR:
    if isinstance(value, CalcIR):
        return value
    if isinstance(value, SemanticIR):
        return CalcIR.from_semantic_v03(value)
    if isinstance(value, dict):
        schema = value.get("schema") or value.get("schema_name")
        if schema == "dft_calc_ir" or value.get("_version") == "0.4.0":
            return CalcIR.from_envelope(value)
        if schema == "dft_semantic_ir":
            return CalcIR.from_semantic_v03(value)
        return CalcIR.from_calc_spec(value)
    if hasattr(value, "model_dump"):
        data = value.model_dump(by_alias=True)
        if (data.get("schema") or data.get("schema_name")) == "dft_semantic_ir":
            return CalcIR.from_semantic_v03(data)
        return CalcIR.from_calc_spec(data)
    raise TypeError(
        f"compile() expects a CalcIR or CalcSpec dict, got {type(value).__name__}"
    )


def _parse_poscar_fallback(path: Path) -> tuple[list[str], list[list[float]], list[list[float]]]:
    lines = [ln.rstrip() for ln in path.read_text(encoding="utf-8", errors="replace").splitlines()]
    if len(lines) < 8:
        raise ValueError(f"structure file too short to parse as POSCAR: {path}")
    scale_tokens = lines[1].split()
    scale = float(scale_tokens[0]) if scale_tokens else 1.0
    cell = [
        [float(x) * scale for x in lines[i].split()[:3]]
        for i in (2, 3, 4)
    ]
    idx = 5
    tok = lines[idx].split()
    try:
        [int(t) for t in tok]
        raise ValueError("VASP4 POSCAR without species line is not supported")
    except ValueError as exc:
        if "VASP4" in str(exc):
            raise
        species_tokens = tok
    idx += 1
    counts = [int(x) for x in lines[idx].split()]
    if len(species_tokens) != len(counts):
        raise ValueError("POSCAR species/count lines have different lengths")
    idx += 1
    if lines[idx].strip().lower().startswith("s"):
        idx += 1
    mode = lines[idx].strip().lower()
    idx += 1
    symbols: list[str] = []
    for sp, cnt in zip(species_tokens, counts):
        symbols.extend([sp] * cnt)
    positions: list[list[float]] = []
    for line in lines[idx:idx + len(symbols)]:
        f = line.split()
        if len(f) < 3:
            raise ValueError("malformed POSCAR coordinate line")
        xyz = [float(x) for x in f[:3]]
        if mode.startswith("d"):
            frac = xyz
            cart = [
                sum(frac[k] * cell[k][j] for k in range(3))
                for j in range(3)
            ]
        else:
            cart = [x * scale for x in xyz]
        positions.append(cart)
    if len(positions) != len(symbols):
        raise ValueError("POSCAR does not contain enough coordinate lines")
    return symbols, positions, cell


def load_structure(path: str | Path) -> dict[str, Any]:
    """Load a structure (POSCAR/CIF/XYZ via ASE, POSCAR fallback)."""
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"structure file not found: {p}")
    symbols: list[str] | None = None
    positions: list[list[float]] | None = None
    cell: list[list[float]] | None = None
    try:
        from ase.io import read as ase_read
        atoms = ase_read(str(p))
        symbols = list(atoms.get_chemical_symbols())
        positions = [[float(x) for x in row] for row in atoms.get_positions()]
        cell = [[float(x) for x in row] for row in atoms.get_cell()]
        if not symbols:
            raise ValueError("empty structure")
    except Exception:
        symbols, positions, cell = _parse_poscar_fallback(p)
    if all(all(abs(x) < 1e-12 for x in row) for row in cell):
        cell = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    return {
        "path": str(p.resolve()),
        "symbols": symbols,
        "positions": positions,
        "cell": cell,
        "species": list(dict.fromkeys(symbols)),
    }


def _resolve_structure(ir: CalcIR, calc_dir: Path) -> dict[str, Any]:
    ref = getattr(ir, "structure_ref", None)
    if ref:
        rp = Path(str(ref)).expanduser()
        if not rp.is_absolute():
            for base in (calc_dir, Path.cwd()):
                cand = base / rp
                if cand.is_file():
                    return load_structure(cand)
        elif rp.is_file():
            return load_structure(rp)
    for name in (
        "POSCAR", "CONTCAR", "structure.cif", "POSCAR.cif",
        "structure.xyz", "atoms.xyz",
    ):
        cand = calc_dir / name
        if cand.is_file():
            return load_structure(cand)
    for pat in ("POSCAR*", "CONTCAR*", "*.vasp", "*.cif", "*.xyz"):
        for cand in sorted(calc_dir.glob(pat)):
            if cand.is_file() and cand.name != "CONTCAR":
                return load_structure(cand)
    raise ValueError(
        f"cannot locate structure for OpenMX compile in {calc_dir}; "
        "put POSCAR/CIF/XYZ in the directory or set structure_ref"
    )


def _resolve_data_path(explicit: str | None, ir: CalcIR) -> str | None:
    candidates: list[str] = []
    if explicit:
        candidates.append(str(explicit))
    pseudo = getattr(ir, "pseudo", None)
    if pseudo is not None and getattr(pseudo, "pot_dir", None):
        candidates.append(str(pseudo.pot_dir))
    env = os.environ.get("OPENMX_DFT_DATA_PATH")
    if env:
        candidates.append(env)
    candidates.append(str(PKG_DIR.parent / "openmx4.0" / "DFT_DATA19"))
    candidates.append("/mnt/shared/DFT_DATA19")
    for cand in candidates:
        p = Path(cand).expanduser()
        if p.is_dir():
            return str(p.resolve())
    return candidates[0] if candidates else None


def _data_year(data_path: str | None) -> str:
    if not data_path:
        return "19"
    m = re.search(r"DFT_DATA(\d+)", str(data_path))
    if not m:
        return "19"
    digits = m.group(1)
    return digits[-2:] if len(digits) > 1 else digits.zfill(2)


def _basis_and_vps(
    element: str,
    xctype: str,
    data_path: str | None,
    year: str,
    pseudo_overrides: dict[str, Any] | None,
) -> tuple[str, str]:
    basis: str | None = None
    vps: str | None = None
    suffix = ""
    if isinstance(pseudo_overrides, dict):
        ov = pseudo_overrides.get(element)
        if ov is None:
            ov = next(
                (v for k, v in pseudo_overrides.items()
                 if str(k).upper() == element.upper()),
                None,
            )
        if isinstance(ov, dict):
            basis = ov.get("basis")
            vps = ov.get("vps")
        elif isinstance(ov, str):
            parts = ov.split()
            if len(parts) >= 2:
                basis, vps = parts[0], parts[1]
            elif parts:
                vps = parts[0]
    if basis is None:
        try:
            from ase.calculators.openmx.default_settings import default_dictionary
            entry = default_dictionary.get(element)
        except Exception:
            entry = None
        if entry:
            cutoff = float(entry["cutoff radius"])
            orbs = list(entry["orbitals used"])
            suffix = str(entry.get("pseudo-potential suffix", ""))
        else:
            cutoff, orbs = _FALLBACK_BASIS.get(element, (8.0, [2, 2, 1]))
        letters = "spdfgh"
        basis = (
            f"{element}{cutoff:.1f}-"
            + "".join(f"{letters[i]}{n}" for i, n in enumerate(orbs))
        )
    if vps is None:
        method = "PBE" if str(xctype).upper() == "GGA-PBE" else "CA"
        vps = f"{element}_{method}{year}{suffix}"
        if data_path:
            vps_dir = Path(data_path) / "VPS"
            if vps_dir.is_dir() and not (vps_dir / f"{vps}.vps").is_file():
                alts = sorted(vps_dir.glob(f"{element}_{method}{year}*.vps"))
                if alts:
                    vps = alts[0].stem
    return basis, vps


def _read_valence(data_path: str | None, vps_token: str) -> float | None:
    if data_path:
        dp = Path(data_path)
        name = vps_token if str(vps_token).endswith(".vps") else f"{vps_token}.vps"
        cand = dp / "VPS" / name
        if cand.is_file():
            m = re.search(
                r"^\s*valence\.electron\s+([-+0-9.eEdD]+)",
                cand.read_text(encoding="utf-8", errors="replace"),
                re.M,
            )
            if m:
                try:
                    return float(m.group(1).replace("D", "E").replace("d", "e"))
                except ValueError:
                    pass
        info = dp / "vps_info.txt"
        if info.is_file():
            tok = str(vps_token).removesuffix(".vps")
            for line in info.read_text(encoding="utf-8", errors="replace").splitlines():
                f = line.split()
                if len(f) >= 2 and f[0] == tok:
                    try:
                        return float(f[1])
                    except ValueError:
                        pass
    m = re.match(r"([A-Z][a-z]?)", str(vps_token))
    if m and m.group(1) in _FALLBACK_VALENCE:
        return _FALLBACK_VALENCE[m.group(1)]
    return None


def _lookup_species(mapping: Any, species: str) -> Any:
    if not isinstance(mapping, dict):
        return None
    if species in mapping:
        return mapping[species]
    up = species.upper()
    for k, v in mapping.items():
        if str(k).upper() == up:
            return v
    return None


def _auto_kgrid(structure: dict[str, Any], kspacing: float) -> list[int]:
    cell = structure["cell"]
    a, b, c = cell[0], cell[1], cell[2]

    def cross(u: list[float], v: list[float]) -> list[float]:
        return [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ]

    def dot(u: list[float], v: list[float]) -> float:
        return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]

    vol = abs(dot(a, cross(b, c)))
    if vol < 1e-12 or kspacing <= 0:
        return [1, 1, 1]
    rec = [
        [2.0 * math.pi * x / vol for x in cross(b, c)],
        [2.0 * math.pi * x / vol for x in cross(c, a)],
        [2.0 * math.pi * x / vol for x in cross(a, b)],
    ]
    lengths = [math.sqrt(dot(v, v)) for v in rec]
    return [max(1, int(math.floor(length / kspacing))) for length in lengths]


def _fmt_float(value: float) -> str:
    v = float(value)
    if v == 0.0:
        return "0"
    return f"{v:.8g}"


def _fmt_scalar(value: Any, entry: dict[str, Any] | None) -> str:
    typ = entry.get("type") if entry else None
    if isinstance(value, bool) or typ == "bool" or (isinstance(typ, str) and typ.startswith("bool")):
        return "On" if bool(value) else "Off"
    if isinstance(value, (list, tuple)):
        if typ == "tuple_integer" or all(
            isinstance(x, int) and not isinstance(x, bool) for x in value
        ):
            return " ".join(str(int(x)) for x in value)
        return " ".join(_fmt_float(x) for x in value)
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        return _fmt_float(value)
    return str(value)


def _template_for_task(task: str, smearing_mode: str, sigma_eV: float | None) -> str:
    if task in ("relax_ions", "relax_cell"):
        return "geom_opt"
    if task == "band":
        return "band_dispersion"
    if task == "static":
        if smearing_mode == "metal":
            return "scf_band_metal"
        if sigma_eV is not None and float(sigma_eV) > 0.1 and smearing_mode != "insulator":
            return "scf_band_metal"
        return "scf_band"
    return "scf_band"


def _normalize_requested_xc(raw: Any) -> str:
    """Map VASP/OpenMX XC spellings onto CalcIR neutral tokens."""
    token = _xc_from_gga(raw)
    if isinstance(raw, str):
        cleaned = raw.strip().lower().replace("_", "-").replace("=", "-")
        cleaned = cleaned.removeprefix("gga-")
        if cleaned in ("ps", "pbesol", "pbe-sol"):
            return "pbesol"
    return token


def _check_protected_overrides(overrides: dict[str, Any]) -> None:
    for raw_key in overrides:
        key_str = str(raw_key).strip()
        norm = key_str.replace(".", "_").lower()
        if norm in _PROTECTED_ASE_KEYS:
            raise ValueError(
                f"overrides 禁止直接覆写受物理轴托管的 OpenMX 关键字 {raw_key!r}，"
                "请通过对应的 CalcIR 物理轴修改"
            )


def compile(
    ir: CalcIR | dict[str, Any] | SemanticIR,
    calc_dir: Path | str,
    *,
    dat_name: str | None = None,
    output_path: Path | str | None = None,
    dry_run: bool = False,
    template: str | None = None,
    data_path: str | None = None,
    kspacing: float | None = None,
    system_name: str | None = None,
    write_manifest: bool = True,
    run_preflight_check: bool = True,
) -> dict[str, Any]:
    """Compile CalcIR into a deterministic OpenMX ``.dat`` directory.

    Returns a structured result with ``ok``, ``dat_path``, ``dat_text``,
    ``template``, ``warnings``, ``errors``, ``preflight`` and ``manifest``.
    """
    ir = _coerce_calc_ir(ir)
    _check_protected_overrides(ir.overrides or {})

    calc_dir = Path(calc_dir).expanduser().resolve()
    keywords = _keywords()
    templates = _templates()
    ase_to_omx, omx_to_ase, omx_lower = _build_key_maps(keywords)

    structure = _resolve_structure(ir, calc_dir)
    symbols: list[str] = structure["symbols"]
    species_order: list[str] = structure["species"]
    n_atoms = len(symbols)

    warnings: list[dict[str, Any]] = []
    rationale: list[str] = []

    def add_warning(code: str, message: str, **evidence: Any) -> None:
        warnings.append(
            {
                "severity": "warning",
                "code": code,
                "message": message,
                "evidence": evidence,
            }
        )

    physics = ir.physics
    task = str(ir.task or "static")
    smearing = getattr(physics, "smearing", None)
    sigma_eV = getattr(smearing, "sigma_eV", None)
    smearing_mode = str(getattr(smearing, "mode", "auto") or "auto").lower()

    tmpl_name = template or ir.openmx_template or _template_for_task(
        task, smearing_mode, sigma_eV
    )
    if tmpl_name not in templates:
        raise ValueError(
            f"unknown OpenMX template {tmpl_name!r}; available: "
            f"{', '.join(sorted(templates))}"
        )
    template_spec = templates[tmpl_name]
    template_keywords = dict(template_spec.get("keywords") or {})
    params: dict[str, Any] = dict(template_keywords)

    # Resolve template None defaults from the keyword schema.
    for key in list(params):
        if params[key] is None:
            for _omx_k, entry in keywords.items():
                if entry.get("ase_key") == key and entry.get("default") is not None:
                    params[key] = entry["default"]
                    break

    # ── XC axis ──────────────────────────────────────────────────────────
    xc_raw = getattr(physics, "xc", None) or "pbe"
    xc_norm = _normalize_requested_xc(xc_raw)
    valid_upper = {v.upper() for v in VALID_OPENMX_XC}
    template_xc = template_keywords.get("scf_xctype", "GGA-PBE")
    if str(template_xc).upper() not in valid_upper:
        template_xc = "GGA-PBE"
    if xc_norm == "pbesol":
        add_warning(
            "XC_PBESOL_UNSUPPORTED",
            "Requested functional is PBEsol (VASP GGA=PS), which has no OpenMX "
            "scf.XcType (supported: LDA|LSDA-CA|LSDA-PW|GGA-PBE). Refusing silent "
            "substitution; emitted documented template fallback "
            f"{template_xc!r}.",
            requested_xc=xc_raw,
            emitted_xc=template_xc,
        )
        emitted_xctype = template_xc
        rationale.append(
            f"xc={xc_norm}: PBEsol unsupported by OpenMX; fallback {template_xc} (warning)"
        )
    elif xc_norm == "pbe":
        emitted_xctype = "GGA-PBE"
        rationale.append("xc=pbe → scf.XcType GGA-PBE")
    elif xc_norm == "lda":
        emitted_xctype = "LDA-CA"
        rationale.append("xc=lda → scf.XcType LDA-CA")
    else:
        add_warning(
            "XC_UNSUPPORTED",
            f"Functional {xc_raw!r} has no OpenMX scf.XcType; emitted template "
            f"fallback {template_xc!r}.",
            requested_xc=xc_raw,
            emitted_xc=template_xc,
        )
        emitted_xctype = template_xc
        rationale.append(f"xc={xc_raw}: unsupported; fallback {template_xc}")
    params["scf_xctype"] = emitted_xctype

    # ── Data path / species basis+VPS ────────────────────────────────────
    dp = _resolve_data_path(data_path, ir)
    year = _data_year(dp)
    pseudo_overrides = getattr(ir.pseudo, "overrides", None)
    basis_map: dict[str, str] = {}
    vps_map: dict[str, str] = {}
    for sp in species_order:
        basis, vps = _basis_and_vps(sp, emitted_xctype, dp, year, pseudo_overrides)
        basis_map[sp] = basis
        vps_map[sp] = vps
    valence_map = {sp: _read_valence(dp, vps_map[sp]) for sp in species_order}
    missing_valence = [sp for sp, v in valence_map.items() if v is None]
    if missing_valence:
        add_warning(
            "VALENCE_UNAVAILABLE",
            f"Could not read valence electron count from VPS for species {missing_valence}",
            species=missing_valence,
        )

    # ── Ionic axis ───────────────────────────────────────────────────────
    if task in ("relax_ions", "relax_cell"):
        params["md_type"] = "Opt"
    elif task == "md":
        params["md_type"] = params.get("md_type") or "Opt"
    elif task == "static":
        params["md_type"] = "Nomd"
    if getattr(physics, "max_ionic_steps", None) is not None:
        steps = int(physics.max_ionic_steps)
        if task == "static" and steps == 0:
            params["md_maxiter"] = 1
        elif steps >= 0:
            params["md_maxiter"] = max(1, steps)
    elif task == "static":
        params["md_maxiter"] = 1
    if getattr(physics, "force_crit_eV_A", None) is not None:
        params["md_opt_criterion"] = (
            abs(float(physics.force_crit_eV_A)) / (HA_EV / BOHR_ANG)
        )
        rationale.append(
            f"EDIFFG={physics.force_crit_eV_A} eV/Å → MD.Opt.criterion "
            f"={params['md_opt_criterion']:.8g} Ha/Bohr"
        )
    if getattr(physics, "cutoff_eV", None) is not None:
        params["scf_energycutoff"] = float(physics.cutoff_eV) / 2.0
    if getattr(physics, "ediff_eV", None) is not None:
        params["scf_criterion"] = float(physics.ediff_eV) / HA_EV
        rationale.append(
            f"EDIFF={physics.ediff_eV} eV → scf.criterion "
            f"={params['scf_criterion']:.8g} Ha"
        )
    if getattr(physics, "max_scf", None) is not None:
        params["scf_maxiter"] = int(physics.max_scf)

    # ── K-points ─────────────────────────────────────────────────────────
    ir_kpoints = getattr(ir, "kpoints", None)
    kspacing_val = kspacing if kspacing is not None else getattr(ir_kpoints, "kspacing", None)
    kgrid: list[int] | None = None
    if ir_kpoints is not None and getattr(ir_kpoints, "mesh", None):
        mesh = list(ir_kpoints.mesh)
        if len(mesh) == 3:
            kgrid = [max(1, int(x)) for x in mesh]
    elif ir_kpoints is not None and str(getattr(ir_kpoints, "mode", "")) == "gamma_only":
        kgrid = [1, 1, 1]
    elif template_spec.get("auto_kpoints", False):
        spacing = float(kspacing_val) if kspacing_val is not None else 0.33
        kgrid = _auto_kgrid(structure, spacing)
        rationale.append(
            f"kpts: auto grid {kgrid} (kspacing={spacing} 1/Å)"
        )
    if kgrid is not None:
        params["kpts"] = tuple(kgrid)
    else:
        params.pop("kpts", None)

    # ── SIGMA → ElectronicTemperature ────────────────────────────────────
    emitted_temp: float | None = None
    if sigma_eV is not None:
        sig = float(sigma_eV)
        if sig < 0:
            add_warning(
                "SIGMA_NEGATIVE",
                f"smearing.sigma_eV={sig} is negative; emitted temperature clamped to 0 K",
                sigma_eV=sig,
            )
            emitted_temp = 0.0
        else:
            emitted_temp = sig / KB_EV_PER_K
            rationale.append(
                f"SIGMA={sig} eV → scf.ElectronicTemperature={emitted_temp:.4f} K"
            )
        params["scf_electronictemperature"] = emitted_temp
        if smearing_mode == "tetrahedron":
            add_warning(
                "SIGMA_TETRAHEDRON_IGNORED",
                "smearing.mode=tetrahedron ignores SIGMA for occupations",
            )
    elif params.get("scf_electronictemperature") is not None:
        try:
            emitted_temp = float(params["scf_electronictemperature"])
        except (TypeError, ValueError):
            emitted_temp = None

    # ── Charge axis ──────────────────────────────────────────────────────
    charge_q = float(getattr(physics, "charge_q", 0.0) or 0.0)
    if abs(charge_q) > 1e-12:
        params["scf_system_charge"] = charge_q
        rationale.append(f"q={charge_q:+g} → scf.system.charge")

    vdw = str(getattr(physics, "vdw", "none") or "none").lower()
    if vdw != "none":
        add_warning(
            "VDW_UNSUPPORTED",
            f"vdw={vdw!r} has no direct OpenMX template mapping; not emitted",
            vdw=vdw,
        )

    # ── SPIN + MAGMOM up/down columns ────────────────────────────────────
    spin = getattr(physics, "spin", None)
    spin_mode = str(getattr(spin, "mode", "off") or "off").lower()
    init_magmom_spec = getattr(spin, "init_magmom", None)
    moments: list[float] | None = None
    if init_magmom_spec is not None:
        moments = expand_magmom_for_atoms(init_magmom_spec, symbols)
        if moments is None:
            add_warning(
                "MAGMOM_UNREPRESENTABLE",
                f"spin.init_magmom={init_magmom_spec!r} cannot be represented as "
                "one scalar moment per atom",
                init_magmom=str(init_magmom_spec),
            )
    requested_magmom = moments
    if spin_mode in ("noncollinear", "soc"):
        spinpol = "NC"
        if moments is not None:
            add_warning(
                "NONCOLLINEAR_MAGMOM_UNSUPPORTED",
                "Noncollinear/SOC collinear up/down spin columns are not "
                "representable; MAGMOM columns omitted",
            )
            moments = None
            requested_magmom = None
    elif spin_mode == "collinear":
        spinpol = "On"
    else:
        spinpol = "On" if moments is not None else "Off"
    params["scf_spinpolarization"] = spinpol

    up_down_rows: list[tuple[float, float]] = []
    for i, sp in enumerate(symbols):
        val = valence_map.get(sp)
        if val is None:
            val = 0.0
        moment = 0.0 if moments is None else float(moments[i])
        up = val / 2.0 + moment / 2.0
        down = val / 2.0 - moment / 2.0
        if up < -1e-9 or down < -1e-9:
            add_warning(
                "MAGMOM_OUT_OF_RANGE",
                f"Atom {i + 1} ({sp}) moment {moment} exceeds valence {val}; "
                f"up/down counts are {up}/{down}",
                atom=i + 1,
                species=sp,
                moment=moment,
                valence=val,
            )
        up_down_rows.append((up, down))
    if moments is not None:
        rationale.append(
            f"spin.init_magmom → Atoms.SpeciesAndCoordinates up/down columns "
            f"(moments={moments})"
        )

    # ── LDAU / Hubbard axis ──────────────────────────────────────────────
    dft_u = getattr(physics, "dft_u", None)
    hubbard_rows: list[list[str]] | None = None
    hubbard_on = False
    dftu_type: int | None = None
    ldau_manifest: dict[str, Any] | None = None
    if dft_u is not None:
        ldautype = int(getattr(dft_u, "ldautype", 2))
        u_values = getattr(dft_u, "u_values", {}) or {}
        j_values = getattr(dft_u, "j_values", {}) or {}
        l_values = getattr(dft_u, "l_values", {}) or {}
        if ldautype != 2:
            add_warning(
                "LDAU_UNSUPPORTED",
                f"LDAUTYPE={ldautype} is not the Dudarev simplified form "
                "(LDAUTYPE=2 -> OpenMX scf.DFTU.Type 1); Hubbard.U block omitted",
                ldautype=ldautype,
            )
            ldau_manifest = {"ldautype": ldautype, "per_species": {}}
        else:
            known_upper = {sp.upper() for sp in species_order}
            extra_species = [
                k for k in list(u_values) + list(j_values) + list(l_values)
                if str(k).upper() not in known_upper
            ]
            if extra_species:
                add_warning(
                    "LDAU_SPECIES_MISMATCH",
                    f"dft_u references species not present in structure: {sorted(set(map(str, extra_species)))}",
                    extra_species=sorted(set(map(str, extra_species))),
                )
            sp_l: list[Any] = []
            sp_u: list[Any] = []
            sp_j: list[Any] = []
            any_ldau_species = False
            for sp in species_order:
                u_val = _lookup_species(u_values, sp)
                j_val = _lookup_species(j_values, sp)
                l_val = _lookup_species(l_values, sp)
                if u_val is None and l_val is None:
                    sp_l.append(-1)
                    sp_u.append(0.0)
                    sp_j.append(0.0)
                    continue
                any_ldau_species = True
                if l_val is None:
                    l_val = default_l_for_element(sp)
                    add_warning(
                        "LDAU_UNREPRESENTABLE",
                        f"dft_u.l_values missing for {sp}; using default "
                        f"LDAUL={l_val} ({'spdf'[int(l_val)] if int(l_val) in (0,1,2,3) else '?'})",
                        species=sp,
                        default_l=l_val,
                    )
                if u_val is None:
                    u_val = 0.0
                    add_warning(
                        "LDAU_U_MISSING",
                        f"dft_u.l_values set for {sp} but u_values missing; using 0",
                        species=sp,
                    )
                if j_val is None:
                    j_val = 0.0
                sp_l.append(l_val)
                sp_u.append(u_val)
                sp_j.append(j_val)
            if not any_ldau_species:
                add_warning(
                    "LDAU_UNREPRESENTABLE",
                    "dft_u has no per-species LDAU values matching structure "
                    f"species {species_order}; Hubbard.U block omitted",
                    species=species_order,
                )
                ldau_manifest = {"ldautype": ldautype, "per_species": {}}
                rows, per_species, issues = None, {}, []
            else:
                rows, per_species, issues = build_hubbard_rows(
                    species_order, sp_l, sp_u, sp_j
                )
            if not any_ldau_species:
                pass
            elif rows is None or issues:
                add_warning(
                    "LDAU_UNREPRESENTABLE",
                    "; ".join(issues),
                    issues=issues,
                )
                ldau_manifest = {"ldautype": ldautype, "per_species": per_species}
            else:
                hubbard_rows = rows
                hubbard_on = True
                dftu_type = 1
                params["scf_hubbard_u"] = True
                params["scf_dftu_type"] = 1
                ldau_manifest = {"ldautype": ldautype, "per_species": per_species}
                rationale.append(
                    "DFT+U: scf.Hubbard.U on, scf.DFTU.Type 1, "
                    f"Hubbard.U.values per species {per_species}"
                )

    # ── Controlled overrides ─────────────────────────────────────────────
    extra_raw: dict[str, Any] = {}
    for raw_key, value in (ir.overrides or {}).items():
        key_str = str(raw_key).strip()
        norm = key_str.replace(".", "_").lower()
        canonical: str | None = None
        if key_str in keywords:
            canonical = key_str
        elif norm in ase_to_omx:
            canonical = ase_to_omx[norm]
        elif key_str.lower() in omx_lower:
            canonical = omx_lower[key_str.lower()]
        if canonical is None:
            add_warning(
                "UNKNOWN_OVERRIDE",
                f"overrides key {raw_key!r} is not a known OpenMX keyword; ignored",
                key=str(raw_key),
            )
            continue
        if canonical == "scf.Kgrid":
            params["kpts"] = value
            continue
        ase_key = omx_to_ase.get(canonical)
        if ase_key:
            params[ase_key] = value
        else:
            extra_raw[canonical] = value
        rationale.append(f"override: {canonical} = {value}")

    # ── Render deterministic .dat ────────────────────────────────────────
    sys_name = system_name or ir.system or calc_dir.name or "openmx"
    sys_name = re.sub(r"\s+", "_", str(sys_name)).strip("_")[:40] or "openmx"

    lines: list[str] = []
    lines.append(f"System.Name        {sys_name}")
    if dp:
        lines.append(f"DATA.PATH        {dp}")
    lines.append(f"Species.Number        {len(species_order)}")
    lines.append("<Definition.of.Atomic.Species")
    for sp in species_order:
        lines.append(f"    {sp}  {basis_map[sp]}  {vps_map[sp]}")
    lines.append("Definition.of.Atomic.Species>")
    lines.append("")
    lines.append(f"Atoms.Number        {n_atoms}")
    lines.append("Atoms.SpeciesAndCoordinates.Unit        Ang")
    lines.append("<Atoms.SpeciesAndCoordinates")
    for i, (sp, pos) in enumerate(zip(symbols, structure["positions"])):
        up, down = up_down_rows[i]
        lines.append(
            f"    {i + 1}  {sp}  "
            + "  ".join(f"{float(x):.10g}" for x in pos)
            + f"  {_fmt_float(up)}  {_fmt_float(down)}"
        )
    lines.append("Atoms.SpeciesAndCoordinates>")
    lines.append("")
    lines.append("Atoms.UnitVectors.Unit        Ang")
    lines.append("<Atoms.UnitVectors")
    for vec in structure["cell"]:
        lines.append("    " + "  ".join(f"{float(x):.10g}" for x in vec))
    lines.append("Atoms.UnitVectors>")
    lines.append("")

    scalar_items: dict[str, Any] = {}
    for key, value in params.items():
        if value is None or str(key).startswith("_"):
            continue
        if key == "kpts":
            canonical = "scf.Kgrid"
        elif key in ase_to_omx:
            canonical = ase_to_omx[key]
        elif key in keywords:
            canonical = key
        else:
            continue
        if canonical in ("Atoms.Number", "Species.Number", "Atoms.SpeciesAndCoordinates",
                         "Atoms.UnitVectors", "Definition.of.Atomic.Species",
                         "System.Name", "DATA.PATH", "Hubbard.U.values"):
            continue
        scalar_items[canonical] = value

    order_index = {k: i for i, k in enumerate(_SCALAR_ORDER)}

    def _sort_key(k: str) -> tuple[int, str]:
        return (order_index.get(k, len(_SCALAR_ORDER)), k)

    for canonical in sorted(scalar_items, key=_sort_key):
        entry = keywords.get(canonical)
        lines.append(
            f"{canonical}        {_fmt_scalar(scalar_items[canonical], entry)}"
        )
    for canonical in sorted(extra_raw):
        entry = keywords.get(canonical)
        lines.append(f"{canonical}        {_fmt_scalar(extra_raw[canonical], entry)}")
    if hubbard_rows:
        lines.append("<Hubbard.U.values")
        for row in hubbard_rows:
            lines.append("    " + "  ".join(str(x) for x in row))
        lines.append("Hubbard.U.values>")
    dat_text = "\n".join(lines) + "\n"

    # ── Output + manifest + preflight ────────────────────────────────────
    if output_path is not None:
        out_path = Path(output_path).expanduser()
        if not out_path.is_absolute():
            out_path = calc_dir / out_path
    else:
        out_path = calc_dir / (dat_name or "input.dat")
    out_path = out_path.resolve()

    manifest: dict[str, Any] = {
        "_version": "0.4.0",
        "dat_file": out_path.name,
        "template": tmpl_name,
        "data_path": dp,
        "requested": {
            "xc": xc_raw,
            "sigma_eV": sigma_eV,
            "smearing_mode": smearing_mode,
            "spin_mode": spin_mode,
            "init_magmom": requested_magmom,
            "dft_u": ldau_manifest,
            "charge_q": charge_q,
            "vdw": vdw,
        },
        "emitted": {
            "xc": emitted_xctype,
            "electronic_temperature_K": emitted_temp,
            "hubbard_on": hubbard_on,
            "dftu_type": dftu_type,
            "spinpolarization": spinpol,
            "up_down": [[u, d] for u, d in up_down_rows],
        },
        "warnings": warnings,
    }

    manifest_path = out_path.parent / "compile_manifest.json"
    if not dry_run:
        calc_dir.mkdir(parents=True, exist_ok=True)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(dat_text, encoding="utf-8")
        if write_manifest:
            manifest_path.write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )

    if run_preflight_check:
        # Dry runs and manifest-free conversions still need the requested
        # physics axes for cross-checking; otherwise PBEsol/LDAU/MAGMOM/SIGMA
        # regressions become invisible to preflight merely because provenance
        # was not written to disk.
        if dry_run or not write_manifest:
            pf = validate_dat_text(
                dat_text,
                manifest=manifest,
                data_path=dp,
                calc_dir=calc_dir,
                keywords=keywords,
                templates=templates,
            )
        else:
            pf = run_preflight(
                out_path.parent,
                dat_file=out_path,
                manifest_path=manifest_path,
            )
    else:
        pf = {"ok": True, "errors": [], "warnings": [], "summary": {}}

    merged_warnings = list(warnings)
    for w in pf.get("warnings") or []:
        if not any(
            existing.get("code") == w.get("code")
            and existing.get("message") == w.get("message")
            for existing in merged_warnings
        ):
            merged_warnings.append(w)

    clean_params = {
        k: v for k, v in params.items()
        if not str(k).startswith("_") and k != "scf_dftu_type"
    }
    return {
        "ok": bool(pf.get("ok")),
        "dat_path": None if dry_run else str(out_path),
        "dat_text": dat_text,
        "template": tmpl_name,
        "system_name": sys_name,
        "data_path": dp,
        "params": clean_params,
        "structure": {
            "path": structure["path"],
            "n_atoms": n_atoms,
            "species": species_order,
        },
        "warnings": merged_warnings,
        "errors": pf.get("errors") or [],
        "preflight": pf,
        "manifest": manifest,
        "rationale": rationale,
    }
