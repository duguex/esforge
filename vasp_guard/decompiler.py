"""Deterministic VASP Decompiler: Existing VASP Directory -> Orthogonal CalcSpec JSON + Semantic Summary + Round-Trip Check."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

from .compiler import PROTECTED_TAGS, compile_spec
from .parsers import (
    canonical_element,
    expand_vasp_list,
    parse_fortran_bool,
    parse_incar,
    parse_kpoints,
    parse_poscar,
    parse_potcar,
)
from .potcar_lib import MP_PBE_54_RECOMMENDED
from .tag_vocab import load_valid_incar_tags

# Tags fully explained by the orthogonal CalcSpec axes (not treated as extra overrides)
_AXIS_MANAGED_TAGS: frozenset[str] = PROTECTED_TAGS | frozenset(
    {
        "SYSTEM",
        "PREC",
        "EDIFF",
        "EDIFFG",
        "LORBIT",
        "ICHARG",
        "ISTART",
        "NFREE",
        "POTIM",
        "ISYM",
        "GGA",
        "METAGGA",
        "HFSCREEN",
        "AEXX",
        "PRECFOCK",
        "VDW_S6",
        "VDW_S8",
        "VDW_A1",
        "VDW_A2",
        "LDAUTYPE",
        "SAXIS",
        "MAGMOM",
        "LASPH",
        "LMAXMIX",
        "ISMEAR",
        "SIGMA",
        "EFERMI",
        "LREAL",
        "ALGO",
        "TIME",
        "NELM",
        "LWAVE",
        "LCHARG",
        "NCORE",
        "NPAR",
        "KPAR",
        "NSIM",
        "KSPACING",
        "KGAMMA",
        "LEPSILON",
        "LOPTICS",
        "CSHIFT",
        "IDIPOL",
        "LDIPOL",
    }
)


def _load_v66_tags() -> set[str]:
    return load_valid_incar_tags()


def _as_float(raw: str | None) -> float | None:
    if not raw:
        return None
    tok = raw.strip().split()[0].replace("D", "E").replace("d", "e")
    try:
        return float(tok)
    except ValueError:
        return None


def _as_int(raw: str | None) -> int | None:
    v = _as_float(raw)
    if v is None:
        return None
    try:
        return int(round(v))
    except (ValueError, OverflowError):
        return None


def decompile_dir(
    calc_dir: Path,
    *,
    include_extra_overrides: bool = False,
    roundtrip_check: bool = False,
    verify_dryrun: bool = False,
) -> dict[str, Any]:
    """Reverse-compile an existing VASP calculation directory into a structured CalcSpec + semantic summary."""
    calc_dir = Path(calc_dir).expanduser().resolve()
    if not calc_dir.is_dir():
        raise ValueError(f"目录不存在: {calc_dir}")
    for req in ("INCAR", "POSCAR", "POTCAR"):
        if not (calc_dir / req).is_file():
            raise ValueError(f"反编译需要目录包含 {req}: {calc_dir}")

    inc = parse_incar(calc_dir / "INCAR")
    pos = parse_poscar(calc_dir / "POSCAR")
    pot = parse_potcar(calc_dir / "POTCAR")
    kp = parse_kpoints(calc_dir / "KPOINTS") if (calc_dir / "KPOINTS").is_file() else None
    tags = inc["tags"]

    # 1. Task axis (purely input-driven; never depends on directory name)
    ibrion = _as_int(tags.get("IBRION"))
    nsw = _as_int(tags.get("NSW")) or 0
    isif = _as_int(tags.get("ISIF"))
    if parse_fortran_bool(tags.get("LDMATRIX")) is True:
        task = "zfs"
    elif parse_fortran_bool(tags.get("LHYPERFINE")) is True:
        task = "hyperfine"
    elif ibrion in (7, 8) or parse_fortran_bool(tags.get("LEPSILON")) is True:
        task = "dielectric"
    elif parse_fortran_bool(tags.get("LOPTICS")) is True:
        task = "optics"
    elif ibrion in (5, 6):
        task = "freq"
    elif nsw > 0 and ibrion in (1, 2, 3):
        task = "relax_cell" if isif == 3 else "relax_ions"
    elif (kp and kp.get("mode") == "Line-mode") or _as_int(tags.get("ICHARG")) == 11:
        task = "band"
    else:
        task = "static"

    # 2. XC axis
    extra_overrides: dict[str, Any] = {}
    if parse_fortran_bool(tags.get("LHFCALC")) is True:
        hfscreen = _as_float(tags.get("HFSCREEN")) or 0.0
        xc = "hse06" if hfscreen > 0.05 else "pbe0"
        aexx = _as_float(tags.get("AEXX"))
        if aexx is not None and abs(aexx - 0.25) > 1e-4:
            extra_overrides["AEXX"] = aexx
    elif "METAGGA" in tags:
        xc = "r2scan"
    elif tags.get("GGA", "").strip().upper() == "PS":
        xc = "pbesol"
    else:
        xc = "pbe"

    # 3. vdW axis
    ivdw = _as_int(tags.get("IVDW"))
    vdw = {11: "d3", 12: "d3bj", 13: "d4"}.get(ivdw or 0, "none")

    # 4. DFT+U axis
    dft_u: dict[str, Any] | None = None
    if parse_fortran_bool(tags.get("LDAU")) is True:
        sp_list = pos["canonical_species"] if pos["vasp_format"] == 5 else pot["elements"]
        u_vals = expand_vasp_list(tags.get("LDAUU", ""))
        j_vals = expand_vasp_list(tags.get("LDAUJ", ""))
        l_vals = expand_vasp_list(tags.get("LDAUL", ""))
        u_map: dict[str, float] = {}
        j_map: dict[str, float] = {}
        l_map: dict[str, int] = {}
        for idx, sp in enumerate(sp_list):
            lv = _as_int(l_vals[idx]) if idx < len(l_vals) else -1
            uv = _as_float(u_vals[idx]) if idx < len(u_vals) else 0.0
            jv = _as_float(j_vals[idx]) if idx < len(j_vals) else 0.0
            if lv is not None and lv >= 0 and ((uv or 0.0) > 0.0 or (jv or 0.0) > 0.0):
                u_map[sp] = float(uv or 0.0)
                if (jv or 0.0) > 0.0:
                    j_map[sp] = float(jv or 0.0)
                l_map[sp] = lv
        if u_map:
            dft_u = {
                "ldautype": _as_int(tags.get("LDAUTYPE")) or 2,
                "u_values": u_map,
                "j_values": j_map,
                "l_values": l_map,
            }

    # 5. Spin axis
    if parse_fortran_bool(tags.get("LSORBIT")) is True:
        spin: dict[str, Any] = {"mode": "soc"}
        if "SAXIS" in tags:
            toks = tags["SAXIS"].split()
            if len(toks) >= 3:
                try:
                    spin["saxis"] = [float(x) for x in toks[:3]]
                except ValueError:
                    spin["saxis"] = [0.0, 0.0, 1.0]
    elif parse_fortran_bool(tags.get("LNONCOLLINEAR")) is True:
        spin = {"mode": "noncollinear"}
    elif _as_int(tags.get("ISPIN")) == 2:
        spin = {"mode": "collinear"}
        nup = _as_float(tags.get("NUPDOWN"))
        if nup is not None and nup >= 0:
            spin["nupdown"] = int(round(nup)) if abs(nup - round(nup)) < 1e-6 else nup
    else:
        spin = {"mode": "nonmagnetic"}

    # 6. Charge axis (using directory's own POTCAR ZVAL)
    charge: int | float = 0
    if "NELECT" in tags and pos["n_species"] == pot["n_datasets"]:
        zvals = [float(d["zval"]) for d in pot["datasets"] if d["zval"] is not None]
        if len(zvals) == pos["n_species"]:
            neutral = sum(c * z for c, z in zip(pos["counts"], zvals))
            ne = _as_float(tags.get("NELECT"))
            if ne is not None:
                q = round(neutral - ne, 4)
                if 0.01 < abs(q) <= 10.0:
                    charge = int(round(q)) if abs(q - round(q)) < 1e-4 else q

    # 7. Accuracy inference
    encut = _as_float(tags.get("ENCUT"))
    max_enmax = pot.get("max_enmax") or 400.0
    ediff = _as_float(tags.get("EDIFF"))
    prec = tags.get("PREC", "").strip().lower()
    if (encut is not None and encut >= max_enmax * 1.38) or (
        ediff is not None and ediff <= 1e-7 and task in ("static", "relax_ions", "relax_cell")
    ):
        accuracy = "tight"
    elif prec.startswith("norm") or (encut is not None and encut <= max_enmax * 1.18):
        accuracy = "draft"
    else:
        accuracy = "standard"

    # 8. Tuning axis
    ismear = _as_int(tags.get("ISMEAR"))
    if ismear in (1, 2):
        smearing = "metal"
    elif ismear in (-5, 0) and tags.get("EFERMI", "").strip().upper() == "MIDGAP":
        smearing = "insulator"
    else:
        smearing = "auto"

    algo = tags.get("ALGO", "").strip().lower()
    if algo.startswith("damp"):
        scf_stability = "damped"
    elif algo == "all" and xc not in ("hse06", "pbe0", "r2scan"):
        scf_stability = "robust"
    else:
        scf_stability = "default"

    lwave = parse_fortran_bool(tags.get("LWAVE"))
    lcharg = parse_fortran_bool(tags.get("LCHARG"))
    if lwave is True and lcharg is True:
        write_outputs = "wave_and_charge"
    elif lcharg is True:
        write_outputs = "charge"
    else:
        write_outputs = "minimal"

    tuning: dict[str, Any] = {
        "smearing": smearing,
        "scf_stability": scf_stability,
        "write_outputs": write_outputs,
    }
    if parse_fortran_bool(tags.get("LDIPOL")) is True and _as_int(tags.get("IDIPOL")) in (1, 2, 3, 4):
        tuning["dipole_axis"] = _as_int(tags.get("IDIPOL"))
    isym = _as_int(tags.get("ISYM"))
    if isym == 0 and spin["mode"] not in ("soc", "noncollinear"):
        tuning["symmetry"] = "off"
    for field in ("nelmin", "amix", "bmix", "amix_mag", "bmix_mag"):
        tag = field.upper()
        if tag in tags:
            value = _as_int(tags[tag]) if field == "nelmin" else _as_float(tags[tag])
            if value is not None:
                tuning[field] = value

    physics_controls: dict[str, Any] = {}
    if "LDAUPRINT" in tags:
        value = _as_int(tags["LDAUPRINT"])
        if value is not None:
            physics_controls["ldauprint"] = value
    if "GGA_COMPAT" in tags:
        value = parse_fortran_bool(tags["GGA_COMPAT"])
        if value is not None:
            physics_controls["gga_compat"] = value

    # 9. KPOINTS semantics
    kpoints_spec: dict[str, Any] = {}
    if "KSPACING" in tags:
        ksp = _as_float(tags.get("KSPACING"))
        kpoints_spec = {"mode": "kspacing", "kspacing": ksp}
    elif kp:
        if kp["is_gamma_only"]:
            kpoints_spec = {"mode": "gamma_only"}
        elif kp.get("mesh"):
            kpoints_spec = {"mode": "gamma_mesh", "mesh": kp["mesh"]}
        else:
            kpoints_spec = {"mode": kp["mode"].lower()}

    # 10. POTCAR semantics (record deviations from MP PBE_54 recommended)
    potcar_overrides: dict[str, str] = {}
    potcar_symbols: list[str] = []
    for d in pot["datasets"]:
        raw_sym = d.get("raw_symbol") or d["element"]
        potcar_symbols.append(raw_sym)
        el = canonical_element(raw_sym)
        rec = MP_PBE_54_RECOMMENDED.get(el)
        if rec and raw_sym != rec:
            potcar_overrides[el] = raw_sym

    # 11. Runtime layer (drop conflicting NPAR if both NCORE & NPAR exist)
    runtime: dict[str, int] = {}
    dropped_conflicts: list[str] = []
    ncore = _as_int(tags.get("NCORE"))
    npar = _as_int(tags.get("NPAR"))
    kpar = _as_int(tags.get("KPAR"))
    nsim = _as_int(tags.get("NSIM"))
    if ncore is not None:
        runtime["ncore"] = ncore
        if npar is not None:
            dropped_conflicts.append(f"Dropped conflicting NPAR={npar} (kept NCORE={ncore})")
    elif npar is not None:
        runtime["npar"] = npar
    if kpar is not None:
        runtime["kpar"] = kpar
    if nsim is not None:
        runtime["nsim"] = nsim

    # 12. Extra valid tags & unknown/typo tags against the active INCAR tag vocabulary
    v66 = _load_v66_tags()
    extra_valid_tags: dict[str, str] = {}
    unknown_or_typo_tags: dict[str, str] = {}
    for k, v in tags.items():
        if k in _AXIS_MANAGED_TAGS:
            continue
        if v66 and k not in v66:
            unknown_or_typo_tags[k] = v
        else:
            extra_valid_tags[k] = v

    if include_extra_overrides:
        extra_overrides.update(extra_valid_tags)

    spec: dict[str, Any] = {
        "system": (tags.get("SYSTEM") or calc_dir.name)[:40],
        "task": task,
        "xc": xc,
        "vdw": vdw,
        "accuracy": accuracy,
        "charge": charge,
        "spin": spin,
        "dft_u": dft_u,
        "tuning": tuning,
        **physics_controls,
    }
    if kpoints_spec.get("mode") == "kspacing" and kpoints_spec.get("kspacing") is not None:
        spec["kpoints"] = {"mode": "kspacing", "kspacing": kpoints_spec["kspacing"]}
    if runtime:
        spec["runtime"] = runtime
    if extra_overrides:
        spec["overrides"] = extra_overrides

    # Human / Agent semantic summary
    formula_parts = [
        f"{sp}{cnt}" for sp, cnt in zip(pos["species"] or pot["elements"], pos["counts"])
    ]
    summary_bits = [
        f"{pos['n_atoms']} atoms ({' '.join(formula_parts)})",
        f"task={task}",
        f"xc={xc}" + (f"+{vdw}" if vdw != "none" else ""),
        f"spin={spin['mode']}" + (f"(NUPDOWN={spin['nupdown']})" if "nupdown" in spin else ""),
    ]
    if abs(charge) > 1e-6:
        summary_bits.append(f"charge={charge:+g}")
    if dft_u:
        summary_bits.append(f"DFT+U={dft_u['u_values']}")
    if kpoints_spec:
        summary_bits.append(f"kpoints={kpoints_spec.get('mesh') or kpoints_spec.get('mode')}")
    semantic_summary = " | ".join(summary_bits)

    result: dict[str, Any] = {
        "dir": str(calc_dir),
        "semantic_summary": semantic_summary,
        "spec": spec,
        "kpoints_semantics": kpoints_spec,
        "potcar_semantics": {
            "symbols": potcar_symbols,
            "non_mp_overrides": potcar_overrides,
        },
        "extra_valid_tags": extra_valid_tags,
        "unknown_or_typo_tags": unknown_or_typo_tags,
        "dropped_conflicts": dropped_conflicts,
    }

    if roundtrip_check:
        tmp_dir = Path(tempfile.mkdtemp(prefix="vg_rt_"))
        try:
            for fname in ("POSCAR", "POTCAR", "KPOINTS"):
                if (calc_dir / fname).is_file():
                    shutil.copy2(calc_dir / fname, tmp_dir / fname)
            comp = compile_spec(tmp_dir, spec, verify_with_vasp_dryrun=verify_dryrun)
            re_dec = decompile_dir(tmp_dir, include_extra_overrides=False, roundtrip_check=False)
            s1, s2 = spec, re_dec["spec"]
            mismatches: list[str] = []
            for key in ("task", "xc", "vdw", "charge"):
                if s1.get(key) != s2.get(key):
                    mismatches.append(f"{key}: {s1.get(key)!r} != {s2.get(key)!r}")
            if s1["spin"].get("mode") != s2["spin"].get("mode"):
                mismatches.append(f"spin.mode: {s1['spin'].get('mode')} != {s2['spin'].get('mode')}")
            if s1["spin"].get("nupdown") != s2["spin"].get("nupdown"):
                mismatches.append(f"spin.nupdown: {s1['spin'].get('nupdown')} != {s2['spin'].get('nupdown')}")
            if bool(s1.get("dft_u")) != bool(s2.get("dft_u")):
                mismatches.append(f"dft_u: {s1.get('dft_u')} != {s2.get('dft_u')}")
            if s1["tuning"].get("dipole_axis") != s2["tuning"].get("dipole_axis"):
                mismatches.append(
                    f"tuning.dipole_axis: {s1['tuning'].get('dipole_axis')} != {s2['tuning'].get('dipole_axis')}"
                )
            if (s1.get("kpoints") or {}).get("mode") != (s2.get("kpoints") or {}).get("mode"):
                mismatches.append(
                    f"kpoints.mode: {(s1.get('kpoints') or {}).get('mode')} != {(s2.get('kpoints') or {}).get('mode')}"
                )
            for field in ("nelmin", "amix", "bmix", "amix_mag", "bmix_mag"):
                before = s1["tuning"].get(field)
                after = s2["tuning"].get(field)
                if before != after:
                    mismatches.append(f"tuning.{field}: {before!r} != {after!r}")
            for field in ("ldauprint", "gga_compat"):
                before, after = s1.get(field), s2.get(field)
                if before != after:
                    mismatches.append(f"{field}: {before!r} != {after!r}")
            pf_ok = bool(comp["preflight"] and comp["preflight"]["ok"])
            dr_ok = bool(comp["vasp_dryrun"] and comp["vasp_dryrun"]["ok"]) if verify_dryrun else None
            result["roundtrip"] = {
                "ok": pf_ok and (len(mismatches) == 0) and (dr_ok is not False),
                "preflight_ok": pf_ok,
                "dryrun_ok": dr_ok,
                "semantic_mismatches": mismatches,
                "recommended_binary": comp["recommended_binary"],
            }
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    return result
