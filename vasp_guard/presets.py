"""Layer 1: Physics-consistent Preset + Patch INCAR generator."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from .parsers import parse_kpoints, parse_poscar, parse_potcar
from .preflight import run_preflight

PRESETS: dict[str, dict[str, Any]] = {
    "static_std": {
        "description": "标准 PBE 高精度静态单点计算",
        "recommended_binary": "vasp_std",
        "tags": {
            "PREC": "Accurate",
            "IBRION": "-1",
            "NSW": "0",
            "EDIFF": "1E-6",
            "ISMEAR": "-5",
            "SIGMA": "0.05",
            "LREAL": ".FALSE.",
            "LORBIT": "11",
            "LWAVE": ".FALSE.",
            "LCHARG": ".FALSE.",
        },
    },
    "relax_std": {
        "description": "标准 PBE 结构与晶胞弛豫",
        "recommended_binary": "vasp_std",
        "tags": {
            "PREC": "Accurate",
            "IBRION": "2",
            "ISIF": "3",
            "NSW": "100",
            "EDIFF": "1E-5",
            "EDIFFG": "-0.02",
            "ISMEAR": "0",
            "SIGMA": "0.05",
            "LREAL": "Auto",
            "LWAVE": ".FALSE.",
            "LCHARG": ".FALSE.",
        },
    },
    "defect_relax": {
        "description": "点缺陷超胞定体积自旋极化弛豫（支持 --charge 自动按本目录 POTCAR 计算 NELECT）",
        "recommended_binary": "vasp_std",
        "tags": {
            "PREC": "Accurate",
            "ISPIN": "2",
            "IBRION": "2",
            "ISIF": "2",
            "NSW": "120",
            "EDIFF": "1E-5",
            "EDIFFG": "-0.02",
            "ISMEAR": "0",
            "SIGMA": "0.05",
            "ISYM": "0",
            "LREAL": "Auto",
            "LWAVE": ".FALSE.",
            "LCHARG": ".FALSE.",
        },
    },
    "hse_static": {
        "description": "HSE06 杂化泛函静态单点计算",
        "recommended_binary": "vasp_std",
        "tags": {
            "PREC": "Accurate",
            "LHFCALC": ".TRUE.",
            "HFSCREEN": "0.2",
            "ALGO": "All",
            "TIME": "0.4",
            "PRECFOCK": "Normal",
            "IBRION": "-1",
            "NSW": "0",
            "EDIFF": "1E-6",
            "ISMEAR": "0",
            "SIGMA": "0.05",
            "LREAL": ".FALSE.",
            "LWAVE": ".FALSE.",
            "LCHARG": ".FALSE.",
        },
    },
    "soc_static": {
        "description": "非共线自旋轨道耦合（SOC）静态计算（必须使用 vasp_ncl，自动禁用 ISPIN=2）",
        "recommended_binary": "vasp_ncl",
        "tags": {
            "PREC": "Accurate",
            "LSORBIT": ".TRUE.",
            "LNONCOLLINEAR": ".TRUE.",
            "SAXIS": "0 0 1",
            "ISYM": "-1",
            "IBRION": "-1",
            "NSW": "0",
            "EDIFF": "1E-6",
            "ISMEAR": "0",
            "SIGMA": "0.05",
            "LREAL": ".FALSE.",
            "LWAVE": ".FALSE.",
            "LCHARG": ".FALSE.",
        },
    },
    "zfs_ldmatrix": {
        "description": "零场分裂 ZFS D-tensor (LDMATRIX) 计算（共线 ISPIN=2, ISYM=3, NCORE=1）",
        "recommended_binary": "vasp_std",
        "tags": {
            "PREC": "Accurate",
            "ISPIN": "2",
            "LDMATRIX": ".TRUE.",
            "ISYM": "3",
            "NCORE": "1",
            "IBRION": "-1",
            "NSW": "0",
            "EDIFF": "1E-7",
            "ISMEAR": "0",
            "SIGMA": "0.05",
            "LREAL": ".FALSE.",
            "LWAVE": ".FALSE.",
            "LCHARG": ".FALSE.",
        },
    },
}


def build_incar_from_preset(
    calc_dir: Path,
    preset_name: str,
    *,
    patches: list[str] | None = None,
    charge: float | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Generate physics-consistent INCAR from preset + explicit patches, then run preflight."""
    if preset_name not in PRESETS:
        raise ValueError(f"Unknown preset {preset_name!r}; available: {sorted(PRESETS)}")

    calc_dir = Path(calc_dir).expanduser().resolve()
    spec = PRESETS[preset_name]
    tags: dict[str, str] = {"SYSTEM": f"{calc_dir.name}_{preset_name}"}
    tags.update(spec["tags"])
    auto_derived: dict[str, str] = {}

    poscar_path = calc_dir / "POSCAR"
    potcar_path = calc_dir / "POTCAR"
    kpoints_path = calc_dir / "KPOINTS"

    poscar = parse_poscar(poscar_path) if poscar_path.is_file() else None
    potcar = parse_potcar(potcar_path) if potcar_path.is_file() else None
    kpoints = parse_kpoints(kpoints_path) if kpoints_path.is_file() else None

    # Auto-derive ENCUT = ceil(1.3 * max(ENMAX) / 10) * 10 (at least 400 eV)
    if potcar and potcar.get("max_enmax"):
        derived_encut = max(400, int(math.ceil(potcar["max_enmax"] * 1.3 / 10.0) * 10))
        tags["ENCUT"] = str(derived_encut)
        auto_derived["ENCUT"] = f"{derived_encut} (1.3×max_enmax={potcar['max_enmax']:.1f})"

    # Auto-adjust ISMEAR if KPOINTS is Gamma-only or <4 k-points
    if tags.get("ISMEAR") == "-5" and kpoints:
        n_k = kpoints.get("n_kpoints_est")
        if kpoints["is_gamma_only"] or (n_k is not None and n_k < 4):
            tags["ISMEAR"] = "0"
            auto_derived["ISMEAR"] = "0 (auto-switched from -5 for Gamma/small k-mesh)"

    # Auto-adjust LREAL=.FALSE. for small cells (<20 atoms)
    if poscar and poscar["n_atoms"] < 20 and tags.get("LREAL", "").lower() == "auto":
        tags["LREAL"] = ".FALSE."
        auto_derived["LREAL"] = f".FALSE. (small cell: {poscar['n_atoms']} atoms < 20)"

    # Auto-derive NELECT when charge != 0
    if charge is not None and abs(charge) > 1e-6 and poscar and potcar:
        zvals = [d["zval"] for d in potcar["datasets"]]
        if len(zvals) == poscar["n_species"] and all(z is not None for z in zvals):
            neutral = sum(cnt * float(z) for cnt, z in zip(poscar["counts"], zvals))
            target = neutral - charge
            tags["NELECT"] = f"{target:.2f}"
            auto_derived["NELECT"] = f"{target:.2f} (neutral={neutral:.2f}, q={charge:+g})"

    # Apply explicit patches
    patch_diff: list[dict[str, Any]] = []
    for item in patches or []:
        if "=" not in item:
            raise ValueError(f"Patch must be KEY=VALUE, got: {item!r}")
        k, v = item.split("=", 1)
        k = k.strip().upper()
        v = v.strip()
        prev = tags.get(k)
        if v == "" or v.upper() == "__DELETE__":
            tags.pop(k, None)
            patch_diff.append({"tag": k, "previous": prev, "new": None})
        else:
            tags[k] = v
            patch_diff.append({"tag": k, "previous": prev, "new": v})

    # Render INCAR
    lines = [
        f"# Generated by vasp-guard preset={preset_name}",
        *[f"{k} = {v}" for k, v in tags.items()],
        "",
    ]
    incar_text = "\n".join(lines)
    incar_path = calc_dir / "INCAR"
    if not dry_run:
        calc_dir.mkdir(parents=True, exist_ok=True)
        incar_path.write_text(incar_text, encoding="utf-8")

    preflight_result = None
    if not dry_run and poscar_path.is_file() and potcar_path.is_file():
        preflight_result = run_preflight(
            calc_dir,
            binary=spec["recommended_binary"],
            expected_charge=charge,
        )

    return {
        "preset": preset_name,
        "description": spec["description"],
        "recommended_binary": spec["recommended_binary"],
        "dry_run": dry_run,
        "incar_path": str(incar_path),
        "auto_derived": auto_derived,
        "patch_diff": patch_diff,
        "tags": tags,
        "incar_text": incar_text,
        "preflight": preflight_result,
    }
