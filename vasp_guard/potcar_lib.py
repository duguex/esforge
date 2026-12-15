"""Deterministic VASP POTCAR selector & builder from local PAW_PBE libraries."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .parsers import canonical_element

DEFAULT_POT_DIRS = (
    "/mnt/shared/VASP_POT/POT_GGA_PAW_PBE_54",
    "/mnt/shared/VASP_POT/POT_GGA_PAW_PBE",
)
POT_DIRS_ENV_VAR = "VASP_POT_DIRS"
POT_DIR_ENV_VAR = "VASP_POT_DIR"

# Materials Project / VASP 5.4+ recommended PAW_PBE pseudopotential variants
MP_PBE_54_RECOMMENDED: dict[str, str] = {
    "H": "H", "He": "He",
    "Li": "Li_sv", "Be": "Be_sv", "B": "B", "C": "C", "N": "N", "O": "O", "F": "F", "Ne": "Ne",
    "Na": "Na_pv", "Mg": "Mg_pv", "Al": "Al", "Si": "Si", "P": "P", "S": "S", "Cl": "Cl", "Ar": "Ar",
    "K": "K_sv", "Ca": "Ca_sv", "Sc": "Sc_sv", "Ti": "Ti_pv", "V": "V_pv", "Cr": "Cr_pv",
    "Mn": "Mn_pv", "Fe": "Fe_pv", "Co": "Co", "Ni": "Ni_pv", "Cu": "Cu_pv", "Zn": "Zn",
    "Ga": "Ga_d", "Ge": "Ge_d", "As": "As", "Se": "Se", "Br": "Br", "Kr": "Kr",
    "Rb": "Rb_sv", "Sr": "Sr_sv", "Y": "Y_sv", "Zr": "Zr_sv", "Nb": "Nb_pv", "Mo": "Mo_pv",
    "Tc": "Tc_pv", "Ru": "Ru_pv", "Rh_pv": "Rh_pv", "Rh": "Rh_pv", "Pd": "Pd", "Ag": "Ag", "Cd": "Cd",
    "In": "In_d", "Sn": "Sn_d", "Sb": "Sb", "Te": "Te", "I": "I", "Xe": "Xe",
    "Cs": "Cs_sv", "Ba": "Ba_sv", "La": "La", "Ce": "Ce", "Pr": "Pr_3", "Nd": "Nd_3",
    "Pm": "Pm_3", "Sm": "Sm_3", "Eu": "Eu", "Gd": "Gd", "Tb": "Tb_3", "Dy": "Dy_3",
    "Ho": "Ho_3", "Er": "Er_3", "Tm": "Tm_3", "Yb": "Yb_2", "Lu": "Lu_3",
    "Hf": "Hf_pv", "Ta": "Ta_pv", "W": "W_sv", "Re": "Re_pv", "Os": "Os_pv",
    "Ir": "Ir", "Pt": "Pt", "Au": "Au", "Hg": "Hg", "Tl": "Tl_d", "Pb": "Pb_d", "Bi": "Bi",
    "Ac": "Ac", "Th": "Th", "Pa": "Pa", "U": "U", "Np": "Np", "Pu": "Pu",
}


def _configured_pot_dirs() -> list[Path]:
    raw_multi = os.environ.get(POT_DIRS_ENV_VAR, "").strip()
    if raw_multi:
        return [Path(p).expanduser() for p in raw_multi.split(os.pathsep) if p.strip()]
    raw_single = os.environ.get(POT_DIR_ENV_VAR, "").strip()
    if raw_single:
        return [Path(raw_single).expanduser()]
    return [Path(d) for d in DEFAULT_POT_DIRS]


def resolve_pot_dir(explicit_dir: str | Path | None = None) -> Path:
    candidates: list[Path] = []
    if explicit_dir:
        candidates.append(Path(explicit_dir).expanduser())
    candidates.extend(_configured_pot_dirs())

    for c in candidates:
        if c.is_dir() and (c / "Si" / "POTCAR").is_file():
            return c
    raise ValueError(
        f"未找到可用的 VASP POTCAR 库（已检查: {[str(c) for c in candidates]}）；"
        f"请设置 {POT_DIRS_ENV_VAR}（或 {POT_DIR_ENV_VAR}）或提供 POTCAR。"
    )


def select_potcar_symbol(
    element: str,
    pot_dir: Path,
    *,
    strategy: str = "mp_recommended",
    overrides: dict[str, str] | None = None,
) -> str:
    """Resolve a POSCAR species symbol to an existing POTCAR folder in pot_dir."""
    canon = canonical_element(element)
    ov = overrides or {}
    # Exact or canonical override
    chosen = ov.get(element) or ov.get(canon)
    if chosen:
        if (pot_dir / chosen / "POTCAR").is_file():
            return chosen
        raise ValueError(f"potcar.overrides 指定的赝势 {chosen!r} 在 {pot_dir} 中不存在")

    if strategy == "mp_recommended":
        rec = MP_PBE_54_RECOMMENDED.get(canon, canon)
        if (pot_dir / rec / "POTCAR").is_file():
            return rec
        if (pot_dir / canon / "POTCAR").is_file():
            return canon
    elif strategy == "vasp_default":
        if (pot_dir / canon / "POTCAR").is_file():
            return canon
        rec = MP_PBE_54_RECOMMENDED.get(canon)
        if rec and (pot_dir / rec / "POTCAR").is_file():
            return rec
    else:
        raise ValueError(f"不支持的 potcar.strategy={strategy!r}，可选: ('mp_recommended', 'vasp_default')")

    raise ValueError(f"在赝势库 {pot_dir} 中找不到元素 {element!r} (canonical={canon!r}) 对应的 POTCAR")


def build_potcar(
    species: list[str],
    *,
    pot_dir: str | Path | None = None,
    strategy: str = "mp_recommended",
    overrides: dict[str, str] | None = None,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Assemble a concatenated POTCAR matching exact POSCAR species order."""
    if not species:
        raise ValueError("POSCAR 缺少物种符号行（VASP 4 格式），无法自动组装 POTCAR，请升级为 VASP 5 POSCAR 或手动提供 POTCAR。")
    lib_dir = resolve_pot_dir(pot_dir)
    selected_symbols: list[str] = []
    chunks: list[bytes] = []
    for sp in species:
        sym = select_potcar_symbol(sp, lib_dir, strategy=strategy, overrides=overrides)
        pfile = lib_dir / sym / "POTCAR"
        selected_symbols.append(sym)
        chunks.append(pfile.read_bytes())

    if out_path is not None:
        out_path.write_bytes(b"".join(chunks))

    return {
        "generated": out_path is not None,
        "pot_dir": str(lib_dir),
        "strategy": strategy,
        "selected_symbols": selected_symbols,
    }
