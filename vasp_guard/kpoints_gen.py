"""Deterministic VASP KPOINTS / KSPACING generator coupled to POSCAR reciprocal lattice & vacuum."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

# Default target KSPACING (Angstrom^-1) aligned with VASP 6.6 / atomate2 conventions
_KSPACING_TABLE = {
    "metal": {"draft": 0.26, "standard": 0.18, "tight": 0.14},
    "insulator": {"draft": 0.35, "standard": 0.25, "tight": 0.20},
    "auto": {"draft": 0.32, "standard": 0.24, "tight": 0.18},
}


def _cross(u: list[float], v: list[float]) -> list[float]:
    return [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ]


def _norm(v: list[float]) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def reciprocal_lattice_lengths(lattice: list[list[float]], volume: float) -> list[float]:
    """Return |b_1|, |b_2|, |b_3| in Angstrom^-1 (including 2*pi factor, matching VASP KSPACING)."""
    a1, a2, a3 = lattice[0], lattice[1], lattice[2]
    b1 = _cross(a2, a3)
    b2 = _cross(a3, a1)
    b3 = _cross(a1, a2)
    scale = (2.0 * math.pi) / max(abs(volume), 1e-12)
    return [_norm(b1) * scale, _norm(b2) * scale, _norm(b3) * scale]


def compute_kmesh(
    lattice: list[list[float]],
    volume: float,
    *,
    kspacing: float,
    vacuum_gaps: list[float] | None = None,
    vacuum_threshold: float = 8.0,
) -> list[int]:
    """Compute Gamma-centered k-mesh [nk1, nk2, nk3], forcing 1 along vacuum axes."""
    b_lens = reciprocal_lattice_lengths(lattice, volume)
    mesh: list[int] = []
    for idx, b_len in enumerate(b_lens):
        if vacuum_gaps and idx < len(vacuum_gaps) and vacuum_gaps[idx] >= vacuum_threshold:
            mesh.append(1)
        else:
            mesh.append(max(1, int(math.ceil(b_len / max(kspacing, 0.02)))))
    return mesh


def generate_kpoints(
    poscar: dict[str, Any],
    *,
    accuracy: str = "standard",
    smearing: str = "auto",
    kpoints_cfg: dict[str, Any] | None = None,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Generate KPOINTS file (or KSPACING INCAR tags) deterministically from POSCAR."""
    cfg = kpoints_cfg or {}
    mode = str(cfg.get("mode", "gamma_mesh")).lower()
    sm_key = smearing if smearing in _KSPACING_TABLE else "auto"
    acc_key = accuracy if accuracy in ("draft", "standard", "tight") else "standard"
    kspacing = float(cfg.get("kspacing") or _KSPACING_TABLE[sm_key][acc_key])

    if mode == "kspacing":
        # Native VASP 6.4+ KSPACING mode (no KPOINTS file written)
        return {
            "mode": "kspacing",
            "kspacing": round(kspacing, 4),
            "incar_tags": {"KSPACING": f"{kspacing:.3f}", "KGAMMA": ".TRUE."},
            "mesh": None,
            "is_gamma_only": False,
            "generated_file": False,
        }

    if mode == "gamma_only":
        mesh = [1, 1, 1]
    elif cfg.get("mesh"):
        raw_mesh = cfg["mesh"]
        if not isinstance(raw_mesh, (list, tuple)) or len(raw_mesh) != 3:
            raise ValueError(f"kpoints.mesh 必须是 3 元素整数列表，收到: {raw_mesh!r}")
        mesh = [max(1, int(x)) for x in raw_mesh]
    elif mode in ("gamma_mesh", "auto"):
        lat = poscar.get("lattice")
        vol = float(poscar.get("volume") or 0.0)
        if not lat or vol <= 0:
            raise ValueError("POSCAR 缺少有效晶格矩阵，无法自动生成 KPOINTS")
        mesh = compute_kmesh(
            lat,
            vol,
            kspacing=kspacing,
            vacuum_gaps=poscar.get("vacuum_gaps"),
        )
    else:
        raise ValueError(f"不支持的 kpoints.mode={mode!r}，可选: ('auto', 'gamma_mesh', 'gamma_only', 'kspacing')")

    text = (
        f"Automatic Gamma-centered mesh (vasp_guard kspacing={kspacing:.3f} A^-1)\n"
        f"0\n"
        f"Gamma\n"
        f"{mesh[0]} {mesh[1]} {mesh[2]}\n"
        f"0 0 0\n"
    )
    if out_path is not None:
        out_path.write_text(text, encoding="utf-8")

    return {
        "mode": "Gamma",
        "kspacing": round(kspacing, 4),
        "mesh": mesh,
        "n_kpoints_est": mesh[0] * mesh[1] * mesh[2],
        "is_gamma_only": mesh == [1, 1, 1],
        "incar_tags": {},
        "generated_file": out_path is not None,
    }
