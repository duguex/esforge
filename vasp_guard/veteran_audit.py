"""Veteran Delta Audit: Surface missed VASP 6.6+ parameters, POTCAR choices, and subtle physics traps."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .parsers import canonical_element, parse_fortran_bool, parse_incar, parse_kpoints, parse_poscar, parse_potcar
from .potcar_lib import MP_PBE_54_RECOMMENDED
from .tag_vocab import load_valid_incar_tags


def _load_v66_tags() -> set[str]:
    return load_valid_incar_tags()


def audit_veteran_deltas(calc_dir: Path) -> dict[str, Any]:
    """Inspect a VASP directory and report best-practice deltas that even DFT veterans commonly miss."""
    calc_dir = Path(calc_dir).expanduser().resolve()
    deltas: list[dict[str, Any]] = []

    def add(code: str, category: str, impact: str, current: Any, recommended: Any, explanation: str) -> None:
        deltas.append(
            {
                "code": code,
                "category": category,
                "impact": impact,
                "current": current,
                "recommended": recommended,
                "explanation": explanation,
            }
        )

    incar = parse_incar(calc_dir / "INCAR") if (calc_dir / "INCAR").is_file() else None
    poscar = parse_poscar(calc_dir / "POSCAR") if (calc_dir / "POSCAR").is_file() else None
    potcar = parse_potcar(calc_dir / "POTCAR") if (calc_dir / "POTCAR").is_file() else None
    kpoints = parse_kpoints(calc_dir / "KPOINTS") if (calc_dir / "KPOINTS").is_file() else None
    tags = incar["tags"] if incar else {}

    # 1. Unknown / typo tags against the active INCAR tag vocabulary
    v66 = _load_v66_tags()
    if v66 and tags:
        unknown = sorted(k for k in tags if k not in v66)
        if unknown:
            add(
                "UNKNOWN_OR_TYPO_TAGS",
                "silent_ignore",
                "high",
                unknown,
                "Remove or fix spelling",
                "这些标签不在可用的 VASP INCAR 合法标签词表中，VASP 会静默忽略它们（可设置 VASP_TRUTH_JSON 挂载本地真源）。",
            )

    # 2. EFERMI = MIDGAP (VASP 6.4+ best practice for non-metallic systems)
    ismear = tags.get("ISMEAR")
    if tags and "EFERMI" not in tags and ismear in ("0", "-5", None):
        add(
            "MISSING_EFERMI_MIDGAP",
            "vasp64_modern",
            "medium",
            None,
            "EFERMI = MIDGAP",
            "VASP 6.4+ 推荐对半导体/绝缘体设置 EFERMI=MIDGAP，避免费米能级在带隙中任意漂移导致带电缺陷能级对齐误差。",
        )

    # 3. LASPH for DFT+U / meta-GGA / hybrid / SOC
    needs_lasph = (
        parse_fortran_bool(tags.get("LDAU")) is True
        or parse_fortran_bool(tags.get("LHFCALC")) is True
        or parse_fortran_bool(tags.get("LSORBIT")) is True
        or bool(tags.get("METAGGA"))
    )
    if needs_lasph and parse_fortran_bool(tags.get("LASPH")) is not True:
        add(
            "MISSING_LASPH",
            "physics_accuracy",
            "high",
            tags.get("LASPH"),
            "LASPH = .TRUE.",
            "DFT+U / meta-GGA / 杂化泛函 / SOC 体系必须开启 LASPH=.TRUE. 以包含 PAW 球内非球对称梯度贡献（影响总能与带隙）。",
        )

    # 4. LMAXMIX for DFT+U / SOC
    if (parse_fortran_bool(tags.get("LDAU")) is True or parse_fortran_bool(tags.get("LSORBIT")) is True) and "LMAXMIX" not in tags:
        add(
            "MISSING_LMAXMIX",
            "convergence",
            "medium",
            None,
            "LMAXMIX = 4 (d) or 6 (f)",
            "含 d/f 电子的 DFT+U 或 SOC 体系默认 LMAXMIX=2 会截断电荷混合的角动量分量，易导致 SCF 慢收敛或误收敛。",
        )

    # 5. IBRION=5 with explicit NSW (silent drift in VASP)
    if tags.get("IBRION") == "5" and "NSW" in tags:
        add(
            "FREQ_EXPLICIT_NSW_DRIFT",
            "silent_drift",
            "low",
            tags.get("NSW"),
            "Omit NSW",
            "有限差分频率计算 (IBRION=5) 中 VASP 会强制按 6*N_free+1 覆盖 NSW，手写 NSW 会触发静默漂移。",
        )

    # 6. POTCAR variant audit vs Materials Project PBE_54 recommendations
    if potcar and potcar.get("datasets"):
        non_rec: list[dict[str, str]] = []
        for d in potcar["datasets"]:
            raw = d.get("raw_symbol") or ""
            el = canonical_element(raw)
            rec = MP_PBE_54_RECOMMENDED.get(el)
            if rec and raw and raw != rec:
                non_rec.append({"element": el, "used": raw, "mp_recommended": rec})
        if non_rec:
            add(
                "POTCAR_NON_RECOMMENDED_VARIANT",
                "potcar_consistency",
                "medium",
                non_rec,
                "Align with MP PBE_54 recommended variants or document explicit override",
                "当前 POTCAR 变体与 Materials Project PBE_54 推荐半芯态（如 _pv/_sv/_d）不一致，跨体系比较形成能时需特别留意。",
            )

    # 7. Vacuum axis k-sampling waste
    if poscar and kpoints and kpoints.get("mesh"):
        vac = poscar.get("vacuum_gaps") or []
        if len(vac) == 3:
            wasted = [(ax, vac[ax], kpoints["mesh"][ax]) for ax in range(3) if vac[ax] >= 10.0 and kpoints["mesh"][ax] > 1]
            if wasted:
                add(
                    "KPOINTS_SAMPLING_VACUUM",
                    "efficiency_and_physics",
                    "medium",
                    wasted,
                    "Set mesh=1 along vacuum axes",
                    "存在 ≥10 Å 真空层但仍沿真空方向做了多 k 点采样，纯属算力浪费。",
                )

    return {
        "dir": str(calc_dir),
        "n_deltas": len(deltas),
        "deltas": deltas,
    }
