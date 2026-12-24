"""Layer 2: Deterministic cross-file VASP invariant preflight checker."""

from __future__ import annotations

import difflib
from functools import lru_cache
from pathlib import Path
from typing import Any

from .parsers import (
    expand_vasp_list,
    parse_fortran_bool,
    parse_incar,
    parse_kpoints,
    parse_poscar,
    parse_potcar,
)
from .tag_vocab import load_valid_incar_tags, tag_vocab_source

_COMMON_TYPO_HINTS: dict[str, str] = {
    "LDENSOR": "LDMATRIX",
    "LDTENSOR": "LDMATRIX",
    "LZFS": "LDMATRIX",
    "ENUCT": "ENCUT",
}


@lru_cache(maxsize=2)
def _cached_valid_tags(_source: str) -> tuple[frozenset[str], tuple[str, ...]]:
    valid = frozenset(load_valid_incar_tags())
    return valid, tuple(sorted(valid))


def _as_float(val: str | None) -> float | None:
    if val is None:
        return None
    try:
        return float(val.strip().split()[0].replace("D", "E").replace("d", "e"))
    except (ValueError, IndexError):
        return None


def _as_int(val: str | None) -> int | None:
    f = _as_float(val)
    if f is None:
        return None
    try:
        return int(round(f))
    except (ValueError, OverflowError):
        return None


def run_preflight(
    calc_dir: Path,
    *,
    binary: str | None = None,
    expected_charge: float | None = None,
) -> dict[str, Any]:
    """Validate cross-file physical & syntax invariants in a VASP directory (read-only)."""
    calc_dir = Path(calc_dir).expanduser().resolve()
    findings: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    summary: dict[str, Any] = {"dir": str(calc_dir), "binary": binary, "expected_charge": expected_charge}

    def add_error(code: str, message: str, suggested_command: str, evidence: dict[str, Any] | None = None) -> None:
        findings.append(
            {
                "severity": "error",
                "code": code,
                "message": message,
                "suggested_command": suggested_command,
                "evidence": evidence or {},
            }
        )

    def add_warning(code: str, message: str, evidence: dict[str, Any] | None = None) -> None:
        warnings.append(
            {
                "severity": "warning",
                "code": code,
                "message": message,
                "evidence": evidence or {},
            }
        )

    if not calc_dir.is_dir():
        add_error(
            "DIR_NOT_FOUND",
            f"目录不存在: {calc_dir}",
            f"ls -la {calc_dir.parent}",
        )
        return {"ok": False, "errors": findings, "warnings": warnings, "summary": summary}

    incar_path = calc_dir / "INCAR"
    poscar_path = calc_dir / "POSCAR"
    potcar_path = calc_dir / "POTCAR"
    kpoints_path = calc_dir / "KPOINTS"

    missing = [name for name, p in [("INCAR", incar_path), ("POSCAR", poscar_path), ("POTCAR", potcar_path)] if not p.is_file() or p.stat().st_size == 0]
    incar: dict[str, Any] | None = None
    poscar: dict[str, Any] | None = None
    potcar: dict[str, Any] | None = None
    kpoints: dict[str, Any] | None = None

    if incar_path.is_file() and incar_path.stat().st_size > 0:
        try:
            incar = parse_incar(incar_path)
        except Exception as exc:
            add_error("INCAR_PARSE_ERROR", f"无法解析 INCAR: {exc}", f"head -n 50 {incar_path}")

    has_kspacing = bool(incar and "KSPACING" in incar["tags"])
    if not kpoints_path.is_file() and not has_kspacing:
        missing.append("KPOINTS")

    if missing:
        add_error(
            "MISSING_REQUIRED_FILES",
            f"缺少必需的 VASP 输入文件（或为空）: {', '.join(missing)}",
            f"ls -la {calc_dir}",
            {"missing": missing},
        )

    if poscar_path.is_file() and poscar_path.stat().st_size > 0:
        try:
            poscar = parse_poscar(poscar_path)
            summary["poscar"] = {
                "vasp_format": poscar["vasp_format"],
                "species": poscar["species"],
                "counts": poscar["counts"],
                "n_species": poscar["n_species"],
                "n_atoms": poscar["n_atoms"],
                "volume": poscar["volume"],
                "min_distance_info": poscar["min_distance_info"],
            }
        except Exception as exc:
            add_error("POSCAR_PARSE_ERROR", f"无法解析 POSCAR: {exc}", f"head -n 30 {poscar_path}")

    if potcar_path.is_file() and potcar_path.stat().st_size > 0:
        try:
            potcar = parse_potcar(potcar_path)
            summary["potcar"] = {
                "n_datasets": potcar["n_datasets"],
                "elements": potcar["elements"],
                "zvals": [d["zval"] for d in potcar["datasets"]],
                "max_enmax": potcar["max_enmax"],
                "eod_count": potcar["eod_count"],
                "titel_count": potcar["titel_count"],
            }
        except Exception as exc:
            add_error("POTCAR_PARSE_ERROR", f"无法解析 POTCAR: {exc}", f"grep -n 'TITEL' {potcar_path}")

    if kpoints_path.is_file() and kpoints_path.stat().st_size > 0:
        try:
            kpoints = parse_kpoints(kpoints_path)
            summary["kpoints"] = {
                "mode": kpoints["mode"],
                "mesh": kpoints["mesh"],
                "is_gamma_only": kpoints["is_gamma_only"],
                "n_kpoints_est": kpoints["n_kpoints_est"],
            }
        except Exception as exc:
            add_error("KPOINTS_PARSE_ERROR", f"无法解析 KPOINTS: {exc}", f"cat {kpoints_path}")

    tags: dict[str, str] = incar["tags"] if incar else {}

    # Rule 1: Duplicate conflicting tags in INCAR
    if incar and incar["duplicates"]:
        add_warning(
            "INCAR_DUPLICATE_KEYS",
            f"INCAR 存在重复定义的冲突标签（VASP 采用最后出现的值）: {[d['tag'] for d in incar['duplicates']]}",
            {"duplicates": incar["duplicates"]},
        )

    # Rule 1b: Unknown / misspelled INCAR tags (VASP silently ignores unknown tags!)
    if tags:
        vocab_src = tag_vocab_source()
        valid_tags, sorted_valid_tags = _cached_valid_tags(vocab_src)
        unknown_details: list[dict[str, Any]] = []
        for raw_tag in tags:
            upper_tag = raw_tag.strip().upper()
            if not upper_tag or upper_tag in valid_tags:
                continue
            suggestions: list[str] = []
            hint = _COMMON_TYPO_HINTS.get(upper_tag)
            if hint and hint in valid_tags:
                suggestions.append(hint)
            for cand in difflib.get_close_matches(upper_tag, sorted_valid_tags, n=3, cutoff=0.72):
                if cand not in suggestions:
                    suggestions.append(cand)
            unknown_details.append({"tag": upper_tag, "suggestions": suggestions})
        if unknown_details:
            formatted = ", ".join(
                f"{item['tag']} (did you mean {'/'.join(item['suggestions'])}?)"
                if item["suggestions"]
                else item["tag"]
                for item in unknown_details
            )
            add_error(
                "UNKNOWN_INCAR_TAG",
                f"INCAR 含未知或拼错的标签（VASP 会静默忽略，导致目标物理量未计算）: {formatted}",
                f"grep -nE '^[[:space:]]*({'|'.join(item['tag'] for item in unknown_details)})' {incar_path}",
                {"unknown_tags": unknown_details, "vocab_source": vocab_src},
            )

    # Rule 2: POTCAR header corruption (TITEL=-prefixed split bug / truncated dataset)
    if potcar:
        if (
            potcar["n_datasets"] == 0
            or potcar["corrupted_segments"]
            or potcar["eod_count"] != potcar["titel_count"]
            or potcar["has_trailing_truncated_data"]
        ):
            add_error(
                "POTCAR_HEADER_CORRUPTED",
                "POTCAR 格式损坏：存在以 'TITEL =' 开头（缺少 PAW_* 首行）或 'End of Dataset' 数量不匹配的片段，会导致总能偏移数千 eV 或崩溃。",
                f"grep -nE '^( *PAW_| *TITEL| *End of Dataset)' {potcar_path} | head -n 30",
                {
                    "n_datasets": potcar["n_datasets"],
                    "eod_count": potcar["eod_count"],
                    "titel_count": potcar["titel_count"],
                    "has_trailing_truncated_data": potcar["has_trailing_truncated_data"],
                    "corrupted_segments": potcar["corrupted_segments"],
                },
            )

    # Rule 3: POSCAR vs POTCAR species count & verbatim order mismatch
    if poscar and potcar and potcar["n_datasets"] > 0:
        if poscar["n_species"] != potcar["n_datasets"]:
            add_error(
                "POSCAR_POTCAR_SPECIES_MISMATCH",
                f"POSCAR 物种数 ({poscar['n_species']}) 与 POTCAR 数据集数 ({potcar['n_datasets']}) 不一致。",
                f"grep -n 'TITEL' {potcar_path} && sed -n '6,7p' {poscar_path}",
                {
                    "poscar_species": poscar["species"],
                    "poscar_n_species": poscar["n_species"],
                    "potcar_elements": potcar["elements"],
                    "potcar_n_datasets": potcar["n_datasets"],
                },
            )
        elif poscar["vasp_format"] == 5:
            if poscar["canonical_species"] != potcar["elements"]:
                add_error(
                    "POSCAR_POTCAR_SPECIES_MISMATCH",
                    f"POSCAR 物种顺序 {poscar['canonical_species']} 与 POTCAR 顺序 {potcar['elements']} 不一致。",
                    f"grep -n 'TITEL' {potcar_path} && sed -n '6,7p' {poscar_path}",
                    {
                        "poscar_species": poscar["species"],
                        "poscar_canonical": poscar["canonical_species"],
                        "potcar_elements": potcar["elements"],
                    },
                )

    # Rule 4: Overlapping atoms in POSCAR
    if poscar:
        mdi = poscar["min_distance_info"]
        d_min = mdi.get("min_distance")
        if d_min is not None:
            pair_els = sorted(mdi.get("elements") or [])
            if d_min < 0.65:
                add_error(
                    "POSCAR_OVERLAPPING_ATOMS",
                    f"POSCAR 存在严重重叠原子：原子对 {mdi['pair']} ({mdi['elements']}) 周期性最小距离仅 {d_min} Å (< 0.65 Å)。",
                    f"head -n 25 {poscar_path}",
                    mdi,
                )
            elif d_min < 0.85 and pair_els != ["H", "H"]:
                add_warning(
                    "POSCAR_SHORT_BOND",
                    f"POSCAR 存在异常短键：原子对 {mdi['pair']} ({mdi['elements']}) 最小距离 {d_min} Å (< 0.85 Å)。",
                    mdi,
                )

    # Rule 5: ENCUT vs POTCAR ENMAX
    encut = _as_float(tags.get("ENCUT"))
    if potcar and potcar["max_enmax"] is not None:
        max_enmax = potcar["max_enmax"]
        if encut is None:
            add_warning(
                "ENCUT_OMITTED",
                f"INCAR 未显式指定 ENCUT（POTCAR max ENMAX={max_enmax:.1f} eV，建议显式设为 ≥ {max_enmax*1.3:.0f} eV）。",
                {"max_enmax": max_enmax},
            )
        elif encut < max_enmax * 0.999:
            add_error(
                "ENCUT_BELOW_ENMAX",
                f"ENCUT ({encut:.1f} eV) 低于 POTCAR 最大 ENMAX ({max_enmax:.1f} eV)，截断能不足会导致严重 Pulay 应力与错误能量。",
                f"vasp-guard preset --dir {calc_dir} --preset static_std --patch ENCUT={int(round(max_enmax * 1.3, -1))}",
                {"encut": encut, "max_enmax": max_enmax},
            )
        elif encut < max_enmax * 1.15:
            add_warning(
                "ENCUT_LOW_MARGIN",
                f"ENCUT ({encut:.1f} eV) 接近 POTCAR 最大 ENMAX ({max_enmax:.1f} eV)，体积弛豫/高精度计算建议 ≥ 1.3×ENMAX ({max_enmax*1.3:.0f} eV)。",
                {"encut": encut, "max_enmax": max_enmax},
            )

    # Rule 6: LSORBIT / LNONCOLLINEAR vs ISPIN=2 conflict (VASP 6.5+ fatal stop)
    lsorbit = parse_fortran_bool(tags.get("LSORBIT")) is True
    lnoncollinear = parse_fortran_bool(tags.get("LNONCOLLINEAR")) is True or lsorbit
    ispin = _as_int(tags.get("ISPIN"))

    if lnoncollinear and ispin == 2:
        add_error(
            "LSORBIT_ISPIN2_CONFLICT",
            "同时设置了 ISPIN=2 与 LSORBIT/LNONCOLLINEAR=.TRUE.，非共线/SOC 计算必须移除 ISPIN=2（VASP 6.5+ 会直接中止）。",
            f"sed -i '/^ *ISPIN/d' {incar_path}",
            {"ISPIN": ispin, "LSORBIT": lsorbit, "LNONCOLLINEAR": lnoncollinear},
        )

    # Rule 7: Binary vs INCAR / KPOINTS mismatch
    if binary:
        b = binary.strip().lower()
        if lnoncollinear and b in ("vasp_std", "vasp_gam"):
            add_error(
                "BINARY_FEATURE_MISMATCH",
                f"开启了 LSORBIT/LNONCOLLINEAR=.TRUE.，但目标二进制为 {binary}，必须使用 vasp_ncl。",
                f"vasp-guard preflight --dir {calc_dir} --binary vasp_ncl",
                {"binary": binary, "LSORBIT": lsorbit, "LNONCOLLINEAR": lnoncollinear},
            )
        if b == "vasp_gam" and kpoints and not kpoints["is_gamma_only"]:
            add_error(
                "BINARY_FEATURE_MISMATCH",
                f"目标二进制为 vasp_gam（仅支持 Γ 点），但 KPOINTS 为 {kpoints['mode']} {kpoints.get('mesh') or kpoints.get('n_kpoints_est')}。",
                f"vasp-guard preflight --dir {calc_dir} --binary vasp_std",
                {"binary": binary, "kpoints": summary.get("kpoints")},
            )

    # Rule 8: ISMEAR = -5 with Gamma-only or < 4 k-points
    ismear = _as_int(tags.get("ISMEAR"))
    nsw_val = _as_int(tags.get("NSW")) or 0
    if ismear == -5 and nsw_val > 0:
        add_warning(
            "ISMEAR_TETRAHEDRON_WITH_RELAX",
            f"ISMEAR=-5（四面体法）配合 NSW={nsw_val} 进行离子弛豫可能给出不准确的力/应力；建议弛豫阶段改用 ISMEAR=0/1。",
            {"ISMEAR": ismear, "NSW": nsw_val},
        )
    if ismear == -5 and kpoints:
        n_k = kpoints.get("n_kpoints_est")
        if kpoints["is_gamma_only"] or (n_k is not None and n_k < 4):
            add_error(
                "GAMMA_ISMEAR_TETRAHEDRON",
                f"ISMEAR=-5（四面体法）需要至少 4 个 k 点构成四面体，当前 KPOINTS ({kpoints['mode']}, n_k={n_k}) 会导致 VASP 直接报错退出。",
                f"sed -i 's/ISMEAR *= *-5/ISMEAR = 0/' {incar_path}",
                {"ISMEAR": ismear, "kpoints": summary.get("kpoints")},
            )

    # Rule 9: LDAU / LDAUL / LDAUU / LDAUJ length vs POSCAR verbatim species count
    ldau_flag = parse_fortran_bool(tags.get("LDAU"))
    has_ldau_arrays = any(k in tags for k in ("LDAUL", "LDAUU", "LDAUJ"))
    if (ldau_flag is True or (ldau_flag is None and has_ldau_arrays)) and poscar:
        n_sp = poscar["n_species"]
        if ldau_flag is True and not has_ldau_arrays:
            add_warning(
                "LDAU_ARRAYS_MISSING",
                "LDAU=.TRUE. 但未设置 LDAUL/LDAUU/LDAUJ，VASP 将回退默认 0 值（U 实际未生效）。",
            )
        for tag_name in ("LDAUL", "LDAUU", "LDAUJ"):
            if tag_name in tags:
                vals = expand_vasp_list(tags[tag_name])
                if len(vals) != n_sp:
                    add_error(
                        "LDAU_SPECIES_COUNT_MISMATCH",
                        f"{tag_name} 长度 ({len(vals)}) 与 POSCAR 物种行长度 ({n_sp}，含拆位重复物种) 不一致，会触发 VASP IERR=5 崩溃或静默丢弃 U 值。",
                        f"sed -n '6,7p' {poscar_path} && grep -i '^ *LDAU' {incar_path}",
                        {
                            "tag": tag_name,
                            "values": vals,
                            "length": len(vals),
                            "poscar_n_species": n_sp,
                            "poscar_species": poscar["species"],
                        },
                    )

    # Rule 10: MAGMOM count vs N_atoms (or 3*N_atoms for non-collinear)
    if "MAGMOM" in tags and poscar:
        mag_vals = expand_vasp_list(tags["MAGMOM"])
        expected_len = 3 * poscar["n_atoms"] if lnoncollinear else poscar["n_atoms"]
        if len(mag_vals) != expected_len:
            add_error(
                "MAGMOM_LENGTH_MISMATCH",
                f"MAGMOM 展开长度 ({len(mag_vals)}) 与期望值 ({expected_len} = {'3×' if lnoncollinear else ''}{poscar['n_atoms']} 原子) 不一致。",
                f"grep -i '^ *MAGMOM' {incar_path}",
                {
                    "magmom_len": len(mag_vals),
                    "expected_len": expected_len,
                    "n_atoms": poscar["n_atoms"],
                    "noncollinear": lnoncollinear,
                },
            )

    # Rule 11: NELECT audit using directory's own POTCAR ZVAL
    if poscar and potcar and poscar["n_species"] == potcar["n_datasets"]:
        zvals = [d["zval"] for d in potcar["datasets"]]
        if all(z is not None for z in zvals):
            neutral_nelect = sum(cnt * float(z) for cnt, z in zip(poscar["counts"], zvals))
            summary["neutral_nelect"] = round(neutral_nelect, 4)
            nelect_val = _as_float(tags.get("NELECT"))
            if nelect_val is not None:
                inferred_q = round(neutral_nelect - nelect_val, 4)
                summary["incar_nelect"] = nelect_val
                summary["inferred_charge"] = inferred_q
                if nelect_val <= 0:
                    add_error(
                        "NELECT_NON_POSITIVE",
                        f"INCAR 中 NELECT={nelect_val} 非正数（中性体系应为 {neutral_nelect:.2f}，中性体系不应写 NELECT=0）。",
                        f"sed -i '/^ *NELECT/d' {incar_path}",
                        {"NELECT": nelect_val, "neutral_nelect": neutral_nelect},
                    )
                elif expected_charge is not None:
                    target_nelect = neutral_nelect - expected_charge
                    if abs(nelect_val - target_nelect) > 0.05:
                        add_error(
                            "NELECT_CHARGE_MISMATCH",
                            f"NELECT={nelect_val} 与期望电荷态 q={expected_charge:+g} 不符（按本目录 POTCAR ZVAL 计算应为 {target_nelect:.2f}）。",
                            f"sed -i 's/^ *NELECT.*/NELECT = {target_nelect:.2f}/' {incar_path}",
                            {
                                "NELECT": nelect_val,
                                "expected_nelect": round(target_nelect, 4),
                                "neutral_nelect": neutral_nelect,
                                "expected_charge": expected_charge,
                                "inferred_charge": inferred_q,
                            },
                        )
                elif abs(inferred_q) > 10.0:
                    add_error(
                        "NELECT_UNPHYSICAL_DEVIATION",
                        f"INCAR 中 NELECT={nelect_val} 偏离中性电子数 {neutral_nelect:.2f} 达 {abs(inferred_q):.2f} 个电子（常见于用错 ZVAL 表或换了 POTCAR 未更新 NELECT）。",
                        f"grep -i 'NELECT' {incar_path}",
                        {"NELECT": nelect_val, "neutral_nelect": neutral_nelect, "inferred_charge": inferred_q},
                    )
            elif expected_charge is not None and abs(expected_charge) > 1e-6:
                target_nelect = neutral_nelect - expected_charge
                add_error(
                    "NELECT_MISSING_FOR_CHARGED_CELL",
                    f"期望带电态 q={expected_charge:+g}，但 INCAR 未设置 NELECT（应设为 {target_nelect:.2f}）。",
                    f"echo 'NELECT = {target_nelect:.2f}' >> {incar_path}",
                    {"expected_charge": expected_charge, "expected_nelect": round(target_nelect, 4)},
                )

    # Rule 19: Minimum electronic steps cannot exceed the iteration budget.
    nelmin = _as_int(tags.get("NELMIN"))
    nelm = _as_int(tags.get("NELM"))
    if nelmin is not None and nelm is not None and nelmin > nelm:
        add_warning(
            "NELMIN_EXCEEDS_NELM",
            f"NELMIN={nelmin} 大于 NELM={nelm}，VASP 将无法达到最小电子步数要求即退出。",
            {"NELMIN": nelmin, "NELM": nelm},
        )

    # Rule 20: Charge mixing magnitudes are inactive for non-spin-polarized cells.
    mag_mixing = {
        tag: _as_float(tags[tag])
        for tag in ("AMIX_MAG", "BMIX_MAG")
        if tag in tags and _as_float(tags[tag]) is not None
    }
    if ispin == 1 and mag_mixing:
        add_warning(
            "MAGNETIC_MIXING_NONSPIN",
            f"ISPIN=1（非自旋极化）下磁混合参数 {mag_mixing} 不生效，可移除或改用自旋极化计算。",
            {"ISPIN": ispin, **mag_mixing},
        )

    # Rule 11b: DFT+U printing is independent of enabling a Hubbard U term.
    if "LDAUPRINT" in tags and ldau_flag is not True:
        add_warning(
            "LDAUPRINT_WITHOUT_LDAU",
            f"设置了 LDAUPRINT={tags['LDAUPRINT']} 但 LDAU 未开启，该输出选项不会显示有效的 DFT+U 占据信息。",
            {"LDAUPRINT": tags["LDAUPRINT"], "LDAU": tags.get("LDAU")},
        )

    # Rule 12: LDMATRIX (ZFS D-tensor) coupled constraints
    ldmatrix = parse_fortran_bool(tags.get("LDMATRIX")) is True
    isym = _as_int(tags.get("ISYM"))
    ncore = _as_int(tags.get("NCORE"))
    if ldmatrix:
        if lnoncollinear or ispin != 2:
            add_error(
                "LDMATRIX_INCOMPATIBLE",
                "LDMATRIX=.TRUE.（ZFS D 张量）要求共线自旋极化 ISPIN=2 且不可开启 LSORBIT/LNONCOLLINEAR。",
                f"vasp-guard preset --dir {calc_dir} --preset zfs_ldmatrix --dry-run",
                {"ISPIN": ispin, "LSORBIT": lsorbit, "LNONCOLLINEAR": lnoncollinear},
            )
        if isym in (1, 2):
            add_error(
                "LDMATRIX_INCOMPATIBLE",
                f"LDMATRIX=.TRUE. 不可与 ISYM={isym} 联用（需设 ISYM=3 或 0）。",
                f"sed -i 's/ISYM *= *{isym}/ISYM = 3/' {incar_path}",
                {"ISYM": isym},
            )
        if binary and binary.strip().lower() == "vasp_gam" and ncore is not None and ncore > 1:
            add_error(
                "LDMATRIX_INCOMPATIBLE",
                f"vasp_gam + LDMATRIX=.TRUE. + NCORE={ncore}>1 在 VASP 6.5 中会静默跳过积分，必须设 NCORE=1。",
                f"sed -i 's/NCORE *= *{ncore}/NCORE = 1/' {incar_path}",
                {"binary": binary, "NCORE": ncore},
            )

    # Rule 13: Hybrid functional (LHFCALC) coupled constraints
    lhfcalc = parse_fortran_bool(tags.get("LHFCALC")) is True
    algo = tags.get("ALGO", "").strip().lower()
    if lhfcalc:
        if algo in ("fast", "veryfast", "f", "v"):
            add_error(
                "HSE_ALGO_INCOMPATIBLE",
                f"杂化泛函 LHFCALC=.TRUE. 与 ALGO={tags.get('ALGO')} 不兼容，会导致 SCF 发散或错误结果（推荐 ALGO=All 或 Damped）。",
                f"sed -i 's/^ *ALGO.*/ALGO = All/' {incar_path}",
                {"LHFCALC": True, "ALGO": tags.get("ALGO")},
            )
        if lnoncollinear and (isym is None or isym >= 0):
            add_warning(
                "SOC_HF_ISYM_UNSAFE",
                f"非共线/SOC + 杂化泛函 LHFCALC=.TRUE. 建议显式设置 ISYM=-1（当前 ISYM={isym}），避免对称性破坏时间反演导致错误结果。",
                {"ISYM": isym},
            )

    # Rule 14: Contradictory static vs cell-relax intent (NSW=0 / IBRION=-1 with ISIF=3)
    nsw = _as_int(tags.get("NSW"))
    ibrion = _as_int(tags.get("IBRION"))
    isif = _as_int(tags.get("ISIF"))
    if (nsw == 0 or ibrion == -1) and isif == 3:
        add_warning(
            "STATIC_ISIF_CONFLICT",
            f"静态计算设置 (NSW={nsw}, IBRION={ibrion}) 与 ISIF=3（晶胞弛豫）存在意图冲突。",
            {"NSW": nsw, "IBRION": ibrion, "ISIF": isif},
        )

    # Rule 15: LREAL=Auto on small cells
    lreal = tags.get("LREAL", "").strip().lower()
    if poscar and poscar["n_atoms"] < 20 and lreal in ("auto", "a", ".true.", "t", "true"):
        add_warning(
            "LREAL_AUTO_SMALL_CELL",
            f"小晶胞（{poscar['n_atoms']} 原子 < 20）开启 LREAL={tags.get('LREAL')} 会引入投影误差且无加速，建议 LREAL=.FALSE.。",
            {"n_atoms": poscar["n_atoms"], "LREAL": tags.get("LREAL")},
        )

    # Rule 16: Left-handed lattice & KPOINTS sampling along vacuum axis
    if poscar:
        if poscar.get("det_sign") == -1:
            add_warning(
                "POSCAR_LEFT_HANDED_LATTICE",
                "POSCAR 晶格基矢构成左手系（det < 0），部分后处理与对称性工具可能异常，建议交换任意两基矢转为右手系。",
                {"lattice_lengths": poscar.get("lattice_lengths")},
            )
        vac = poscar.get("vacuum_gaps") or []
        if kpoints and kpoints.get("mesh") and len(vac) == 3:
            bad_axes = [
                (ax, vac[ax], kpoints["mesh"][ax])
                for ax in range(3)
                if vac[ax] >= 10.0 and kpoints["mesh"][ax] > 1
            ]
            if bad_axes:
                add_warning(
                    "KPOINTS_ALONG_VACUUM",
                    f"POSCAR 存在 ≥10 Å 真空层但 KPOINTS 仍沿真空方向采样（(轴, 真空Å, k点数)={bad_axes}），浪费算力且无物理意义。",
                    {"vacuum_gaps": vac, "mesh": kpoints["mesh"]},
                )

    # Rule 17: Parallel / runtime layer vs physics conflicts (from VASP 6.6 vtutor rules)
    npar = _as_int(tags.get("NPAR"))
    lelf = parse_fortran_bool(tags.get("LELF")) is True
    if ncore is not None and npar is not None:
        add_error(
            "NCORE_NPAR_CONFLICT",
            f"同时设置了 NCORE={ncore} 与 NPAR={npar}，二者互斥（VASP 会优先忽略其一或直接报错）。",
            f"sed -i '/^ *NPAR/d' {incar_path}",
            {"NCORE": ncore, "NPAR": npar},
        )
    if lhfcalc and ncore is not None and ncore > 1:
        add_warning(
            "HSE_NCORE_INEFFICIENT",
            f"杂化泛函 LHFCALC=.TRUE. 下设置 NCORE={ncore}>1 在 VASP 6.x 中往往导致性能下降或触发回退，建议设 NCORE=1 并优先用 KPAR。",
            {"NCORE": ncore, "LHFCALC": True},
        )
    if lelf and ncore is not None and ncore != 1:
        add_error(
            "LELF_REQUIRES_NCORE_1",
            f"LELF=.TRUE. 要求 NCORE=1（当前 NCORE={ncore}），否则 VASP 会直接报错退出。",
            f"sed -i 's/NCORE *= *{ncore}/NCORE = 1/' {incar_path}",
            {"LELF": True, "NCORE": ncore},
        )

    # Rule 18: r2SCAN + IVDW=12 (D3-BJ) without explicit VDW_A1/A2/S8 crashes VASP 6.6 subdftd3.F
    if tags.get("METAGGA", "").strip().upper() == "R2SCAN" and _as_int(tags.get("IVDW")) == 12:
        missing_vdw = [k for k in ("VDW_S6", "VDW_S8", "VDW_A1", "VDW_A2") if k not in tags]
        if missing_vdw:
            add_error(
                "R2SCAN_D3BJ_MISSING_PARAMS",
                f"METAGGA=R2SCAN 与 IVDW=12 (D3-BJ) 联用时 VASP 6.6 无内置阻尼参数，缺少 {missing_vdw} 会直接崩溃。",
                f"vasp-guard compile --dir {calc_dir} --spec <spec.json>",
                {"missing_vdw_params": missing_vdw},
            )

    return {
        "ok": len(findings) == 0,
        "errors": findings,
        "warnings": warnings,
        "summary": summary,
    }
