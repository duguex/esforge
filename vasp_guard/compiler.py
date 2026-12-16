"""Deterministic VASP Domain Compiler: Orthogonal CalcSpec -> Consistent 4-File VASP Input + Binary + Audit."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any

from .kpoints_gen import generate_kpoints
from .parsers import canonical_element, parse_fortran_bool, parse_kpoints, parse_poscar, parse_potcar
from .potcar_lib import build_potcar, resolve_pot_dir
from .preflight import run_preflight
from .tag_vocab import load_valid_incar_tags
from .verify import ProbeConfigError, run_local_probe

VALID_TASKS = ("relax_ions", "relax_cell", "static", "band", "freq", "zfs", "hyperfine", "dielectric", "optics")
VALID_XCS = ("pbe", "pbesol", "r2scan", "hse06", "pbe0")
VALID_VDW = ("none", "d3", "d3bj", "d4")
VALID_SPIN_MODES = ("nonmagnetic", "collinear", "noncollinear", "soc")
VALID_ACCURACY = ("draft", "standard", "tight")

# Tags managed exclusively by the orthogonal physics axes; forbidden in raw `overrides`
PROTECTED_TAGS: frozenset[str] = frozenset(
    {
        "ISPIN",
        "LSORBIT",
        "LNONCOLLINEAR",
        "NELECT",
        "NUPDOWN",
        "LDAU",
        "LDAUL",
        "LDAUU",
        "LDAUJ",
        "ENCUT",
        "IBRION",
        "NSW",
        "ISIF",
        "LHFCALC",
        "IVDW",
        "LDMATRIX",
        "LHYPERFINE",
        "NELMIN",
        "AMIX",
        "BMIX",
        "AMIX_MAG",
        "BMIX_MAG",
        "LDAUPRINT",
        "GGA_COMPAT",
    }
)

# First-class fields and their canonical INCAR spelling / owning CalcSpec axis.
_PROMOTED_TAG_FIELDS = {
    "NELMIN": ("tuning", "nelmin", int),
    "AMIX": ("tuning", "amix", float),
    "BMIX": ("tuning", "bmix", float),
    "AMIX_MAG": ("tuning", "amix_mag", float),
    "BMIX_MAG": ("tuning", "bmix_mag", float),
    "LDAUPRINT": ("physics", "ldauprint", int),
    "GGA_COMPAT": ("physics", "gga_compat", bool),
}

# Standard d-block / f-block default angular momentum l for DFT+U
_F_BLOCK = {
    "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
    "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm",
}
_D_BLOCK = {
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
}

def _load_valid_v66_tags() -> set[str]:
    return load_valid_incar_tags()


def _default_l_for_element(el: str) -> int:
    c = canonical_element(el)
    if c in _F_BLOCK:
        return 3
    if c in _D_BLOCK:
        return 2
    return 1


def _promoted_value(spec: dict[str, Any], axis: str, field: str, value_type: type) -> Any:
    """Read a promoted field from flat CalcSpec or nested CalcIR projection."""
    axis_cfg = spec.get(axis) or {}
    candidates = [axis_cfg.get(field) if isinstance(axis_cfg, dict) else None, spec.get(field)]
    raw = next((value for value in candidates if value is not None), None)
    if raw is None:
        return None
    if value_type is int and (isinstance(raw, bool) or str(raw).strip().upper() in {".TRUE.", ".FALSE.", "T", "F"}):
        return int(parse_fortran_bool(str(raw)))
    if value_type is bool:
        parsed = parse_fortran_bool(str(raw))
        if parsed is None:
            raise ValueError(f"{field} 必须是 Fortran 布尔值，得到 {raw!r}")
        return parsed
    return value_type(raw)


def _migrate_legacy_promoted_overrides(spec: dict[str, Any]) -> dict[str, Any]:
    """Accept old raw overrides without permitting them to shadow typed fields."""
    promoted_overrides = {
        str(key).strip().upper(): value
        for key, value in (spec.get("overrides") or {}).items()
        if str(key).strip().upper() in _PROMOTED_TAG_FIELDS
    }
    if not promoted_overrides:
        return spec
    migrated = dict(spec)
    overrides = dict(spec.get("overrides") or {})
    for tag, raw in promoted_overrides.items():
        axis, field, value_type = _PROMOTED_TAG_FIELDS[tag]
        value = _promoted_value({axis: {field: raw}}, axis, field, value_type)
        if _promoted_value(spec, axis, field, value_type) is not None:
            raise ValueError(f"overrides 禁止与一等字段 {field!r} 同时设置 {tag!r}")
        axis_cfg = dict(migrated.get(axis) or {})
        axis_cfg[field] = value
        migrated[axis] = axis_cfg
        for key in list(overrides):
            if str(key).strip().upper() == tag:
                del overrides[key]
    if overrides:
        migrated["overrides"] = overrides
    else:
        migrated.pop("overrides", None)
    return migrated


def compile_spec(
    calc_dir: Path,
    spec: dict[str, Any],
    *,
    dry_run_write: bool = False,
    verify_with_vasp_dryrun: bool = False,
) -> dict[str, Any]:
    """Compile an orthogonal CalcSpec + POSCAR into a consistent 4-file VASP directory (POSCAR/POTCAR/KPOINTS/INCAR)."""
    spec = _migrate_legacy_promoted_overrides(spec)
    calc_dir = Path(calc_dir).expanduser().resolve()
    calc_dir.mkdir(parents=True, exist_ok=True)
    poscar_path = calc_dir / "POSCAR"
    potcar_path = calc_dir / "POTCAR"
    kpoints_path = calc_dir / "KPOINTS"

    rationale: list[str] = []
    workflow_info: dict[str, Any] = {}

    # 0. Optional multi-step workflow inheritance (e.g. relax -> static -> band/zfs/hyperfine)
    wf_cfg = spec.get("workflow") or {}
    from_dir_raw = wf_cfg.get("from_dir")
    if from_dir_raw:
        src_dir = Path(str(from_dir_raw)).expanduser().resolve()
        if not src_dir.is_dir():
            raise ValueError(f"workflow.from_dir 目录不存在: {src_dir}")
        inherit_structure = bool(wf_cfg.get("inherit_structure", not poscar_path.is_file()))
        inherit_chgcar = bool(wf_cfg.get("inherit_chgcar", False))
        inherit_wavecar = bool(wf_cfg.get("inherit_wavecar", False))
        inherit_potcar = bool(wf_cfg.get("inherit_potcar", not potcar_path.is_file()))

        if inherit_structure:
            src_struct = src_dir / "CONTCAR" if (src_dir / "CONTCAR").is_file() and (src_dir / "CONTCAR").stat().st_size > 0 else src_dir / "POSCAR"
            if not src_struct.is_file():
                raise ValueError(f"workflow.from_dir 缺少 CONTCAR/POSCAR: {src_dir}")
            if not dry_run_write:
                shutil.copy2(src_struct, poscar_path)
            workflow_info["structure_source"] = str(src_struct)
            rationale.append(f"workflow: 从上游 {src_struct.name} 继承结构")

        if inherit_potcar and (src_dir / "POTCAR").is_file() and (src_dir / "POTCAR").stat().st_size > 0:
            if not dry_run_write:
                shutil.copy2(src_dir / "POTCAR", potcar_path)
            workflow_info["potcar_source"] = str(src_dir / "POTCAR")
            rationale.append("workflow: 继承上游 POTCAR 保持赝势严格一致")

        if inherit_chgcar and (src_dir / "CHGCAR").is_file() and (src_dir / "CHGCAR").stat().st_size > 0:
            if not dry_run_write:
                shutil.copy2(src_dir / "CHGCAR", calc_dir / "CHGCAR")
            workflow_info["chgcar_inherited"] = True

        if inherit_wavecar and (src_dir / "WAVECAR").is_file() and (src_dir / "WAVECAR").stat().st_size > 0:
            if not dry_run_write:
                shutil.copy2(src_dir / "WAVECAR", calc_dir / "WAVECAR")
            workflow_info["wavecar_inherited"] = True

    if not poscar_path.is_file():
        raise ValueError(f"编译需要目录内存在 POSCAR（或通过 workflow.from_dir 继承）: {calc_dir}")

    poscar = parse_poscar(poscar_path)

    # Read & validate orthogonal axes BEFORE writing any files
    task = str(spec.get("task", "static")).lower()
    xc = str(spec.get("xc", "pbe")).lower()
    vdw = str(spec.get("vdw", "none")).lower()
    accuracy = str(spec.get("accuracy", "standard")).lower()
    charge = float(spec.get("charge", 0.0) or 0.0)

    spin_cfg = spec.get("spin") or {}
    if isinstance(spin_cfg, str):
        spin_cfg = {"mode": spin_cfg}
    spin_mode = str(spin_cfg.get("mode", "nonmagnetic")).lower()
    nupdown = spin_cfg.get("nupdown")
    init_magmom = spin_cfg.get("init_magmom")
    saxis = spin_cfg.get("saxis")

    dft_u = spec.get("dft_u") or None
    tuning = spec.get("tuning") or {}
    overrides = spec.get("overrides") or {}
    runtime = spec.get("runtime") or {}
    potcar_cfg = spec.get("potcar") or {}
    kpoints_cfg = spec.get("kpoints") or {}

    if task not in VALID_TASKS:
        raise ValueError(f"不支持的 task={task!r}，可选: {VALID_TASKS}")
    if xc not in VALID_XCS:
        raise ValueError(f"不支持的 xc={xc!r}，可选: {VALID_XCS}")
    if vdw not in VALID_VDW:
        raise ValueError(f"不支持的 vdw={vdw!r}，可选: {VALID_VDW}")
    if spin_mode not in VALID_SPIN_MODES:
        raise ValueError(f"不支持的 spin.mode={spin_mode!r}，可选: {VALID_SPIN_MODES}")
    if accuracy not in VALID_ACCURACY:
        raise ValueError(f"不支持的 accuracy={accuracy!r}，可选: {VALID_ACCURACY}")

    # Cross-axis hard physical incompatibilities
    if task == "zfs" and spin_mode != "collinear":
        raise ValueError("task='zfs' (LDMATRIX) 要求 spin.mode='collinear'（不可用 nonmagnetic/soc）")
    if nupdown is not None and spin_mode != "collinear":
        raise ValueError("spin.nupdown 仅适用于共线自旋极化 spin.mode='collinear'")
    if runtime.get("ncore") is not None and runtime.get("npar") is not None:
        raise ValueError("runtime.ncore 与 runtime.npar 互斥，不可同时指定")

    # Check overrides against protected tags & VASP 6.6.0 truth universe
    valid_v66 = _load_valid_v66_tags()
    for raw_k in overrides:
        k_up = str(raw_k).strip().upper()
        if k_up in PROTECTED_TAGS:
            raise ValueError(
                f"overrides 禁止直接覆写受物理轴托管的标签 {k_up!r}，请通过对应高层物理轴修改"
            )
        if k_up not in valid_v66:
            raise ValueError(
                f"overrides 中标签 {k_up!r} 不在可用的 VASP INCAR 合法标签词表中"
                "（可设置 VASP_TRUTH_JSON 挂载本地真源）"
            )

    # 1. POTCAR resolution (use existing or auto-assemble from local PAW_PBE_54 library)
    potcar_build_info: dict[str, Any] = {"generated": False}
    regenerate_potcar = bool(potcar_cfg.get("regenerate", False))
    if (not potcar_path.is_file()) or potcar_path.stat().st_size == 0 or regenerate_potcar:
        pot_strategy = str(potcar_cfg.get("strategy", "mp_recommended"))
        pot_overrides = potcar_cfg.get("overrides") or None
        pot_dir_explicit = potcar_cfg.get("pot_dir")
        potcar_build_info = build_potcar(
            poscar["species"],
            pot_dir=pot_dir_explicit,
            strategy=pot_strategy,
            overrides=pot_overrides,
            out_path=None if dry_run_write else potcar_path,
        )
        rationale.append(
            f"POTCAR: 自动组装 ({pot_strategy}) -> {potcar_build_info['selected_symbols']} from {potcar_build_info['pot_dir']}"
        )
        if dry_run_write:
            # Parse temporary metadata directly from library POTCARs without writing to calc_dir
            lib_dir = resolve_pot_dir(pot_dir_explicit)
            datasets = []
            for sym in potcar_build_info["selected_symbols"]:
                d = parse_potcar(lib_dir / sym / "POTCAR")["datasets"][0]
                datasets.append(d)
            potcar = {
                "n_datasets": len(datasets),
                "corrupted_segments": [],
                "datasets": datasets,
                "elements": [d["element"] for d in datasets],
                "max_enmax": max((d["enmax"] for d in datasets if d["enmax"] is not None), default=400.0),
            }
        else:
            potcar = parse_potcar(potcar_path)
    else:
        potcar = parse_potcar(potcar_path)

    if potcar["corrupted_segments"] or potcar["n_datasets"] == 0:
        raise ValueError("POTCAR 格式损坏，拒绝编译（请先修复 POTCAR 或设置 potcar.regenerate=true）")
    if poscar["n_species"] != potcar["n_datasets"]:
        raise ValueError(
            f"POSCAR 物种数 ({poscar['n_species']}) 与 POTCAR 数据集数 ({potcar['n_datasets']}) 不一致"
        )

    # 2. KPOINTS / KSPACING resolution (use existing or auto-generate from POSCAR + accuracy/smearing)
    smearing = str(tuning.get("smearing", "auto")).lower()
    kpoints_build_info: dict[str, Any] = {"generated_file": False}
    kpoints: dict[str, Any] | None = None
    kspacing_tags: dict[str, str] = {}

    want_kgen = bool(kpoints_cfg) or (not kpoints_path.is_file())
    if want_kgen:
        kp_mode = str(kpoints_cfg.get("mode", "gamma_mesh")).lower()
        if kp_mode == "kspacing":
            kpoints_build_info = generate_kpoints(
                poscar,
                accuracy=accuracy,
                smearing=smearing,
                kpoints_cfg=kpoints_cfg,
                out_path=None,
            )
            kspacing_tags = kpoints_build_info["incar_tags"]
            if not dry_run_write and kpoints_path.is_file() and kpoints_cfg.get("remove_kpoints_file", True):
                kpoints_path.unlink()
            rationale.append(f"KPOINTS: 采用 VASP 6.4+ 原生 KSPACING={kspacing_tags['KSPACING']} (KGAMMA=.TRUE.)")
        else:
            kpoints_build_info = generate_kpoints(
                poscar,
                accuracy=accuracy,
                smearing=smearing,
                kpoints_cfg=kpoints_cfg,
                out_path=None if dry_run_write else kpoints_path,
            )
            kpoints = {
                "mode": kpoints_build_info["mode"],
                "mesh": kpoints_build_info["mesh"],
                "n_kpoints_est": kpoints_build_info["n_kpoints_est"],
                "is_gamma_only": kpoints_build_info["is_gamma_only"],
            }
            rationale.append(
                f"KPOINTS: 基于倒格矢自动生成 Gamma 网格 {kpoints['mesh']} (kspacing={kpoints_build_info['kspacing']} A^-1)"
            )
    elif kpoints_path.is_file():
        kpoints = parse_kpoints(kpoints_path)

    tags: dict[str, str] = {"SYSTEM": str(spec.get("system") or f"{calc_dir.name}_{task}")[:40]}
    tags.update(kspacing_tags)

    # 3. Accuracy & ENCUT derivation from POTCAR max(ENMAX)
    encut_mult = {"draft": 1.15, "standard": 1.30, "tight": 1.40}[accuracy]
    max_enmax = potcar.get("max_enmax") or 400.0
    derived_encut = max(400, int(math.ceil(max_enmax * encut_mult / 10.0) * 10))
    tags["PREC"] = "Normal" if accuracy == "draft" else "Accurate"
    tags["ENCUT"] = str(derived_encut)
    rationale.append(f"ENCUT={derived_encut} ({encut_mult}×max_enmax={max_enmax:.1f} eV)")

    # 4. Task axis (ionic / static / freq / zfs / hyperfine / band)
    if task == "relax_ions":
        tags.update({"IBRION": "2", "ISIF": "2", "NSW": "100", "EDIFF": "1E-5", "EDIFFG": "-0.02"})
    elif task == "relax_cell":
        tags.update({"IBRION": "2", "ISIF": "3", "NSW": "100", "EDIFF": "1E-5", "EDIFFG": "-0.02"})
    elif task == "static":
        tags.update({"IBRION": "-1", "NSW": "0", "EDIFF": "1E-6", "LORBIT": "11"})
    elif task == "band":
        tags.update({"IBRION": "-1", "NSW": "0", "EDIFF": "1E-6", "LORBIT": "11"})
        if (calc_dir / "CHGCAR").is_file() and (calc_dir / "CHGCAR").stat().st_size > 0:
            tags["ICHARG"] = "11"
        else:
            rationale.append("band: 目录无 CHGCAR，未写 ICHARG=11 以避免冷启动报错")
    elif task == "freq":
        tags.update({"IBRION": "5", "NFREE": "2", "POTIM": "0.015", "EDIFF": "1E-7"})
        rationale.append("freq: IBRION=5 省略 NSW，由 VASP 自动按自由度确定步数（避免 NSW 静默漂移）")
    elif task == "zfs":
        tags.update({"IBRION": "-1", "NSW": "0", "LDMATRIX": ".TRUE.", "ISYM": "3", "EDIFF": "1E-7"})
    elif task == "hyperfine":
        tags.update({"IBRION": "-1", "NSW": "0", "LHYPERFINE": ".TRUE.", "EDIFF": "1E-7"})
    elif task == "dielectric":
        tags.update({"IBRION": "8", "LEPSILON": ".TRUE.", "EDIFF": "1E-8"})
        rationale.append("dielectric: DFPT (IBRION=8, LEPSILON=.TRUE.) 省略 NSW 以避免静默漂移")
    elif task == "optics":
        tags.update({"IBRION": "-1", "NSW": "0", "LOPTICS": ".TRUE.", "CSHIFT": "0.1", "EDIFF": "1E-7"})

    # Safe WAVECAR restart only when WAVECAR is actually present
    if workflow_info.get("wavecar_inherited") or ((calc_dir / "WAVECAR").is_file() and (calc_dir / "WAVECAR").stat().st_size > 0 and wf_cfg.get("inherit_wavecar")):
        tags["ISTART"] = "1"
        rationale.append("workflow: 已检测到非空 WAVECAR，启用 ISTART=1 续算")

    if accuracy == "tight" and task in ("static", "relax_ions", "relax_cell"):
        tags["EDIFF"] = "1E-7"
        if "EDIFFG" in tags:
            tags["EDIFFG"] = "-0.01"

    # 5. XC axis
    non_spherical = False
    is_hybrid = xc in ("hse06", "pbe0")
    if xc == "pbe":
        tags["GGA"] = "PE"
    elif xc == "pbesol":
        tags["GGA"] = "PS"
    elif xc == "r2scan":
        tags["METAGGA"] = "R2SCAN"
        non_spherical = True
    elif xc == "hse06":
        tags.update({"LHFCALC": ".TRUE.", "HFSCREEN": "0.2", "AEXX": "0.25", "PRECFOCK": "Normal"})
        non_spherical = True
    elif xc == "pbe0":
        tags.update({"LHFCALC": ".TRUE.", "AEXX": "0.25", "PRECFOCK": "Normal"})
        non_spherical = True

    # 6. vdW axis (with r2SCAN-D3(BJ) explicit damping parameters required by VASP 6.6 subdftd3.F)
    vdw_map = {"d3": "11", "d3bj": "12", "d4": "13"}
    if vdw in vdw_map:
        tags["IVDW"] = vdw_map[vdw]
        if xc == "r2scan" and vdw == "d3bj":
            tags.update({
                "VDW_S6": "1.0",
                "VDW_S8": "0.60187490",
                "VDW_A1": "0.51559235",
                "VDW_A2": "5.77342911",
            })
            rationale.append("r2SCAN+D3(BJ): 自动注入 Ehlert 2021 阻尼参数 (VDW_S6/S8/A1/A2)，避免 VASP 6.6 subdftd3.F 报错中止")

    # 7. DFT+U axis (resolved strictly by POSCAR verbatim species order)
    max_l_u = 0
    if dft_u:
        u_map = {canonical_element(k): float(v) for k, v in (dft_u.get("u_values") or {}).items()}
        j_map = {canonical_element(k): float(v) for k, v in (dft_u.get("j_values") or {}).items()}
        l_map = {canonical_element(k): int(v) for k, v in (dft_u.get("l_values") or {}).items()}
        sp_list = poscar["canonical_species"] if poscar["vasp_format"] == 5 else potcar["elements"]
        ldaul, ldauu, ldauj = [], [], []
        for el in sp_list:
            u_val = u_map.get(el, 0.0)
            j_val = j_map.get(el, 0.0)
            if u_val > 0.0 or j_val > 0.0 or el in l_map:
                lv = l_map.get(el, _default_l_for_element(el))
                ldaul.append(str(lv))
                ldauu.append(f"{u_val:.2f}")
                ldauj.append(f"{j_val:.2f}")
                max_l_u = max(max_l_u, lv)
            else:
                ldaul.append("-1")
                ldauu.append("0.00")
                ldauj.append("0.00")
        tags["LDAU"] = ".TRUE."
        tags["LDAUTYPE"] = str(int(dft_u.get("ldautype", 2)))
        tags["LDAUL"] = " ".join(ldaul)
        tags["LDAUU"] = " ".join(ldauu)
        tags["LDAUJ"] = " ".join(ldauj)
        non_spherical = True
        rationale.append(f"DFT+U: 按 POSCAR 原始物种序 {sp_list} 展开 LDAUL/UU/UJ（支持拆位重复物种）")

    # 8. Spin & Binary axis
    recommended_binary = "vasp_std"
    if spin_mode == "nonmagnetic":
        tags["ISPIN"] = "1"
    elif spin_mode == "collinear":
        tags["ISPIN"] = "2"
        if nupdown is not None:
            tags["NUPDOWN"] = str(nupdown)
    elif spin_mode in ("noncollinear", "soc"):
        recommended_binary = "vasp_ncl"
        tags["LNONCOLLINEAR"] = ".TRUE."
        if spin_mode == "soc":
            tags["LSORBIT"] = ".TRUE."
            sx = saxis if saxis else [0, 0, 1]
            tags["SAXIS"] = " ".join(str(x) for x in sx)
            non_spherical = True
        tags["ISYM"] = "-1"
        rationale.append(f"spin={spin_mode}: 锁定 vasp_ncl、禁用 ISPIN=2、设置 ISYM=-1")

    if init_magmom:
        sp_list = poscar["canonical_species"] if poscar["vasp_format"] == 5 else potcar["elements"]
        per_atom_m = []
        for sp, cnt in zip(sp_list, poscar["counts"]):
            val = init_magmom.get(sp, init_magmom.get(canonical_element(sp), 0.0))
            for _ in range(cnt):
                if spin_mode in ("noncollinear", "soc"):
                    if isinstance(val, (list, tuple)) and len(val) == 3:
                        per_atom_m.extend(str(x) for x in val)
                    else:
                        per_atom_m.extend(["0", "0", str(val)])
                else:
                    per_atom_m.append(str(val))
        tags["MAGMOM"] = " ".join(per_atom_m)

    # 9. Charge axis (using directory's own POTCAR ZVAL)
    if abs(charge) > 1e-6:
        zvals = [float(d["zval"]) for d in potcar["datasets"]]
        neutral = sum(cnt * z for cnt, z in zip(poscar["counts"], zvals))
        target_nelect = neutral - charge
        tags["NELECT"] = f"{target_nelect:.2f}"
        rationale.append(f"NELECT={target_nelect:.2f} (本目录 POTCAR neutral={neutral:.2f}, q={charge:+g})")

    # 10. VASP 6.6 Best Practices (LASPH, LMAXMIX, LREAL, ISMEAR, EFERMI, ALGO)
    if non_spherical:
        tags["LASPH"] = ".TRUE."
        rationale.append("LASPH=.TRUE. (非球对称泛函/+U/SOC 标准要求)")
    if max_l_u >= 3:
        tags["LMAXMIX"] = "6"
    elif max_l_u >= 2 or spin_mode == "soc":
        tags["LMAXMIX"] = "4"

    # Smearing & KPOINTS coupling
    is_small_k = bool(kpoints and (kpoints["is_gamma_only"] or (kpoints.get("n_kpoints_est") or 0) < 4))
    if smearing == "metal":
        tags["ISMEAR"] = "1"
        tags["SIGMA"] = "0.1"
    can_tetra = bool(kpoints and kpoints["mode"] in ("Gamma", "Monkhorst-Pack", "Auto") and not is_small_k)
    if smearing == "insulator":
        tags["ISMEAR"] = "-5" if (can_tetra and task == "static" and not kspacing_tags) else "0"
        tags["SIGMA"] = "0.05"
        tags["EFERMI"] = "MIDGAP"
    elif smearing != "metal":
        tags["ISMEAR"] = "-5" if (can_tetra and task == "static") else "0"
        tags["SIGMA"] = "0.05"
        tags["EFERMI"] = "MIDGAP"

    # Binary refinement: vasp_gam only if non-ncl and Gamma-only KPOINTS
    if recommended_binary == "vasp_std" and kpoints and kpoints["is_gamma_only"]:
        recommended_binary = "vasp_gam"

    # LREAL coupling (never LREAL=Auto on <20 atoms or static/freq/tight)
    lreal_pref = str(tuning.get("lreal", "auto")).lower()
    if lreal_pref == "false" or poscar["n_atoms"] < 20 or task in ("static", "freq", "zfs", "hyperfine", "band", "dielectric", "optics") or accuracy == "tight":
        tags["LREAL"] = ".FALSE."
    elif lreal_pref == "true":
        tags["LREAL"] = "Auto"
    else:
        tags["LREAL"] = "Auto"

    # SCF stability tuning (safe with HSE & r2SCAN!)
    scf_stab = str(tuning.get("scf_stability", "default")).lower()
    if is_hybrid:
        tags["ALGO"] = "Damped" if scf_stab == "damped" else "All"
        tags["TIME"] = "0.3" if scf_stab in ("robust", "damped") else "0.4"
        tags["NELM"] = "120" if scf_stab in ("robust", "damped") else "80"
        if "ISYM" not in tags:
            tags["ISYM"] = "3"
            rationale.append("hybrid: 默认设 ISYM=3（VASP 6.x Fock 交换推荐对称性）")
    elif xc == "r2scan":
        tags["ALGO"] = "All" if scf_stab != "damped" else "Damped"
        tags["NELM"] = "150"
        rationale.append("r2SCAN: 采用 ALGO=All 提升 meta-GGA SCF 收敛稳定性")
    else:
        if scf_stab == "damped":
            tags["ALGO"] = "Damped"
            tags["TIME"] = "0.4"
            tags["NELM"] = "150"
        elif scf_stab == "robust":
            tags["ALGO"] = "All"
            tags["NELM"] = "150"
        else:
            tags["ALGO"] = "Normal"
            tags["NELM"] = "100"

    # Slab dipole correction (IDIPOL / LDIPOL)
    dip_ax = tuning.get("dipole_axis")
    if dip_ax is not None:
        if str(dip_ax).lower() == "auto":
            vac = poscar.get("vacuum_gaps") or [0.0, 0.0, 0.0]
            vac_axes = [i + 1 for i, g in enumerate(vac) if g >= 8.0]
            if len(vac_axes) == 1:
                tags["IDIPOL"] = str(vac_axes[0])
                tags["LDIPOL"] = ".TRUE."
                rationale.append(f"slab dipole: 自动识别真空轴 axis={vac_axes[0]}，开启 IDIPOL={vac_axes[0]} + LDIPOL=.TRUE.")
        elif int(dip_ax) in (1, 2, 3, 4):
            tags["IDIPOL"] = str(int(dip_ax))
            tags["LDIPOL"] = ".TRUE."
            rationale.append(f"slab dipole: 开启 IDIPOL={int(dip_ax)} + LDIPOL=.TRUE.")

    # Symmetry tuning
    sym_pref = str(tuning.get("symmetry", "auto")).lower()
    if sym_pref == "off" and "ISYM" not in tags:
        tags["ISYM"] = "0"
    elif sym_pref == "kpoints_only" and "ISYM" not in tags:
        tags["ISYM"] = "3"

    # Output writing
    wo = str(tuning.get("write_outputs", "minimal")).lower()
    if wo == "minimal":
        tags["LWAVE"] = ".FALSE."
        tags["LCHARG"] = ".FALSE."
    elif wo == "charge":
        tags["LWAVE"] = ".FALSE."
        tags["LCHARG"] = ".TRUE."
    elif wo == "wave_and_charge":
        tags["LWAVE"] = ".TRUE."
        tags["LCHARG"] = ".TRUE."

    # Hardware / runtime layer (decoupled from physics, with hard conflict guard)
    if runtime.get("ncore") is not None:
        nc = int(runtime["ncore"])
        if task == "zfs" and recommended_binary == "vasp_gam" and nc > 1:
            nc = 1
            rationale.append("runtime: vasp_gam + LDMATRIX 自动将 NCORE 钳位为 1（避免静默跳过积分）")
        tags["NCORE"] = str(nc)
    elif runtime.get("npar") is not None:
        tags["NPAR"] = str(int(runtime["npar"]))
    if runtime.get("kpar") is not None:
        tags["KPAR"] = str(int(runtime["kpar"]))
    if runtime.get("nsim") is not None:
        tags["NSIM"] = str(int(runtime["nsim"]))

    # Promoted SCF / DFT+U / GGA controls remain typed and override-protected.
    for tag, (axis, field, value_type) in _PROMOTED_TAG_FIELDS.items():
        value = _promoted_value(spec, axis, field, value_type)
        if value is not None:
            if value_type is bool:
                tags[tag] = ".TRUE." if value else ".FALSE."
            elif value_type is int:
                tags[tag] = str(value)
            else:
                tags[tag] = str(value)

    # Controlled overrides (already checked against PROTECTED_TAGS & VASP 6.6.0 truth universe)
    for k, v in overrides.items():
        k_up = str(k).strip().upper()
        if isinstance(v, bool):
            tags[k_up] = ".TRUE." if v else ".FALSE."
        else:
            tags[k_up] = str(v)

    incar_lines = [
        f"# Compiled by vasp_guard.compiler (task={task}, xc={xc}, spin={spin_mode}, vdw={vdw}, q={charge:g})",
        *[f"{k} = {v}" for k, v in tags.items()],
        "",
    ]
    incar_text = "\n".join(incar_lines)

    if not dry_run_write:
        (calc_dir / "INCAR").write_text(incar_text, encoding="utf-8")

    preflight_res = None
    vasp_dryrun_res = None
    if not dry_run_write:
        preflight_res = run_preflight(calc_dir, binary=recommended_binary, expected_charge=charge if abs(charge) > 1e-6 else None)
        if verify_with_vasp_dryrun or bool(overrides):
            try:
                vasp_dryrun_res = run_local_probe(
                    calc_dir,
                    binary=recommended_binary,
                    mode="dry-run",
                    timeout=60,
                    expected_charge=charge if abs(charge) > 1e-6 else None,
                )
            except ProbeConfigError:
                if verify_with_vasp_dryrun:
                    raise
                vasp_dryrun_res = None

    return {
        "spec": spec,
        "recommended_binary": recommended_binary,
        "tags": tags,
        "incar_text": incar_text,
        "potcar_build": potcar_build_info,
        "kpoints_build": kpoints_build_info,
        "workflow": workflow_info,
        "rationale": rationale,
        "preflight": preflight_res,
        "vasp_dryrun": vasp_dryrun_res,
    }
