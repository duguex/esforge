"""Layer 3: OUTCAR + vasprun.xml Echo Verifier & Local Singularity Dry-Run / SCF Probe."""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from .parsers import (
    canonical_element,
    parse_fortran_bool,
    parse_incar,
    parse_outcar,
    parse_poscar,
    parse_potcar,
    parse_vasprun_params,
)
from .preflight import run_preflight

SIF_ENV_VAR = "VASP_SIF_PATH"


class ProbeConfigError(ValueError):
    """Raised when the local Singularity probe image is not configured or missing."""


def resolve_sif_path(explicit: str | Path | None = None) -> Path:
    """Resolve the Singularity SIF image from --sif or the VASP_SIF_PATH environment variable."""
    raw = str(explicit).strip() if explicit else os.environ.get(SIF_ENV_VAR, "").strip()
    if not raw:
        raise ProbeConfigError(
            f"未配置 Singularity SIF 镜像路径；请设置环境变量 {SIF_ENV_VAR} 或传入 --sif。"
        )
    path = Path(raw).expanduser()
    if not path.is_file():
        raise ProbeConfigError(f"Singularity SIF 镜像不存在: {path}（请检查 {SIF_ENV_VAR} 或 --sif）")
    return path


# Parallelization & third-party (VTST) tags that VASP reads without writing to vasprun.xml <incar>
NON_XML_ECHOED_TAGS: frozenset[str] = frozenset(
    {
        "NCORE",
        "NPAR",
        "KPAR",
        "LPLANE",
        "LSCALU",
        "LSCALAPACK",
        "LSCAAWARE",
        "NSIM",
        "NBLOCK",
        "KBLOCK",
        "IMAGES",
        "SPRING",
        "LCLIMB",
        "ICHAIN",
        "IOPT",
        "MAXMOVE",
        "TIMESTEP",
        "FDSTEP",
        "LGLOBAL",
        "LAUTOSCALE",
        "INVCURV",
        "LLINEOPT",
        "STOP_ON_ERROR",
    }
)

# Known <incar> -> <parameters> tag renames in VASP vasprun.xml
XML_PARAM_ALIASES: dict[str, str] = {
    "ENCUT": "ENMAX",
}

# VASP vasprun.xml <parameters> writes only the 1st element for per-species LDAU vectors (known VASP XML quirk)
XML_VECTOR_FIRST_ONLY_QUIRK: frozenset[str] = frozenset({"LDAUL", "LDAUU", "LDAUJ"})


def _as_float(val: str | None) -> float | None:
    if val is None:
        return None
    try:
        return float(val.strip().split()[0].replace("D", "E").replace("d", "e"))
    except (ValueError, IndexError):
        return None


def _as_int(val: str | None) -> int | None:
    f = _as_float(val)
    return int(round(f)) if f is not None else None


def _values_match(tag: str, inc_entry: dict[str, str], par_entry: dict[str, str]) -> bool:
    """Compare normalized <incar> value against effective <parameters> value."""
    v_in = inc_entry["raw"].strip()
    v_par = par_entry["raw"].strip()
    t_in = inc_entry.get("type", "float")
    t_par = par_entry.get("type", "float")

    # VASP 6.4+ symbolic EFERMI modes ('MIDGAP', 'LEGACY') emit numeric 0.0 placeholder in <parameters>
    if tag == "EFERMI" and v_in.upper() in ("MIDGAP", "LEGACY"):
        try:
            return abs(float(v_par)) <= 1e-6 or v_par.upper() == v_in.upper()
        except ValueError:
            return v_par.upper() == v_in.upper()

    # VASP truncates PREC to 6 chars inside <parameters> (e.g. 'Accurate' -> 'accura')
    if tag == "PREC":
        return v_in.lower().startswith(v_par.lower()) or v_par.lower().startswith(v_in.lower())

    # VASP vasprun.xml <parameters> scalarizes LDAUL/LDAUU/LDAUJ to 1st species only
    if tag in XML_VECTOR_FIRST_ONLY_QUIRK:
        p_in = v_in.split()
        p_par = v_par.split()
        if len(p_in) >= 1 and len(p_par) == 1:
            try:
                return abs(float(p_in[0]) - float(p_par[0])) <= 1e-4
            except ValueError:
                return p_in[0] == p_par[0]

    # Special case: LREAL = Auto / O / On maps to logical T in <parameters>
    if tag == "LREAL" and t_par == "logical":
        b_par = parse_fortran_bool(v_par)
        if v_in.upper() in ("AUTO", "A", "O", "ON"):
            return b_par is True
        b_in = parse_fortran_bool(v_in)
        return b_in == b_par

    # Logical comparison
    if t_in == "logical" or t_par == "logical":
        b_in = parse_fortran_bool(v_in)
        b_par = parse_fortran_bool(v_par)
        if b_in is not None and b_par is not None:
            return b_in == b_par

    # Vector or scalar numeric comparison
    parts_in = v_in.split()
    parts_par = v_par.split()
    if len(parts_in) == len(parts_par) and parts_in:
        try:
            nums_in = [float(x.replace("D", "E").replace("d", "e")) for x in parts_in]
            nums_par = [float(x.replace("D", "E").replace("d", "e")) for x in parts_par]
            return all(abs(a - b) <= max(1e-5, 1e-4 * max(abs(a), abs(b))) for a, b in zip(nums_in, nums_par))
        except ValueError:
            pass

    # Fallback case-insensitive string comparison (e.g. PREC: 'Normal' vs 'normal')
    return " ".join(v_in.lower().split()) == " ".join(v_par.lower().split())


def diff_incar_vs_vasprun(
    disk_incar: dict[str, Any] | None,
    vasprun: dict[str, Any],
    *,
    dry_run_mode: bool = False,
) -> dict[str, Any]:
    """Compare disk INCAR -> vasprun.xml <incar> -> vasprun.xml <parameters> across all tags."""
    xml_incar = vasprun.get("incar") or {}
    xml_params = vasprun.get("parameters") or {}

    ignored_tags: list[dict[str, Any]] = []
    drifted_tags: list[dict[str, Any]] = []
    checked_tags: list[str] = []

    # 1. Disk INCAR tags that VASP never echoed into <incar> (typos / unsupported tags)
    if disk_incar and vasprun.get("has_incar"):
        for tag, raw_val in disk_incar.get("tags", {}).items():
            t_up = tag.upper()
            if t_up in NON_XML_ECHOED_TAGS:
                continue
            if t_up not in xml_incar:
                ignored_tags.append({"tag": t_up, "disk_value": raw_val})

    # 2. Every tag VASP read into <incar> vs effective value in <parameters>
    if vasprun.get("has_incar") and vasprun.get("has_parameters"):
        for tag, inc_entry in sorted(xml_incar.items()):
            param_key = XML_PARAM_ALIASES.get(tag, tag)
            if param_key not in xml_params:
                continue
            checked_tags.append(tag)
            par_entry = xml_params[param_key]
            if not _values_match(tag, inc_entry, par_entry):
                # In isolated --dry-run without WAVECAR/CHGCAR, VASP naturally falls back ISTART 1/2 -> 0
                if dry_run_mode and tag == "ISTART" and par_entry["raw"].strip() == "0":
                    continue
                drifted_tags.append(
                    {
                        "tag": tag,
                        "param_key": param_key,
                        "incar_value": inc_entry["raw"],
                        "effective_value": par_entry["raw"],
                    }
                )

    return {
        "total_xml_incar_tags": len(xml_incar),
        "total_xml_parameters": len(xml_params),
        "checked_tag_count": len(checked_tags),
        "ignored_tags": ignored_tags,
        "drifted_tags": drifted_tags,
    }


def verify_outcar(
    calc_dir: Path,
    *,
    expected_charge: float | None = None,
    probe_mode: bool = False,
    dry_run_mode: bool = False,
) -> dict[str, Any]:
    """Audit OUTCAR echo + vasprun.xml full parameter diff against disk inputs and physical bounds."""
    calc_dir = Path(calc_dir).expanduser().resolve()
    outcar_path = calc_dir / "OUTCAR"
    vasprun_path = calc_dir / "vasprun.xml"
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    def add_error(code: str, message: str, suggested_command: str, evidence: dict[str, Any] | None = None) -> None:
        errors.append(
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

    if not outcar_path.is_file() or outcar_path.stat().st_size == 0:
        add_error(
            "OUTCAR_MISSING_OR_EMPTY",
            f"OUTCAR 不存在或为空: {outcar_path}",
            f"ls -la {calc_dir}",
        )
        return {"ok": False, "errors": errors, "warnings": warnings, "outcar": None, "vasprun_diff": None}

    out = parse_outcar(outcar_path)
    incar = parse_incar(calc_dir / "INCAR") if (calc_dir / "INCAR").is_file() else None
    poscar = parse_poscar(calc_dir / "POSCAR") if (calc_dir / "POSCAR").is_file() else None
    potcar = parse_potcar(calc_dir / "POTCAR") if (calc_dir / "POTCAR").is_file() else None

    # 1. Fatal error signatures inside OUTCAR
    if out["fatal_errors"]:
        add_error(
            "OUTCAR_FATAL_ERROR",
            f"OUTCAR 检测到致命错误签名: {out['fatal_errors']}",
            f"grep -nE 'IERR|VERY BAD|ZBRENT|EDDDAV|Error|tetrahedron' {outcar_path} | tail -n 20",
            {"fatal_errors": out["fatal_errors"]},
        )

    # 2. POTCAR: echo vs TITEL = echo consistency
    if out["potcar_echo"] and out["titel_echo"]:
        if len(out["potcar_echo"]) != len(out["titel_echo"]):
            add_error(
                "OUTCAR_POTCAR_MISMATCH",
                f"OUTCAR 中 POTCAR: 回显数量 ({len(out['potcar_echo'])}) 与 TITEL = 数量 ({len(out['titel_echo'])}) 不一致。",
                f"grep -E '^( *POTCAR:| *TITEL)' {outcar_path} | head -n 20",
                {"potcar_echo": out["potcar_echo"], "titel_echo": out["titel_echo"]},
            )
        else:
            p_els = [canonical_element(x.split()[1] if len(x.split()) > 1 else x) for x in out["potcar_echo"]]
            t_els = [canonical_element(x.split()[1] if len(x.split()) > 1 else x) for x in out["titel_echo"]]
            if p_els != t_els:
                add_error(
                    "OUTCAR_POTCAR_MISMATCH",
                    f"OUTCAR 中 POTCAR: 回显元素 {p_els} 与 TITEL = 元素 {t_els} 不一致（疑似 POTCAR 头损坏）。",
                    f"grep -E '^( *POTCAR:| *TITEL)' {outcar_path} | head -n 20",
                    {"potcar_elements": p_els, "titel_elements": t_els},
                )

    # 3. Full vasprun.xml <incar> vs <parameters> diff (when vasprun.xml exists)
    vasprun_diff: dict[str, Any] | None = None
    if vasprun_path.is_file() and vasprun_path.stat().st_size > 0:
        try:
            vr = parse_vasprun_params(vasprun_path)
            if vr["has_incar"] or vr["has_parameters"]:
                vasprun_diff = diff_incar_vs_vasprun(incar, vr, dry_run_mode=dry_run_mode)
                if vasprun_diff["ignored_tags"]:
                    tags_str = ", ".join(x["tag"] for x in vasprun_diff["ignored_tags"])
                    add_error(
                        "VASPRUN_IGNORED_TAG",
                        f"磁盘 INCAR 中有 {len(vasprun_diff['ignored_tags'])} 个标签未被 VASP 读入（疑似拼写错误或无效标签）: {tags_str}",
                        f"cat {calc_dir / 'INCAR'}",
                        {"ignored_tags": vasprun_diff["ignored_tags"]},
                    )
                if vasprun_diff["drifted_tags"]:
                    drift_str = ", ".join(
                        f"{x['tag']}({x['incar_value']}->{x['effective_value']})"
                        for x in vasprun_diff["drifted_tags"]
                    )
                    add_error(
                        "VASPRUN_PARAM_DRIFT",
                        f"VASP 实际生效参数与 INCAR 存在静默漂移（共 {len(vasprun_diff['drifted_tags'])} 项）: {drift_str}",
                        f"grep -nE '{'|'.join(x['tag'] for x in vasprun_diff['drifted_tags'])}' {calc_dir / 'INCAR'} {outcar_path} | head -n 20",
                        {"drifted_tags": vasprun_diff["drifted_tags"]},
                    )
        except Exception as exc:
            add_warning("VASPRUN_PARSE_WARNING", f"解析 vasprun.xml 时跳过 XML Diff: {exc}")

    # 4. Fallback OUTCAR echo drift check (covers cases where vasprun.xml is absent)
    if incar and not (vasprun_diff and vasprun_diff["drifted_tags"]):
        tags = incar["tags"]
        req_ispin = _as_int(tags.get("ISPIN"))
        if req_ispin is not None and out["ispin"] is not None and req_ispin != out["ispin"]:
            add_error(
                "OUTCAR_TAG_DRIFT",
                f"INCAR 设置 ISPIN={req_ispin}，但 OUTCAR 实际回显 ISPIN={out['ispin']}。",
                f"grep -n 'ISPIN' {calc_dir / 'INCAR'} {outcar_path} | head -n 10",
                {"tag": "ISPIN", "incar": req_ispin, "outcar": out["ispin"]},
            )

        req_lsorbit = parse_fortran_bool(tags.get("LSORBIT"))
        if req_lsorbit is True and out["lsorbit"] is False:
            add_error(
                "OUTCAR_TAG_DRIFT",
                "INCAR 设置 LSORBIT=.TRUE.，但 OUTCAR 回显 LSORBIT=F（可能误用了 vasp_std/vasp_gam 而非 vasp_ncl）。",
                f"grep -n 'LSORBIT' {calc_dir / 'INCAR'} {outcar_path} | head -n 10",
                {"tag": "LSORBIT", "incar": True, "outcar": False},
            )

        req_ldau = parse_fortran_bool(tags.get("LDAU"))
        if req_ldau is True and out["ldau"] is False:
            add_error(
                "OUTCAR_TAG_DRIFT",
                "INCAR 设置 LDAU=.TRUE.，但 OUTCAR 回显 LDAU=F（DFT+U 被静默丢弃）。",
                f"grep -n 'LDAU' {calc_dir / 'INCAR'} {outcar_path} | head -n 10",
                {"tag": "LDAU", "incar": True, "outcar": False},
            )

        req_encut = _as_float(tags.get("ENCUT"))
        if req_encut is not None and out["encut"] is not None and abs(req_encut - out["encut"]) > 1.0:
            add_error(
                "OUTCAR_TAG_DRIFT",
                f"INCAR 设置 ENCUT={req_encut}，但 OUTCAR 回显 ENCUT={out['encut']}。",
                f"grep -n 'ENCUT' {calc_dir / 'INCAR'} {outcar_path} | head -n 10",
                {"tag": "ENCUT", "incar": req_encut, "outcar": out["encut"]},
            )

        req_nelect = _as_float(tags.get("NELECT"))
        if req_nelect is not None and out["nelect"] is not None and abs(req_nelect - out["nelect"]) > 0.05:
            add_error(
                "OUTCAR_TAG_DRIFT",
                f"INCAR 设置 NELECT={req_nelect}，但 OUTCAR 回显 NELECT={out['nelect']}。",
                f"grep -n 'NELECT' {calc_dir / 'INCAR'} {outcar_path} | head -n 10",
                {"tag": "NELECT", "incar": req_nelect, "outcar": out["nelect"]},
            )

    # 5. Expected charge vs OUTCAR NELECT
    if expected_charge is not None and poscar and potcar and out["nelect"] is not None:
        zvals = [d["zval"] for d in potcar["datasets"]]
        if len(zvals) == poscar["n_species"] and all(z is not None for z in zvals):
            neutral = sum(cnt * float(z) for cnt, z in zip(poscar["counts"], zvals))
            expected_nelect = neutral - expected_charge
            if abs(out["nelect"] - expected_nelect) > 0.05:
                add_error(
                    "OUTCAR_NELECT_MISMATCH",
                    f"OUTCAR 回显 NELECT={out['nelect']} 与期望电荷态 q={expected_charge:+g} (NELECT={expected_nelect:.2f}) 不一致。",
                    f"grep -n 'NELECT' {outcar_path} | head -n 5",
                    {"outcar_nelect": out["nelect"], "expected_nelect": round(expected_nelect, 4)},
                )

    # 6. Energy-per-atom physical sanity bound (skipped in dry-run since no SCF runs)
    epa = out["toten_per_atom"]
    if not dry_run_mode and epa is not None:
        if epa < -100.0 or epa > 20.0:
            add_error(
                "OUTCAR_ENERGY_ABSURD",
                f"单原子自由能 TOTEN/atom = {epa} eV/atom 超出物理合理区间 [-100, +20] eV/atom（常见于 POTCAR 损坏或原子重叠/SCF 爆炸）。",
                f"grep 'free  energy   TOTEN' {outcar_path} | tail -n 5",
                {"toten_per_atom": epa, "final_toten": out["final_toten"], "nions": out["nions"]},
            )

    # 7. Completion / convergence check
    if dry_run_mode:
        if not out["dry_run_completed"]:
            add_error(
                "DRY_RUN_DID_NOT_COMPLETE",
                "VASP --dry-run 未到达 'Dry run completed, exiting VASP' 即中止。",
                f"tail -n 30 {outcar_path}",
                {"dry_run_completed": False},
            )
    else:
        if not out["completed_cleanly"] and not out["dry_run_completed"]:
            if out["ionic_steps"] == 0:
                add_error(
                    "OUTCAR_CRASHED_BEFORE_STEP1",
                    "OUTCAR 在完成第一个电子/离子步前异常中止（无 TOTEN 且无 timing 收尾）。",
                    f"tail -n 30 {outcar_path}",
                    {"ionic_steps": 0, "completed_cleanly": False},
                )
            else:
                add_warning(
                    "OUTCAR_INCOMPLETE",
                    f"OUTCAR 未见正常结束标记（已完成 {out['ionic_steps']} 离子步，可能仍在运行或超时中断）。",
                    {"ionic_steps": out["ionic_steps"]},
                )

    if not probe_mode and not dry_run_mode and out["nelm_hits"] > 0:
        add_warning(
            "OUTCAR_NELM_HIT",
            f"OUTCAR 中有 {out['nelm_hits']} 个离子步达到电子步上限 NELM 未收敛（EDIFF was not reached）。",
            {"nelm_hits": out["nelm_hits"], "nelm": out["nelm"]},
        )

    for w in out["outcar_warnings"]:
        add_warning(f"OUTCAR_{w}", f"OUTCAR 包含收敛警告: {w}")

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "outcar": out,
        "vasprun_diff": vasprun_diff,
    }


def run_local_probe(
    calc_dir: Path,
    *,
    binary: str = "vasp_std",
    sif: str | Path | None = None,
    mode: str = "dry-run",
    nprocs: int = 1,
    nelm: int = 5,
    timeout: int = 120,
    expected_charge: float | None = None,
    skip_preflight: bool = False,
    keep_probe_dir: bool = False,
) -> dict[str, Any]:
    """Run an isolated local Singularity VASP probe (native --dry-run or short SCF) and verify OUTCAR + vasprun.xml."""
    calc_dir = Path(calc_dir).expanduser().resolve()
    is_dry_run = mode == "dry-run"

    preflight_res = run_preflight(calc_dir, binary=binary, expected_charge=expected_charge)
    if not skip_preflight and not preflight_res["ok"]:
        return {
            "ok": False,
            "stage": "preflight",
            "mode": mode,
            "preflight": preflight_res,
            "probe": None,
            "verify_outcar": None,
        }

    probe_dir = Path(tempfile.mkdtemp(prefix="vasp_guard_probe_"))
    try:
        for fname in ("POSCAR", "POTCAR", "KPOINTS"):
            src = calc_dir / fname
            if src.is_file():
                shutil.copy2(src, probe_dir / fname)

        if is_dry_run:
            # Preserve exact user INCAR untouched so vasprun.xml <incar> vs <parameters> diff is 100% faithful
            if (calc_dir / "INCAR").is_file():
                shutil.copy2(calc_dir / "INCAR", probe_dir / "INCAR")
            base_args = [binary, "--dry-run"]
        else:
            orig_incar = (calc_dir / "INCAR").read_text(encoding="utf-8", errors="replace") if (calc_dir / "INCAR").is_file() else ""
            filtered_lines = []
            override_keys = {"NSW", "IBRION", "NELM", "LWAVE", "LCHARG"}
            for ln in orig_incar.splitlines():
                stripped = ln.strip()
                if "=" in stripped and not stripped.startswith(("#", "!")):
                    key = stripped.split("=", 1)[0].strip().upper()
                    if key in override_keys:
                        continue
                filtered_lines.append(ln)
            filtered_lines.extend(
                [
                    "# --- vasp-guard local SCF probe overrides ---",
                    "NSW = 0",
                    "IBRION = -1",
                    f"NELM = {nelm}",
                    "LWAVE = .FALSE.",
                    "LCHARG = .FALSE.",
                    "",
                ]
            )
            (probe_dir / "INCAR").write_text("\n".join(filtered_lines), encoding="utf-8")
            base_args = [binary]

        sif_path = resolve_sif_path(sif)
        if nprocs <= 1:
            cmd = ["singularity", "exec", str(sif_path), *base_args]
        else:
            cmd = ["singularity", "exec", str(sif_path), "mpirun", "-np", str(nprocs), *base_args]

        env = os.environ.copy()
        env.setdefault("OMP_NUM_THREADS", "1" if is_dry_run else "2")
        env.setdefault("MKL_NUM_THREADS", "1" if is_dry_run else "2")

        t0 = time.monotonic()
        proc = subprocess.Popen(
            cmd,
            cwd=str(probe_dir),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
            start_new_session=True,
        )
        try:
            out_s, err_s = proc.communicate(timeout=timeout)
            elapsed = round(time.monotonic() - t0, 2)
            returncode = proc.returncode
            stdout_tail = "\n".join((out_s or "").splitlines()[-30:])
            stderr_tail = "\n".join((err_s or "").splitlines()[-20:])
            timed_out = False
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            out_s, err_s = proc.communicate()
            elapsed = round(time.monotonic() - t0, 2)
            returncode = -1
            stdout_tail = "\n".join((out_s or "").splitlines()[-30:])
            stderr_tail = "\n".join((err_s or "").splitlines()[-20:])
            timed_out = True

        outcar_res = verify_outcar(
            probe_dir,
            expected_charge=expected_charge,
            probe_mode=True,
            dry_run_mode=is_dry_run,
        )
        probe_ok = (returncode == 0) and (not timed_out) and outcar_res["ok"]

        return {
            "ok": probe_ok,
            "stage": "probe",
            "mode": mode,
            "preflight": preflight_res,
            "probe": {
                "probe_dir": str(probe_dir) if keep_probe_dir else None,
                "command": " ".join(cmd),
                "mode": mode,
                "returncode": returncode,
                "timed_out": timed_out,
                "elapsed_sec": elapsed,
                "stdout_tail": stdout_tail,
                "stderr_tail": stderr_tail,
            },
            "verify_outcar": outcar_res,
        }
    finally:
        if not keep_probe_dir:
            shutil.rmtree(probe_dir, ignore_errors=True)
