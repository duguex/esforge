#!/usr/bin/env python3
"""ADR-0012 Agent-Ready CLI for vasp_guard (pure JSON envelope/v2, no --human flag)."""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

from dft_utils.agent_contract import (
    CAPABILITIES_SCHEMA,
    ENVELOPE_SCHEMA,
    SelfCorrectingArgumentParser,
    emit_envelope,
    make_envelope,
)

from . import __version__
from .compiler import compile_spec
from .decompiler import decompile_dir
from .preflight import run_preflight
from .presets import PRESETS, build_incar_from_preset
from .verify import ProbeConfigError, run_local_probe, verify_outcar
from .veteran_audit import audit_veteran_deltas


def cmd_capabilities(args: Any) -> int:
    payload = {
        "schema": CAPABILITIES_SCHEMA,
        "tool": "vasp-guard",
        "version": __version__,
        "envelope_schema": ENVELOPE_SCHEMA,
        "supports_unsafe_override": False,
        "code_mode_sdk": None,
        "human_only": [],
        "commands": [
            {
                "name": "capabilities",
                "summary": "输出 vasp-guard 能力清单与风险标记（只读）",
                "supports_detail_level": False,
                "requires_canary_token": False,
                "human_only": False,
                "risk": {"read_only": True, "destructive": False, "idempotent": True, "open_world": False},
                "examples": ["vasp-guard capabilities"],
            },
            {
                "name": "compile",
                "summary": "确定性 VASP 领域编译器：将正交 CalcSpec JSON 编译为物理一致的 4 文件输入并内置 Preflight 与可选 --dry-run 全量核验",
                "supports_detail_level": False,
                "requires_canary_token": False,
                "human_only": False,
                "risk": {"read_only": False, "destructive": False, "idempotent": True, "open_world": False},
                "examples": [
                    "vasp-guard compile --dir ./calc --spec ./spec.json --dry-run",
                    "vasp-guard compile --dir ./calc --spec ./spec.json --verify-dry-run",
                ],
            },
            {
                "name": "decompile",
                "summary": "确定性 VASP 反向编译器：从现有 VASP 计算目录提取正交 CalcSpec JSON、语义摘要、拼写/冲突诊断，并支持闭环 Round-Trip 自检（只读，除非指定 --out-spec）",
                "supports_detail_level": False,
                "requires_canary_token": False,
                "human_only": False,
                "risk": {"read_only": True, "destructive": False, "idempotent": True, "open_world": False},
                "examples": [
                    "vasp-guard decompile --dir ./calc",
                    "vasp-guard decompile --dir ./calc --roundtrip-check --out-spec ./spec.json",
                ],
            },
            {
                "name": "preset",
                "summary": "Layer 1: 基于物理一致的 Preset + Patch 生成 INCAR 并自动跑 Layer 2 Preflight",
                "supports_detail_level": False,
                "requires_canary_token": False,
                "human_only": False,
                "risk": {"read_only": False, "destructive": False, "idempotent": True, "open_world": False},
                "examples": [
                    "vasp-guard preset --dir ./calc --preset static_std --dry-run",
                    "vasp-guard preset --dir ./defect --preset defect_relax --charge -1 --patch ENCUT=500",
                ],
            },
            {
                "name": "preflight",
                "summary": "Layer 2: 跨文件物理与语法不变量预检（INCAR+POSCAR+KPOINTS+POTCAR，只读）",
                "supports_detail_level": False,
                "requires_canary_token": False,
                "human_only": False,
                "risk": {"read_only": True, "destructive": False, "idempotent": True, "open_world": False},
                "examples": [
                    "vasp-guard preflight --dir ./calc --binary vasp_std",
                    "vasp-guard preflight --dir ./defect --charge -1",
                ],
            },
            {
                "name": "verify-outcar",
                "summary": "Layer 3: 校验 OUTCAR 回显与磁盘输入及物理合理性（只读）",
                "supports_detail_level": False,
                "requires_canary_token": False,
                "human_only": False,
                "risk": {"read_only": True, "destructive": False, "idempotent": True, "open_world": False},
                "examples": ["vasp-guard verify-outcar --dir ./calc"],
            },
            {
                "name": "probe",
                "summary": "Layer 3: 在隔离临时目录运行本地 VASP 原生 --dry-run（默认）或短 SCF 探针，执行 OUTCAR + vasprun.xml 全量参数 Diff",
                "supports_detail_level": False,
                "requires_canary_token": False,
                "human_only": False,
                "risk": {"read_only": True, "destructive": False, "idempotent": True, "open_world": False},
                "examples": ["vasp-guard probe --dir ./calc --binary vasp_std --nprocs 2 --nelm 5"],
            },
            {
                "name": "veteran-audit",
                "summary": "老手盲区审计：对照合法 VASP INCAR 标签词表与现代最佳实践输出改进建议（只读）",
                "supports_detail_level": False,
                "requires_canary_token": False,
                "human_only": False,
                "risk": {"read_only": True, "destructive": False, "idempotent": True, "open_world": False},
                "examples": ["vasp-guard veteran-audit --dir ./calc"],
            },
            {
                "name": "audit-tree",
                "summary": "批量只读扫描目录树中的 VASP 计算目录，汇总 preflight 与 OUTCAR 体检报告",
                "supports_detail_level": False,
                "requires_canary_token": False,
                "human_only": False,
                "risk": {"read_only": True, "destructive": False, "idempotent": True, "open_world": False},
                "examples": ["vasp-guard audit-tree --root /mnt/shared/home --limit 100"],
            },
        ],
        "deprecated": [],
    }
    print(json.dumps(payload, ensure_ascii=False, indent=None if args.compact else 2))
    return 0


def cmd_compile(args: Any) -> int:
    spec_path = Path(args.spec)
    if not spec_path.is_file():
        emit_envelope(
            make_envelope(
                "blocked",
                f"找不到意图契约文件: {spec_path}",
                error_code="SPEC_NOT_FOUND",
                suggested_command=f"ls -la {spec_path.parent}",
            )
        )
        return 2
    try:
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        res = compile_spec(
            Path(args.dir),
            spec,
            dry_run_write=args.dry_run,
            verify_with_vasp_dryrun=args.verify_dry_run,
        )
    except (ValueError, json.JSONDecodeError) as exc:
        emit_envelope(
            make_envelope(
                "blocked",
                f"编译失败: {exc}",
                error_code="COMPILE_SPEC_INVALID",
                suggested_command=f"cat {spec_path}",
            )
        )
        return 2

    pf = res.get("preflight")
    vd = res.get("vasp_dryrun")
    if pf is not None and not pf["ok"]:
        first = pf["errors"][0]
        emit_envelope(
            make_envelope(
                "blocked",
                f"编译产物未通过内置 Preflight（{first['code']}: {first['message']}）",
                error_code=first["code"],
                suggested_command=first["suggested_command"],
                artifacts=res,
            )
        )
        return 2
    if vd is not None and not vd["ok"]:
        vo = vd.get("verify_outcar") or {}
        errs = vo.get("errors") or []
        code = errs[0]["code"] if errs else "COMPILE_DRYRUN_FAILED"
        msg = errs[0]["message"] if errs else "内置 VASP --dry-run 自检未通过"
        emit_envelope(
            make_envelope(
                "failed",
                f"编译产物未通过内置 VASP --dry-run 核验（{code}: {msg}）",
                error_code=code,
                suggested_command=f"cat {spec_path}",
                artifacts=res,
            )
        )
        return 1

    emit_envelope(
        make_envelope(
            "ok",
            f"编译通过：推荐二进制 {res['recommended_binary']}，生成 {len(res['tags'])} 个 INCAR 标签。",
            artifacts=res,
        )
    )
    return 0


def cmd_decompile(args: Any) -> int:
    try:
        res = decompile_dir(
            Path(args.dir),
            include_extra_overrides=args.include_extra_overrides,
            roundtrip_check=args.roundtrip_check or args.verify_dry_run,
            verify_dryrun=args.verify_dry_run,
        )
    except ValueError as exc:
        emit_envelope(
            make_envelope(
                "blocked",
                f"反编译失败: {exc}",
                error_code="DECOMPILE_INPUT_INVALID",
                suggested_command=f"ls -la {args.dir}",
            )
        )
        return 2

    if args.out_spec:
        out_path = Path(args.out_spec).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(res["spec"], ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        res["out_spec"] = str(out_path)

    warnings: list[str] = []
    if res["unknown_or_typo_tags"]:
        warnings.append(
            f"发现 {len(res['unknown_or_typo_tags'])} 个非 VASP 6.6.0 合法标签（疑似拼写错误）: {sorted(res['unknown_or_typo_tags'].keys())}"
        )
    warnings.extend(res["dropped_conflicts"])

    rt = res.get("roundtrip")
    if rt is not None and not rt["ok"]:
        emit_envelope(
            make_envelope(
                "failed",
                f"反编译完成，但闭环 Round-Trip 自检未通过（mismatches={rt['semantic_mismatches']}, preflight_ok={rt['preflight_ok']}, dryrun_ok={rt['dryrun_ok']}）。",
                error_code="DECOMPILE_ROUNDTRIP_FAILED",
                suggested_command=f"vasp-guard preflight --dir {args.dir}",
                warnings=warnings,
                artifacts=res,
            )
        )
        return 1

    summary = f"反编译完成：{res['semantic_summary']}"
    if rt is not None:
        summary += " [Round-Trip PASS]"
    emit_envelope(
        make_envelope(
            "ok",
            summary,
            warnings=warnings,
            artifacts=res,
        )
    )
    return 0


def cmd_preset(args: Any) -> int:
    if args.list_presets:
        emit_envelope(
            make_envelope(
                "ok",
                f"可用预设共 {len(PRESETS)} 个。",
                artifacts={
                    "presets": {
                        k: {"description": v["description"], "recommended_binary": v["recommended_binary"]}
                        for k, v in PRESETS.items()
                    }
                },
            )
        )
        return 0

    if not args.dir or not args.preset:
        emit_envelope(
            make_envelope(
                "blocked",
                "使用 preset 需同时指定 --dir 与 --preset（或使用 --list-presets 查看可用预设）。",
                error_code="MISSING_PRESET_ARGS",
                suggested_command="vasp-guard preset --list-presets",
            )
        )
        return 2

    try:
        res = build_incar_from_preset(
            Path(args.dir),
            args.preset,
            patches=args.patch,
            charge=args.charge,
            dry_run=args.dry_run,
        )
    except ValueError as exc:
        emit_envelope(
            make_envelope(
                "blocked",
                str(exc),
                error_code="INVALID_PRESET_OR_PATCH",
                suggested_command="vasp-guard preset --list-presets",
            )
        )
        return 2

    pf = res.get("preflight")
    if pf is not None and not pf["ok"]:
        first_err = pf["errors"][0]
        emit_envelope(
            make_envelope(
                "blocked",
                f"Preset={args.preset} 已生成 INCAR，但 Layer 2 预检拦截了 {len(pf['errors'])} 项错误（首项：{first_err['code']}）。",
                error_code=first_err["code"],
                suggested_command=first_err["suggested_command"],
                warnings=[w["message"] for w in pf["warnings"]],
                artifacts=res,
            )
        )
        return 2

    action = "已预览（dry-run）" if args.dry_run else "已生成并写入 INCAR"
    emit_envelope(
        make_envelope(
            "ok",
            f"Preset={args.preset} {action}，推荐二进制 {res['recommended_binary']}。",
            warnings=[w["message"] for w in (pf["warnings"] if pf else [])],
            next_actions=[
                f"vasp-guard preflight --dir {args.dir} --binary {res['recommended_binary']}",
                f"vasp-guard probe --dir {args.dir} --binary {res['recommended_binary']}",
            ],
            artifacts=res,
        )
    )
    return 0


def cmd_preflight(args: Any) -> int:
    res = run_preflight(
        Path(args.dir),
        binary=args.binary,
        expected_charge=args.charge,
    )
    if not res["ok"]:
        first = res["errors"][0]
        emit_envelope(
            make_envelope(
                "blocked",
                f"Preflight 拦截：{len(res['errors'])} 项错误（首项 {first['code']}: {first['message']}）",
                error_code=first["code"],
                suggested_command=first["suggested_command"],
                warnings=[f"{w['code']}: {w['message']}" for w in res["warnings"]],
                artifacts=res,
            )
        )
        return 2

    emit_envelope(
        make_envelope(
            "ok",
            f"Preflight 通过（0 错误，{len(res['warnings'])} 警告）。",
            warnings=[f"{w['code']}: {w['message']}" for w in res["warnings"]],
            next_actions=[
                f"vasp-guard probe --dir {args.dir} --binary {args.binary or 'vasp_std'}"
            ],
            artifacts=res,
        )
    )
    return 0


def cmd_verify_outcar(args: Any) -> int:
    res = verify_outcar(Path(args.dir), expected_charge=args.charge)
    if not res["ok"]:
        first = res["errors"][0]
        emit_envelope(
            make_envelope(
                "failed",
                f"OUTCAR 回显校验未通过：{len(res['errors'])} 项错误（首项 {first['code']}: {first['message']}）",
                error_code=first["code"],
                suggested_command=first["suggested_command"],
                warnings=[f"{w['code']}: {w['message']}" for w in res["warnings"]],
                artifacts=res,
            )
        )
        return 1

    out = res["outcar"]
    emit_envelope(
        make_envelope(
            "ok",
            f"OUTCAR 回显校验通过（TOTEN/atom={out.get('toten_per_atom')} eV，NELECT={out.get('nelect')}，ENCUT={out.get('encut')}）。",
            warnings=[f"{w['code']}: {w['message']}" for w in res["warnings"]],
            artifacts=res,
        )
    )
    return 0


def cmd_probe(args: Any) -> int:
    try:
        res = run_local_probe(
            Path(args.dir),
            binary=args.binary,
            sif=args.sif,
            mode=args.mode,
            nprocs=args.nprocs,
            nelm=args.nelm,
            timeout=args.timeout,
            expected_charge=args.charge,
            skip_preflight=args.skip_preflight,
            keep_probe_dir=args.keep_probe_dir,
        )
    except ProbeConfigError as exc:
        emit_envelope(
            make_envelope(
                "blocked",
                str(exc),
                error_code="PROBE_SIF_INVALID",
                suggested_command="export VASP_SIF_PATH=/path/to/vasp.sif",
            )
        )
        return 2
    if not res["ok"]:
        if res["stage"] == "preflight":
            first = res["preflight"]["errors"][0]
            emit_envelope(
                make_envelope(
                    "blocked",
                    f"Probe 启动前已被 Layer 2 Preflight 拦截（{first['code']}: {first['message']}）",
                    error_code=first["code"],
                    suggested_command=first["suggested_command"],
                    artifacts=res,
                )
            )
            return 2
        vo = res.get("verify_outcar") or {}
        errs = vo.get("errors") or []
        first_code = errs[0]["code"] if errs else "PROBE_VASP_FAILED"
        first_msg = errs[0]["message"] if errs else f"VASP 探针退出码 {res['probe']['returncode']}"
        emit_envelope(
            make_envelope(
                "failed",
                f"本地 VASP 探针失败（{first_code}: {first_msg}）",
                error_code=first_code,
                suggested_command=f"vasp-guard preflight --dir {args.dir} --binary {args.binary}",
                artifacts=res,
            )
        )
        return 1

    out = res["verify_outcar"]["outcar"]
    vd = res["verify_outcar"].get("vasprun_diff") or {}
    if args.mode == "dry-run":
        ok_msg = (
            f"本地 VASP --dry-run 探针通过（耗时 {res['probe']['elapsed_sec']}s，"
            f"vasprun.xml 全量核验 {vd.get('checked_tag_count', 0)} 个 INCAR 标签 / "
            f"{vd.get('total_xml_parameters', 0)} 项生效参数，0 漂移 0 忽略）。"
        )
    else:
        ok_msg = (
            f"本地 VASP SCF 探针通过（耗时 {res['probe']['elapsed_sec']}s，"
            f"TOTEN/atom={out.get('toten_per_atom')} eV，OUTCAR/vasprun.xml 回显一致）。"
        )
    emit_envelope(
        make_envelope(
            "ok",
            ok_msg,
            warnings=[f"{w['code']}: {w['message']}" for w in res["verify_outcar"]["warnings"]],
            artifacts=res,
        )
    )
    return 0


def _discover_vasp_dirs(root: Path, limit: int, max_depth: int) -> list[Path]:
    found: list[Path] = []
    root_depth = len(root.parts)
    for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        p = Path(dirpath)
        depth = len(p.parts) - root_depth
        if depth >= max_depth:
            dirnames[:] = []
        dirnames[:] = [
            d for d in sorted(dirnames)
            if not d.startswith(".") and d not in ("__pycache__", "node_modules", ".venv", "venv")
        ]
        fset = set(filenames)
        if {"INCAR", "POSCAR", "POTCAR"}.issubset(fset):
            found.append(p)
            if len(found) >= limit:
                break
    return found


def cmd_veteran_audit(args: Any) -> int:
    res = audit_veteran_deltas(Path(args.dir))
    emit_envelope(
        make_envelope(
            "ok",
            f"老手盲区审计完成：发现 {res['n_deltas']} 项可优化/易遗漏参数建议。",
            artifacts=res,
        )
    )
    return 0


def cmd_audit_tree(args: Any) -> int:
    root = Path(args.root).expanduser().resolve()
    if not root.is_dir():
        emit_envelope(
            make_envelope(
                "blocked",
                f"扫描根目录不存在: {root}",
                error_code="DIR_NOT_FOUND",
                suggested_command=f"ls -la {root.parent}",
            )
        )
        return 2

    dirs = _discover_vasp_dirs(root, limit=args.limit, max_depth=args.max_depth)
    preflight_error_counts: Counter[str] = Counter()
    preflight_warning_counts: Counter[str] = Counter()
    outcar_error_counts: Counter[str] = Counter()
    outcar_warning_counts: Counter[str] = Counter()

    preflight_passed = 0
    preflight_blocked = 0
    outcar_checked = 0
    outcar_passed = 0
    outcar_failed = 0
    flagged_examples: list[dict[str, Any]] = []

    for d in dirs:
        pf = run_preflight(d)
        if pf["ok"]:
            preflight_passed += 1
        else:
            preflight_blocked += 1
        for e in pf["errors"]:
            preflight_error_counts[e["code"]] += 1
        for w in pf["warnings"]:
            preflight_warning_counts[w["code"]] += 1

        vo = None
        if args.with_outcar and (d / "OUTCAR").is_file():
            outcar_checked += 1
            vo = verify_outcar(d)
            if vo["ok"]:
                outcar_passed += 1
            else:
                outcar_failed += 1
            for e in vo["errors"]:
                outcar_error_counts[e["code"]] += 1
            for w in vo["warnings"]:
                outcar_warning_counts[w["code"]] += 1

        if (not pf["ok"]) or (vo is not None and not vo["ok"]):
            if len(flagged_examples) < args.max_examples:
                flagged_examples.append(
                    {
                        "dir": str(d),
                        "preflight_errors": [
                            {"code": e["code"], "message": e["message"]} for e in pf["errors"]
                        ],
                        "outcar_errors": [
                            {"code": e["code"], "message": e["message"]} for e in (vo["errors"] if vo else [])
                        ],
                    }
                )

    emit_envelope(
        make_envelope(
            "ok",
            f"已只读扫描 {len(dirs)} 个 VASP 目录：Preflight 通过 {preflight_passed} / 拦截 {preflight_blocked}；OUTCAR 校验 {outcar_checked} 个（通过 {outcar_passed} / 异常 {outcar_failed}）。",
            artifacts={
                "root": str(root),
                "scanned_dirs": len(dirs),
                "preflight": {
                    "passed": preflight_passed,
                    "blocked": preflight_blocked,
                    "error_counts": dict(preflight_error_counts.most_common()),
                    "warning_counts": dict(preflight_warning_counts.most_common()),
                },
                "outcar": {
                    "checked": outcar_checked,
                    "passed": outcar_passed,
                    "failed": outcar_failed,
                    "error_counts": dict(outcar_error_counts.most_common()),
                    "warning_counts": dict(outcar_warning_counts.most_common()),
                },
                "flagged_examples": flagged_examples,
            },
        )
    )
    return 0


def build_parser() -> SelfCorrectingArgumentParser:
    parser = SelfCorrectingArgumentParser(
        prog="vasp-guard",
        description="3-Layer VASP Correctness Guardrail (ADR-0012 pure JSON envelope/v2)",
        suggested_command="vasp-guard capabilities",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_cap = sub.add_parser("capabilities", help="输出能力清单", suggested_command="vasp-guard capabilities")
    p_cap.add_argument("--compact", action="store_true", help="输出单行 JSON，减少 Agent 读取开销")
    p_cap.set_defaults(func=cmd_capabilities)

    p_cmp = sub.add_parser("compile", help="确定性 VASP 编译器：将正交 CalcSpec JSON 编译为 4 文件输入", suggested_command="vasp-guard compile --dir <calc_dir> --spec <spec.json>")
    p_cmp.add_argument("--dir", required=True, help="计算目录（至少包含 POSCAR）")
    p_cmp.add_argument("--spec", required=True, help="高层物理意图 JSON 文件路径")
    p_cmp.add_argument("--dry-run", action="store_true", help="仅预览不写入磁盘")
    p_cmp.add_argument("--verify-dry-run", action="store_true", help="编译后立刻调用本机 VASP --dry-run + vasprun.xml 全量自检")
    p_cmp.set_defaults(func=cmd_compile)

    p_dec = sub.add_parser("decompile", help="确定性 VASP 反向编译器：从现有 VASP 目录提取 CalcSpec JSON 与语义摘要", suggested_command="vasp-guard decompile --dir <calc_dir>")
    p_dec.add_argument("--dir", required=True, help="包含 INCAR/POSCAR/POTCAR 的计算目录")
    p_dec.add_argument("--include-extra-overrides", action="store_true", help="将非轴托管的合法 VASP 6.6.0 标签一并收入 spec.overrides")
    p_dec.add_argument("--roundtrip-check", action="store_true", help="在隔离临时目录执行 decompile -> compile -> re-decompile 闭环一致性自检")
    p_dec.add_argument("--verify-dry-run", action="store_true", help="闭环自检时额外运行本机 VASP 6.6.1 --dry-run 全量核验")
    p_dec.add_argument("--out-spec", default=None, help="可选：将反编译得到的 CalcSpec JSON 写入指定文件")
    p_dec.set_defaults(func=cmd_decompile)

    p_pre = sub.add_parser("preset", help="Layer 1: Preset + Patch INCAR 生成", suggested_command="vasp-guard preset --list-presets")
    p_pre.add_argument("--dir", help="计算目录路径")
    p_pre.add_argument("--preset", choices=sorted(PRESETS.keys()), help="预设名称")
    p_pre.add_argument("--patch", action="append", default=[], help="显式覆写项 KEY=VALUE（可重复）")
    p_pre.add_argument("--charge", type=float, default=None, help="期望电荷态 q（自动按 POTCAR ZVAL 计算 NELECT）")
    p_pre.add_argument("--dry-run", action="store_true", help="仅预览不写入磁盘")
    p_pre.add_argument("--list-presets", action="store_true", help="列出全部可用预设")
    p_pre.set_defaults(func=cmd_preset)

    p_pf = sub.add_parser("preflight", help="Layer 2: 跨文件物理不变量预检", suggested_command="vasp-guard preflight --dir <calc_dir>")
    p_pf.add_argument("--dir", required=True, help="计算目录路径")
    p_pf.add_argument("--binary", choices=["vasp_std", "vasp_gam", "vasp_ncl"], default=None, help="目标 VASP 二进制")
    p_pf.add_argument("--charge", type=float, default=None, help="期望电荷态 q")
    p_pf.set_defaults(func=cmd_preflight)

    p_vo = sub.add_parser("verify-outcar", help="Layer 3: OUTCAR 回显与物理合理性校验", suggested_command="vasp-guard verify-outcar --dir <calc_dir>")
    p_vo.add_argument("--dir", required=True, help="计算目录路径")
    p_vo.add_argument("--charge", type=float, default=None, help="期望电荷态 q")
    p_vo.set_defaults(func=cmd_verify_outcar)

    p_pr = sub.add_parser("probe", help="Layer 3: 隔离临时目录运行短时本地 VASP 探针", suggested_command="vasp-guard probe --dir <calc_dir> --binary vasp_std")
    p_pr.add_argument("--dir", required=True, help="计算目录路径")
    p_pr.add_argument("--binary", choices=["vasp_std", "vasp_gam", "vasp_ncl"], default="vasp_std")
    p_pr.add_argument("--mode", choices=["dry-run", "scf"], default="dry-run", help="探针模式：默认原生 --dry-run（跳过大数组分配），或 scf 短电子步")
    p_pr.add_argument("--sif", default=None, help="Singularity SIF 镜像路径（默认读取 VASP_SIF_PATH 环境变量）")
    p_pr.add_argument("--nprocs", type=int, default=1, help="MPI 进程数")
    p_pr.add_argument("--nelm", type=int, default=5, help="探针最大电子步数")
    p_pr.add_argument("--timeout", type=int, default=120, help="探针超时秒数")
    p_pr.add_argument("--charge", type=float, default=None, help="期望电荷态 q")
    p_pr.add_argument("--skip-preflight", action="store_true", help="跳过 Layer 2 预检（仅用于负对照实验）")
    p_pr.add_argument("--keep-probe-dir", action="store_true", help="保留临时探针目录以便检查")
    p_pr.set_defaults(func=cmd_probe)

    p_va = sub.add_parser("veteran-audit", help="老手盲区审计（只读）", suggested_command="vasp-guard veteran-audit --dir <calc_dir>")
    p_va.add_argument("--dir", required=True, help="计算目录路径")
    p_va.set_defaults(func=cmd_veteran_audit)

    p_at = sub.add_parser("audit-tree", help="批量只读扫描目录树中的 VASP 计算目录", suggested_command="vasp-guard audit-tree --root <dir> --limit 100")
    p_at.add_argument("--root", required=True, help="扫描根目录")
    p_at.add_argument("--limit", type=int, default=100, help="最多扫描目录数")
    p_at.add_argument("--max-depth", type=int, default=6, help="最大递归深度")
    p_at.add_argument("--with-outcar", action="store_true", help="同时执行 OUTCAR 回显审计")
    p_at.add_argument("--max-examples", type=int, default=25, help="返回异常样例上限")
    p_at.set_defaults(func=cmd_audit_tree)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
