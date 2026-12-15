"""CLI for semantic IR: show / roundtrip / cross / lint / advise / judge.

Usage::

    dft semantic show INCAR
    dft semantic lint INCAR
    dft semantic advise INCAR
    dft semantic advise INCAR --fix -o INCAR.fixed
    dft semantic gen-advise -t scf_metal
    dft semantic advise-omx input.dat
    dft semantic roundtrip INCAR
    dft semantic judge INCAR input.dat
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from dft_utils.agent_contract import make_envelope, emit_envelope
from dft_utils.error import AgentArgumentParser


def _emit_json(payload: Any, **kwargs: Any) -> None:
    if isinstance(payload, dict) and "error" in payload:
        env = make_envelope(
            "blocked", str(payload["error"]), error_code="SEMANTIC_INPUT_ERROR",
            suggested_command=payload.get("suggestion") or "dft semantic show INCAR",
            artifacts={k: v for k, v in payload.items() if k not in ("error", "suggestion")},
        )
    else:
        env = make_envelope("ok", "Semantic operation completed", artifacts=payload)
    emit_envelope(env)


def _parse_incar_file(path: Path) -> dict[str, Any]:
    try:
        from omx_tools.parsers.vasp import parse_incar
        return parse_incar(str(path))
    except Exception:
        # minimal fallback
        out: dict[str, Any] = {}
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.split("#", 1)[0].strip()
            if not line or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k, v = k.strip().upper(), v.strip()
            try:
                if "." in v or "e" in v.lower():
                    out[k] = float(v)
                else:
                    out[k] = int(v)
            except ValueError:
                if v.upper() in (".TRUE.", "TRUE", "T"):
                    out[k] = True
                elif v.upper() in (".FALSE.", "FALSE", "F"):
                    out[k] = False
                else:
                    out[k] = v
        return out


def cmd_show(path: Path, as_json: bool = True) -> int:
    from omx_tools.semantic import encode_vasp

    if not path.is_file():
        print(json.dumps({"error": f"file not found: {path}",
                          "suggestion": "Pass a VASP INCAR path"}))
        return 1
    incar = _parse_incar_file(path)
    ir = encode_vasp(incar, structure_path=str(path.parent))
    env = ir.to_envelope()
    if as_json:
        _emit_json(env, indent=2, ensure_ascii=False)
    else:
        print(f"calc_class={ir.calc_class} template={ir.openmx_template}")
        print(f"cutoff_eV={ir.physics.cutoff_eV} spin={ir.physics.spin} "
              f"NSW={ir.ionic.max_steps}")
        print(f"unmapped={ir.provenance.unmapped}")
        print(f"dropped={[d.get('tag') for d in ir.provenance.dropped]}")
    return 0


def cmd_show_omx(path: Path, as_json: bool = True) -> int:
    from omx_tools.semantic.encode_omx import encode_omx_dat

    if not path.is_file():
        print(json.dumps({"error": f"file not found: {path}",
                          "suggestion": "Pass an OpenMX .dat path"}))
        return 1
    ir = encode_omx_dat(path)
    env = ir.to_envelope()
    if as_json:
        _emit_json(env, indent=2, ensure_ascii=False)
    else:
        print(f"calc_class={ir.calc_class} template={ir.openmx_template}")
        print(f"ase_keys={len(ir.ase_params)} raw_omx={len(ir.code_native.openmx)}")
    return 0


def cmd_roundtrip(path: Path, as_json: bool = True) -> int:
    from omx_tools.semantic import roundtrip_vasp_ir

    if not path.is_file():
        print(json.dumps({"error": f"file not found: {path}",
                          "suggestion": "Pass a VASP INCAR path"}))
        return 1
    incar = _parse_incar_file(path)
    rep = roundtrip_vasp_ir(incar, structure_path=str(path.parent))
    payload = rep.as_dict()
    payload["grade"] = "same_code_strict"
    payload["path"] = str(path)
    if as_json:
        _emit_json(payload, indent=2, ensure_ascii=False)
    else:
        print(f"ok={rep.ok} missing={rep.missing} changed={list(rep.changed)}")
    return 0 if rep.ok else 1


def cmd_cross(path: Path, as_json: bool = True) -> int:
    from omx_tools.semantic.equiv import cross_roundtrip_vasp

    if not path.is_file():
        print(json.dumps({"error": f"file not found: {path}",
                          "suggestion": "Pass a VASP INCAR path"}))
        return 1
    incar = _parse_incar_file(path)
    rep = cross_roundtrip_vasp(incar, structure_path=str(path.parent))
    rep["path"] = str(path)
    if as_json:
        _emit_json(rep, indent=2, ensure_ascii=False, default=str)
    else:
        print(f"ok_core={rep['ok_core']} class_stable={rep['class_stable']} "
              f"expected_loss={rep['expected_loss']}")
    return 0 if rep.get("ok_core") else 1


def cmd_lint(path: Path, as_json: bool = True) -> int:
    from omx_tools.semantic.lint import lint_vasp_incar

    if not path.is_file():
        print(json.dumps({
            "error": f"file not found: {path}",
            "suggestion": "Pass a VASP INCAR path",
        }))
        return 1
    incar = _parse_incar_file(path)
    rep = lint_vasp_incar(incar, path=str(path))
    payload = rep.as_dict()
    if as_json:
        _emit_json(payload, indent=2, ensure_ascii=False)
    else:
        print(f"ok={rep.ok} errors={rep.n_error} warnings={rep.n_warning} "
              f"info={rep.n_info} class={rep.calc_class_hint}")
        for f in rep.findings:
            tags = ",".join(f.tags) if f.tags else "-"
            print(f"  [{f.severity}] {f.code}: {f.message}")
            print(f"           suggestion: {f.suggestion}")
            print(f"           tags: {tags}")
    return 0 if rep.ok else 1


def cmd_lint_omx(path: Path, as_json: bool = True) -> int:
    from omx_tools.semantic.lint import lint_openmx_dat

    if not path.is_file():
        print(json.dumps({
            "error": f"file not found: {path}",
            "suggestion": "Pass an OpenMX .dat path",
        }))
        return 1
    rep = lint_openmx_dat(str(path))
    payload = rep.as_dict()
    if as_json:
        _emit_json(payload, indent=2, ensure_ascii=False)
    else:
        print(f"ok={rep.ok} errors={rep.n_error} warnings={rep.n_warning}")
        for f in rep.findings:
            print(f"  [{f.severity}] {f.code}: {f.message}")
            print(f"           → {f.suggestion}")
    return 0 if rep.ok else 1


def cmd_advise(path: Path, as_json: bool = True, auto_fix: bool = False,
               write_fixed: Path | None = None, no_knowledge: bool = False) -> int:
    from omx_tools.semantic.advise import advise_vasp_file

    if not path.is_file():
        print(json.dumps({
            "error": f"file not found: {path}",
            "suggestion": "Pass a VASP INCAR path",
        }))
        return 1
    rep = advise_vasp_file(
        str(path),
        fetch_knowledge=not no_knowledge,
        auto_fix=auto_fix,
        write_fixed=str(write_fixed) if write_fixed else None,
    )
    if as_json:
        _emit_json(rep, indent=2, ensure_ascii=False, default=str)
    else:
        print(f"ok={rep['ok']} errors={rep['n_error']} warnings={rep['n_warning']} "
              f"fixes={rep.get('fixes_applied')}")
        for f in rep.get("findings") or []:
            print(f"  [{f['severity']}] {f['code']}: {f['message']}")
            print(f"       → {f.get('suggestion')}")
            for k in f.get("knowledge") or []:
                if k.get("found") and k.get("description"):
                    print(f"       knowledge[{k.get('tag')}]: {k['description'][:160]}…")
    return 0 if rep.get("ok") else 1


def cmd_advise_omx(path: Path, as_json: bool = True, no_knowledge: bool = False) -> int:
    from omx_tools.semantic.advise import advise_openmx_dat

    if not path.is_file():
        print(json.dumps({
            "error": f"file not found: {path}",
            "suggestion": "Pass an OpenMX .dat path",
        }))
        return 1
    rep = advise_openmx_dat(str(path), fetch_knowledge=not no_knowledge)
    if as_json:
        _emit_json(rep, indent=2, ensure_ascii=False, default=str)
    else:
        print(f"ok={rep['ok']} findings={len(rep.get('findings') or [])}")
        for f in rep.get("findings") or []:
            print(f"  [{f['severity']}] {f['code']}: {f['message']}")
    return 0 if rep.get("ok") else 1


def cmd_gen_advise(template: str, as_json: bool = True, auto_fix: bool = False,
                   no_knowledge: bool = False, sets: list[str] | None = None) -> int:
    from omx_tools.semantic.advise import generate_and_advise_vasp

    rep = generate_and_advise_vasp(
        template=template,
        sets=sets or [],
        fetch_knowledge=not no_knowledge,
        auto_fix=auto_fix,
    )
    if as_json:
        _emit_json(rep, indent=2, ensure_ascii=False, default=str)
    else:
        print(f"template={template} ok={rep.get('ok')} loop={rep.get('loop')}")
        for f in rep.get("findings") or []:
            print(f"  [{f['severity']}] {f['code']}: {f['message']}")
    return 0 if rep.get("ok") else 1


def cmd_judge(incar: Path, dat: Path, as_json: bool = True,
              url: str | None = None, model: str | None = None,
              calibration_path: Path | None = None,
              no_model: bool = False,
              tau_hi: float | None = None, tau_lo: float | None = None) -> int:
    """Adjudicate a VASP->OpenMX conversion (dispositions, not a score)."""
    from omx_tools.judge import judge_pair
    from omx_tools.judge import calibration as calib_mod
    from omx_tools.judge.client import SystemOneClient

    for path, what in ((incar, "INCAR"), (dat, "OpenMX .dat")):
        if not path.is_file():
            print(json.dumps({"error": f"{what} not found: {path}",
                              "suggestion": "Pass both an INCAR and its converted .dat"}))
            return 1

    cal = calib_mod.load(calibration_path)
    client = None
    if not no_model:
        if cal is None:
            print(json.dumps({
                "error": "no calibration file found",
                "suggestion": "Pass --calibration, or use --no-model to only show states/structure",
            }))
            return 1
        client = SystemOneClient(
            url=url or "http://127.0.0.1:11434/v1/systemone",
            model=model or cal.model or "clef-27b",
        )

    try:
        rep = judge_pair(incar, dat, client=client, calibration=cal,
                         tau_hi=tau_hi, tau_lo=tau_lo)
    except ValueError as exc:
        print(json.dumps({"error": str(exc),
                          "suggestion": "Fit calibration for this model or pass the matching one"}))
        return 1
    if as_json:
        _emit_json(rep, indent=2, ensure_ascii=False, default=str)
    else:
        print(f"incar={rep['incar']} dat={rep['dat']} model={rep['model']} "
              f"calibrated={rep['calibrated']}")
        for row in rep["questions"]:
            p = row.get("p_equivalent_calibrated")
            ptxt = f" p={p:.3f}" if isinstance(p, float) else ""
            print(f"  [{row['disposition']:10s}] {row['question']:22s}{ptxt}  "
                  f"reference={row['reference']}")
            for issue in row["structural_issues"]:
                print(f"              structural: {issue}")
        s = rep["summary"]
        print(f"summary: accept={s['accept']} reject={s['reject']} "
              f"abstain={s['abstain']} unresolved={s['unresolved']}")
    summary = rep["summary"]
    if summary["reject"]:
        return 1
    if summary["abstain"] or summary["unresolved"]:
        return 2
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = AgentArgumentParser(
        prog="dft semantic",
        suggested_command="dft semantic --schema",
        description="Semantic IR / lint / advise loop tools",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_path_cmd(name: str, help_: str):
        sp = sub.add_parser(name, help=help_)
        sp.add_argument("path", type=Path, help="Input file")
        return sp

    for name, help_ in (
        ("show", "Encode VASP INCAR to Semantic IR JSON"),
        ("roundtrip", "Same-code VASP→IR→VASP report"),
        ("cross", "Cross-code lossy VASP→OMX→VASP report"),
        ("show-omx", "Encode OpenMX .dat to Semantic IR JSON"),
        ("lint", "Physics/consistency lint for VASP INCAR"),
        ("lint-omx", "Physics/consistency lint for OpenMX .dat"),
    ):
        add_path_cmd(name, help_)

    sp = add_path_cmd("advise", "Lint + attach knowledge (+ optional safe fix loop)")
    sp.add_argument("--fix", action="store_true", help="Apply safe consistency fixes and re-lint")
    sp.add_argument("-o", "--output", type=Path, default=None, help="Write fixed INCAR here")
    sp.add_argument("--no-knowledge", action="store_true", help="Skip knowledge DB attach")

    sp = add_path_cmd("advise-omx", "Lint OpenMX .dat + attach keyword/example knowledge")
    sp.add_argument("--no-knowledge", action="store_true")

    sp = sub.add_parser("gen-advise", help="vasp-gen template → advise loop")
    sp.add_argument("-t", "--template", default="scf", help="vasp-gen template id")
    sp.add_argument("-s", "--set", action="append", default=[], dest="sets",
                    help="KEY=VALUE overrides (repeatable)")
    sp.add_argument("--fix", action="store_true")
    sp.add_argument("--no-knowledge", action="store_true")
    
    sp = sub.add_parser(
        "judge", help="System One adjudication of an INCAR → .dat conversion")
    sp.add_argument("incar", type=Path, help="Source VASP INCAR")
    sp.add_argument("dat", type=Path, help="Converted OpenMX .dat")
    sp.add_argument("--url", default=None, help="System One endpoint")
    sp.add_argument("--model", default=None, help="Decision model name")
    sp.add_argument("--calibration", type=Path, default=None,
                    help="Calibration JSON (default: packaged calibration.json)")
    sp.add_argument("--tau-hi", type=float, default=None, help="Accept band")
    sp.add_argument("--tau-lo", type=float, default=None, help="Reject band")
    sp.add_argument("--no-model", action="store_true",
                    help="Do not call the model; show states and structural status only")
    
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    as_json = True

    if args.cmd == "gen-advise":
        return cmd_gen_advise(
            args.template,
            as_json=as_json,
            auto_fix=args.fix,
            no_knowledge=args.no_knowledge,
            sets=args.sets,
        )

    if args.cmd == "judge":
        return cmd_judge(
            args.incar,
            args.dat,
            as_json=as_json,
            url=args.url,
            model=args.model,
            calibration_path=args.calibration,
            no_model=args.no_model,
            tau_hi=args.tau_hi,
            tau_lo=args.tau_lo,
        )

    path: Path = args.path
    if args.cmd == "show":
        return cmd_show(path, as_json=as_json)
    if args.cmd == "roundtrip":
        return cmd_roundtrip(path, as_json=as_json)
    if args.cmd == "cross":
        return cmd_cross(path, as_json=as_json)
    if args.cmd == "show-omx":
        return cmd_show_omx(path, as_json=as_json)
    if args.cmd == "lint":
        return cmd_lint(path, as_json=as_json)
    if args.cmd == "lint-omx":
        return cmd_lint_omx(path, as_json=as_json)
    if args.cmd == "advise":
        return cmd_advise(
            path,
            as_json=as_json,
            auto_fix=args.fix,
            write_fixed=args.output,
            no_knowledge=args.no_knowledge,
        )
    if args.cmd == "advise-omx":
        return cmd_advise_omx(path, as_json=as_json, no_knowledge=args.no_knowledge)
    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
