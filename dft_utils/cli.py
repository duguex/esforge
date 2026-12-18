"""Unified ``esforge`` CLI — ADR-0012 pure-machine entry point for DFT tools.

``dft`` is a compatibility alias; ``vasp-guard`` remains the dedicated guard CLI.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

from dft_utils import PRODUCT_VERSION, discover, get, list_all
from dft_utils.agent_contract import (
    CAPABILITIES_SCHEMA,
    CLI_SCHEMA,
    DEFAULT_OUTPUT_MAX_BYTES,
    ContractError,
    apply_output_budget,
    emit_envelope,
    make_envelope,
    parse_unsafe_overrides,
    project_fields,
)
from dft_utils.error import AgentArgumentParser

GUARD_COMMANDS = (
    "compile", "decompile", "preflight", "verify-outcar", "probe", "preset",
    "veteran-audit", "audit-tree",
)
OUTPUT_FLAGS = ("--detail", "--limit", "--fields", "--max-bytes")


def build_parser() -> argparse.ArgumentParser:
    parser = AgentArgumentParser(
        prog="esforge", suggested_command="esforge capabilities",
        description="Electronic Structure Forge — unified agent-ready DFT toolchain",
        epilog="Compatibility aliases: dft (this CLI), vasp-guard (dedicated guard CLI).",
    )
    parser.add_argument("--version", action="version", version=f"esforge {PRODUCT_VERSION}")
    parser.add_argument("--list-codes", action="store_true", help="List registered DFT code plugins")
    sub = parser.add_subparsers(dest="command", help="DFT code or operation")
    for name, plugin in sorted(list_all().items()):
        p = sub.add_parser(name, help=plugin.description)
        p.add_argument("args", nargs=argparse.REMAINDER)
    for name in ("kb", "template", "convert", "semantic", "capabilities", "verify", *GUARD_COMMANDS):
        p = sub.add_parser(name, suggested_command=f"esforge {name} --schema")
        p.add_argument("args", nargs=argparse.REMAINDER)
    return parser


def _cli_schema(command: str, argv: list[str]) -> dict[str, Any]:
    return {
        "schema": CLI_SCHEMA,
        "tool": "esforge",
        "command": command,
        "usage": f"esforge {command} [options]",
        "accepted_flags": sorted(set(argv)),
        "input_json": command == "compile",
        "unsafe_override": command in ("compile", "preset", "preflight", "probe"),
        "output_budget": command == "audit-tree" or command in ("vasp", "omx", "orca_qc"),
        "notes": "All command output is agent_tools.envelope/v2; -H/--human is unsupported.",
    }


def capabilities(compact: bool = False) -> dict[str, Any]:
    def cmd(name: str, summary: str, *, write: bool = False, network: bool = False,
            detail: bool = False, example: str = "") -> dict[str, Any]:
        return {
            "name": name, "summary": summary,
            "supports_detail_level": detail, "requires_canary_token": False,
            "human_only": False,
            "risk": {"read_only": not write, "destructive": False,
                     "idempotent": True, "open_world": network},
            "examples": [f"esforge {example or name}"],
        }

    commands = [
        cmd("capabilities", "List machine-readable capabilities and four-axis risk annotations"),
        cmd("kb", "Unified knowledge-base search with bounded snippets across all codes (vasp, omx, orca_qc)", detail=True, example="kb search --code omx Hubbard U --limit 3"),
        cmd("template", "Emit a preflight-valid starter input for any registered code (vasp, omx, orca_qc)", example="template --code orca_qc --kind double_hybrid"),
        cmd("vasp", "Query VASP tags, configurations and wiki", network=True, detail=True,
            example="vasp search ENCUT --limit 5"),
        cmd("omx", "Search the OpenMX manual database", network=True, detail=True,
            example="omx search SCF --limit 5"),
        cmd("orca_qc", "Search ORCA 7 manuals, compile CalcIR inputs and preflight calculations",
            detail=True, example="orca_qc search SCF --limit 5"),
        cmd("compile", "Compile an orthogonal CalcSpec into VASP inputs", write=True),
        cmd("decompile", "Extract a CalcSpec from an existing VASP calculation"),
        cmd("preflight", "Check cross-file physical and syntax invariants"),
        cmd("verify-outcar", "Verify OUTCAR against inputs and physical invariants"),
        cmd("verify", "Submit VASP/OpenMX verification to a null dry run or asynchronous CRISP queue",
            write=True, network=True, example="verify --calc-dir ./calc --runner null"),
        cmd("probe", "Run a guarded local VASP dry-run or short SCF probe", network=True),
        cmd("preset", "Generate INCAR from a preset and preflight it", write=True),
        cmd("veteran-audit", "Audit legacy INCAR choices against best practices"),
        cmd("audit-tree", "Read-only recursive audit of VASP calculation directories", detail=True),
        cmd("semantic", "Semantic IR conversion, lint, advice and judge"),
    ]
    payload = {
        "schema": CAPABILITIES_SCHEMA, "tool": "esforge", "version": PRODUCT_VERSION,
        "envelope_schema": "agent_tools.envelope/v2", "supports_unsafe_override": True,
        "code_mode_sdk": "dft_tools_api", "human_only": [], "commands": commands,
        "examples": [c["examples"][0] for c in commands],
    }
    if compact:
        payload.pop("examples")
    return payload


def _extract(argv: list[str], key: str, default: Any = None) -> tuple[Any, list[str]]:
    out: list[str] = []
    value = default
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == key:
            if isinstance(default, bool):
                value = True
                i += 1
            elif i + 1 >= len(argv):
                raise ContractError("INVALID_CLI_ARGS", f"{key} requires a value", "esforge capabilities")
            else:
                value = argv[i + 1]
                i += 2
        elif arg.startswith(key + "="):
            value = arg.split("=", 1)[1]
            i += 1
        else:
            out.append(arg)
            i += 1
    return value, out


def _load_input_json(raw: str) -> tuple[Path, list[str]]:
    if raw == "-":
        text = sys.stdin.read()
    elif raw.startswith("@"):
        text = Path(raw[1:]).read_text(encoding="utf-8")
    else:
        text = raw
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ContractError("INVALID_INPUT_JSON", f"Invalid JSON input: {exc}", "esforge compile --help") from exc
    if not isinstance(data, dict):
        raise ContractError("INVALID_INPUT_JSON", "CalcSpec JSON must be an object", "esforge compile --help")
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", encoding="utf-8", delete=False) as fh:
        json.dump(data, fh)
        return Path(fh.name), ["--spec", fh.name]


def _invoke(argv: list[str]) -> tuple[int, str]:
    """Run a delegated entry point while capturing its pure-JSON output."""
    if not argv:
        return 0, "esforge capabilities"
    command, rest = argv[0], argv[1:]
    if rest and rest[0] == "--":
        rest = rest[1:]
    if command == "preflight" and "--code" in " ".join(rest):
        code_name, sub_rest = _extract(rest, "--code", "")
        calc_dir_raw, sub_rest = _extract(sub_rest, "--dir", ".")
        code_key = str(code_name or "").strip().lower()
        if code_key == "openmx":
            code_key = "omx"
        target_dir = Path(calc_dir_raw or ".")
        if code_key == "omx":
            from omx_tools import preflight as omx_pf
            return 0 if (rep := omx_pf.run_preflight(target_dir)).get("ok") else 1, json.dumps(rep, ensure_ascii=False, default=str)
        if code_key == "orca_qc":
            from orca_qc import preflight as orca_pf
            return 0 if (rep := orca_pf.run_preflight(target_dir)).get("ok") else 1, json.dumps(rep, ensure_ascii=False, default=str)
        if code_key == "vasp":
            from vasp_guard import preflight as vasp_pf
            return 0 if (rep := vasp_pf.run_preflight(target_dir)).get("ok") else 1, json.dumps(rep, ensure_ascii=False, default=str)
        raise ContractError("INVALID_CLI_ARGS", f"Unsupported --code {code_name!r}; choose vasp, omx, or orca_qc", "esforge preflight --code orca_qc --dir .")
    if command == "template":
        if rest and rest[0] in ("-h", "--help", "help"):
            from dft_utils.templates_ir import TEMPLATE_KINDS
            return 0, json.dumps({"usage": "esforge template --code <vasp|omx|orca_qc> [--kind <kind>]", "kinds": list(TEMPLATE_KINDS)}, ensure_ascii=False)
        code_name, sub_rest = _extract(rest, "--code", "")
        kind_name, _ = _extract(sub_rest, "--kind", "static")
        if not code_name:
            raise ContractError("INVALID_CLI_ARGS", "template requires --code <vasp|omx|orca_qc>", "esforge template --code omx --kind dftu_collinear")
        from dft_utils.templates_ir import render_template
        return 0, json.dumps(render_template(str(code_name), str(kind_name or "static")), ensure_ascii=False)
    if command in GUARD_COMMANDS:
        from vasp_guard import cli as guard_cli

        old = sys.argv[:]
        sys.argv = ["vasp-guard", *rest]
        try:
            with contextlib.redirect_stdout(io.StringIO()) as capture:
                code = guard_cli.main(argv)
            return int(code), capture.getvalue()
        finally:
            sys.argv = old
    if command == "verify":
        from dft_utils.verify.cli import main as verify_main

        old = sys.argv[:]
        sys.argv = ["esforge verify", *rest]
        try:
            with contextlib.redirect_stdout(io.StringIO()) as capture:
                code = verify_main(rest)
            return int(code), capture.getvalue()
        finally:
            sys.argv = old
    if command == "kb":
        if not rest or rest[0] in ("-h", "--help", "help"):
            return 0, json.dumps({
                "usage": "esforge kb search --code <vasp|omx|orca_qc> <query> [--limit N] [--max-chars M]",
                "codes": ["vasp", "omx", "orca_qc"],
            }, ensure_ascii=False)
        action = rest[0]
        if action != "search":
            raise ContractError(
                "INVALID_CLI_ARGS",
                f"Unknown kb action: {action!r}; expected 'search'",
                "esforge kb search --code orca_qc SCF --limit 5",
            )
        code_name, sub_rest = _extract(rest[1:], "--code", "")
        limit_raw, sub_rest = _extract(sub_rest, "--limit", "5")
        max_chars_raw, sub_rest = _extract(sub_rest, "--max-chars", "400")
        try:
            limit = max(1, min(50, int(limit_raw)))
            max_chars = max(0, min(4000, int(max_chars_raw)))
        except ValueError as exc:
            raise ContractError("INVALID_CLI_ARGS", f"--limit/--max-chars must be integers", "esforge kb search --code omx SCF --limit 5 --max-chars 400") from exc
        query = " ".join(sub_rest).strip()
        code_key = str(code_name or "").strip().lower()
        if code_key not in ("vasp", "omx", "openmx", "orca_qc"):
            raise ContractError(
                "INVALID_CLI_ARGS",
                f"Unsupported --code {code_name!r}; choose from vasp, omx, orca_qc",
                "esforge kb search --code orca_qc SCF --limit 5",
            )
        if not query:
            raise ContractError("INVALID_CLI_ARGS", "kb search requires a query string", f"esforge kb search --code {code_key} SCF --limit 5")
        if code_key == "openmx":
            code_key = "omx"
        from codes import kb_search
        hits = kb_search(code_key, query, limit=limit, max_chars=max_chars)
        return 0, json.dumps({
            "code": code_key,
            "query": query,
            "count": len(hits),
            "results": hits,
        }, ensure_ascii=False, default=str)
    if command == "convert":
        from dft_utils.convert import convert
        import importlib
        for plugin in list_all().values():
            for module in plugin.converter_modules:
                try:
                    importlib.import_module(module)
                except ImportError:
                    pass
        if not rest:
            return 0, "esforge convert <src:dst> <input> [structure] [-o output]"
        spec = rest[0]
        if ":" not in spec:
            raise ContractError("INVALID_CONVERSION", f"Expected src:dst, got {spec!r}", "esforge convert vasp:omx INCAR POSCAR")
        src, dst = spec.split(":", 1)
        extras: dict[str, Any] = {}
        positional: list[str] = []
        i = 1
        while i < len(rest):
            if rest[i] in ("-o", "-t") and i + 1 < len(rest):
                extras["output" if rest[i] == "-o" else "template"] = rest[i + 1]
                i += 2
            elif rest[i] == "--dry-run":
                extras["dry_run"] = True
                i += 1
            else:
                positional.append(rest[i])
                i += 1
        result = convert(src, dst, positional[0] if positional else "",
                         structure_path=positional[1] if len(positional) > 1 else "", **extras)
        if result is None:
            raise ContractError("NO_CONVERTER", f"No converter found for {src} -> {dst}", "esforge capabilities")
        return 0, json.dumps(result, ensure_ascii=False, default=str)
    if command == "semantic":
        from omx_tools.semantic.cli import main as semantic_main
        with contextlib.redirect_stdout(io.StringIO()) as capture:
            try:
                code = semantic_main(rest)
            except SystemExit as exc:
                code = exc.code or 0
        return int(code), capture.getvalue()
    if command in list_all():
        plugin = get(command)
        if rest[:1] == ["gen"] and plugin.generator_module:
            module = plugin.generator_module
            entry_args = rest[1:]
        else:
            module = plugin.cli_module
            entry_args = rest
        if not module:
            raise ContractError(
                "INVALID_CLI_ARGS",
                f"Code plugin {command!r} does not declare a CLI module",
                "esforge capabilities",
            )
        import importlib
        mod = importlib.import_module(module)
        entry = getattr(mod, "cli", None) or getattr(mod, "main", None)
        if entry is None:
            raise ContractError(
                "INVALID_CLI_ARGS",
                f"Code plugin module {module!r} has no main() or cli()",
                "esforge capabilities",
            )
        old = sys.argv[:]
        sys.argv = [module, *entry_args]
        try:
            with contextlib.redirect_stdout(io.StringIO()) as capture:
                code = entry()
        except SystemExit as exc:
            return int(exc.code or 0), capture.getvalue()
        finally:
            sys.argv = old
        return int(code or 0), capture.getvalue()
    raise ContractError("INVALID_CLI_ARGS", f"Unknown command: {command}", "esforge capabilities")


def _normalize_output(code: int, text: str, command: str) -> int:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        payload = text.strip()
    if isinstance(payload, dict) and payload.get("schema") == "agent_tools.envelope/v2":
        emit_envelope(payload)
        return code
    if isinstance(payload, dict) and "error" in payload:
        env = make_envelope(
            "blocked", str(payload["error"]), error_code="TOOL_ERROR",
            suggested_command=payload.get("suggestion") or f"esforge {command} --schema",
            artifacts={k: v for k, v in payload.items() if k not in ("error", "suggestion")},
        )
    elif isinstance(payload, list):
        env = make_envelope("ok", f"esforge {command} completed",
                            artifacts={"results": payload, "count": len(payload)})
    elif isinstance(payload, (dict, list)):
        env = make_envelope("ok", f"esforge {command} completed", artifacts=payload)
    else:
        env = make_envelope("ok" if code == 0 else "failed", payload or f"esforge {command} completed",
                            error_code=None if code == 0 else "TOOL_FAILED",
                            suggested_command=None if code == 0 else f"esforge {command} --schema",
                            artifacts={"output": payload})
    emit_envelope(env)
    return code


def _apply_budget(payload: dict[str, Any], args: list[str]) -> None:
    detail, args = _extract(args, "--detail", "full")
    limit_raw, args = _extract(args, "--limit")
    fields, args = _extract(args, "--fields")
    max_raw, args = _extract(args, "--max-bytes", str(DEFAULT_OUTPUT_MAX_BYTES))
    if detail not in ("summary", "full"):
        raise ContractError("INVALID_CLI_ARGS", "--detail must be summary or full", "esforge audit-tree --schema")
    try:
        limit = int(limit_raw) if limit_raw is not None else None
        max_bytes = int(max_raw)
    except ValueError as exc:
        raise ContractError("INVALID_CLI_ARGS", "--limit/--max-bytes must be integers", "esforge audit-tree --schema") from exc
    if limit is not None and limit < 0:
        raise ContractError("INVALID_CLI_ARGS", "--limit must be non-negative", "esforge audit-tree --schema")
    artifacts = payload.get("artifacts", {})
    if isinstance(artifacts, dict):
        if detail == "summary":
            artifacts.pop("flagged_examples", None)
            for value in artifacts.values():
                if isinstance(value, dict):
                    value.pop("error_counts", None)
                    value.pop("warning_counts", None)
        if limit is not None and isinstance(artifacts.get("results"), list):
            artifacts["results"] = artifacts["results"][:limit]
            if isinstance(artifacts.get("count"), int):
                artifacts["count"] = len(artifacts["results"])
        projected = project_fields(artifacts, fields)
        artifacts, spilled = apply_output_budget(
            projected if isinstance(projected, dict) else {"data": projected}, max_bytes=max_bytes,
        )
        payload["artifacts"] = artifacts
        if spilled:
            payload["warnings"].append(f"Output exceeded {max_bytes} bytes; full artifacts saved to artifact_file.")
    emit_envelope(payload)


def main(argv: list[str] | None = None) -> int:
    discover()
    parser = build_parser()
    raw = list(sys.argv[1:] if argv is None else argv)
    # Intercept schema without asking delegated parsers to understand it.
    if "--schema" in raw:
        emit_envelope(_cli_schema(raw[0] if raw else "esforge", raw))
        return 0
    args = parser.parse_args(raw if len(raw) < 2 else [raw[0], "--", *raw[1:]])
    rest = list(getattr(args, "args", []) or [])
    if rest and rest[0] == "--":
        rest.pop(0)
    if args.list_codes:
        for name, plugin in sorted(list_all().items()):
            print(f"{name:8s} {plugin.display_name:10s} {plugin.description}")
        from dft_utils.convert import available_pairs
        print(f"Available converters: {available_pairs()}")
        return 0
    if args.command == "capabilities":
        compact, rest = _extract(rest, "--compact", False)
        emit_envelope(capabilities(bool(compact)))
        return 0
    if not args.command:
        parser.print_help()
        return 0
    try:
        overrides, rest = _extract(rest, "--unsafe-override", [])
        if isinstance(overrides, str):
            overrides = [overrides]
        reason, rest = _extract(rest, "--override-reason")
        if overrides:
            parsed = parse_unsafe_overrides(
                overrides, reason,
                allowed_keys={"probe.skip_preflight", "probe.timeout", "audit_tree.max_depth"},
                tool="esforge", command=args.command, standard_command=f"esforge {args.command} --help",
            )
            if args.command == "probe":
                if "probe.skip_preflight" in parsed:
                    rest.append("--skip-preflight")
                if "probe.timeout" in parsed:
                    rest.extend(["--timeout", parsed["probe.timeout"]])
        input_json, rest = _extract(rest, "--input-json")
        if input_json is not None:
            if args.command != "compile":
                raise ContractError("INVALID_CLI_ARGS", "--input-json is supported on compile", "esforge compile --schema")
            spec_path, spec_args = _load_input_json(input_json)
            rest.extend(spec_args)
        with_output_flags = args.command == "audit-tree" or (
            args.command in ("vasp", "omx", "orca_qc") and rest[:1] == ["search"]
        )
        if with_output_flags:
            detail, rest = _extract(rest, "--detail", "full")
            limit, rest = _extract(rest, "--limit")
            fields, rest = _extract(rest, "--fields")
            max_bytes, rest = _extract(rest, "--max-bytes", str(DEFAULT_OUTPUT_MAX_BYTES))
            code, text = _invoke([args.command, *rest])
            try:
                payload = json.loads(text)
            except json.JSONDecodeError:
                return _normalize_output(code, text, args.command)
            if not isinstance(payload, dict) or payload.get("schema") != "agent_tools.envelope/v2":
                # Capture the normalized envelope so the output budget can be applied.
                with contextlib.redirect_stdout(io.StringIO()) as capture:
                    _normalize_output(code, text, args.command)
                payload = json.loads(capture.getvalue())
            budget_args = ["--detail", str(detail), "--fields", fields or "",
                           "--max-bytes", str(max_bytes)]
            if limit is not None:
                budget_args.extend(["--limit", str(limit)])
            _apply_budget(payload, budget_args)
            return code
        code, text = _invoke([args.command, *rest])
        return _normalize_output(code, text, args.command)
    except ContractError as exc:
        emit_envelope(exc.to_envelope())
        return exc.exit_code
    except (OSError, ValueError, ImportError) as exc:
        emit_envelope(make_envelope("blocked", str(exc), error_code="TOOL_INPUT_ERROR",
                                    suggested_command=f"esforge {args.command} --schema"))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
