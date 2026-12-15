"""Code Mode SDK: Python functions isomorphic to the ``dft`` CLI.

Each function returns the same JSON object printed by its CLI counterpart.
Imports are lazy so importing this SDK does not load scientific dependencies.
"""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
from typing import Any


def call(*argv: str) -> dict[str, Any]:
    """Invoke a unified CLI operation and return its envelope/schema payload."""
    from dft_utils.cli import main

    with contextlib.redirect_stdout(io.StringIO()) as capture:
        code = main(list(argv))
    text = capture.getvalue()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"dft {' '.join(argv)} did not emit JSON (exit {code}): {text}") from exc
    if code and payload.get("status") not in ("ok", "blocked", "failed", "not_measured"):
        raise RuntimeError(f"dft {' '.join(argv)} exited {code}: {payload}")
    return payload


def capabilities(*, compact: bool = False) -> dict[str, Any]:
    return call("capabilities", *(["--compact"] if compact else []))


def schema(command: str) -> dict[str, Any]:
    return call(command, "--schema")


def compile(spec: dict[str, Any] | str | Path, calc_dir: str | Path, *,
            dry_run: bool = False, verify_dry_run: bool = False,
            unsafe_overrides: list[str] | None = None, override_reason: str | None = None) -> dict[str, Any]:
    argv = ["compile", "--dir", str(calc_dir)]
    if isinstance(spec, dict):
        argv.extend(["--input-json", json.dumps(spec, ensure_ascii=False)])
    else:
        argv.extend(["--spec", str(spec)])
    if dry_run:
        argv.append("--dry-run")
    if verify_dry_run:
        argv.append("--verify-dry-run")
    for item in unsafe_overrides or []:
        argv.extend(["--unsafe-override", item])
    if override_reason:
        argv.extend(["--override-reason", override_reason])
    return call(*argv)


def decompile(calc_dir: str | Path, **options: Any) -> dict[str, Any]:
    argv = ["decompile", "--dir", str(calc_dir)]
    for key, value in options.items():
        flag = "--" + key.replace("_", "-")
        argv.append(flag) if value is True else argv.extend([flag, str(value)])
    return call(*argv)


def preflight(calc_dir: str | Path, **options: Any) -> dict[str, Any]:
    return _dir_call("preflight", calc_dir, options)


def _dir_call(command: str, calc_dir: str | Path, options: dict[str, Any]) -> dict[str, Any]:
    argv = [command, "--dir", str(calc_dir)]
    for key, value in options.items():
        flag = "--" + key.replace("_", "-")
        argv.append(flag) if value is True else argv.extend([flag, str(value)])
    return call(*argv)


def verify_outcar(calc_dir: str | Path, **options: Any) -> dict[str, Any]:
    return _dir_call("verify-outcar", calc_dir, options)


def probe(calc_dir: str | Path, **options: Any) -> dict[str, Any]:
    return _dir_call("probe", calc_dir, options)


def preset(calc_dir: str | Path, preset: str, **options: Any) -> dict[str, Any]:
    return _dir_call("preset", calc_dir, {"preset": preset, **options})


def veteran_audit(calc_dir: str | Path) -> dict[str, Any]:
    return _dir_call("veteran-audit", calc_dir, {})


def audit_tree(root: str | Path, **options: Any) -> dict[str, Any]:
    argv = ["audit-tree", "--root", str(root)]
    for key, value in options.items():
        flag = "--" + key.replace("_", "-")
        argv.append(flag) if value is True else argv.extend([flag, str(value)])
    return call(*argv)


def search_vasp(keyword: str, **options: Any) -> dict[str, Any]:
    return call("vasp", "search", keyword, *_options(options))


def search_omx(keyword: str, **options: Any) -> dict[str, Any]:
    return call("omx", "search", keyword, "--json", *_options(options))


def _options(options: dict[str, Any]) -> list[str]:
    argv: list[str] = []
    for key, value in options.items():
        if value is None or value is False:
            continue
        flag = "--" + key.replace("_", "-")
        argv.append(flag) if value is True else argv.extend([flag, str(value)])
    return argv


# Explicit aliases for common Python naming conventions.
compile_spec = compile
search = search_vasp
