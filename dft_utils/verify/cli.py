"""Agent-ready ``esforge verify`` command.

The command is a thin adapter over :mod:`dft_utils.verify`: it materializes a
calculation in an isolated workspace, submits it to the local null runner or
the asynchronous CRISP facade, and can observe an existing receipt with
``--job-id``.  It never waits for a CRISP calculation to finish.
"""

from __future__ import annotations

import argparse
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

from dft_utils.agent_contract import (
    ContractError,
    SelfCorrectingArgumentParser,
    emit_envelope,
    make_envelope,
)

from .drive import collect, collect_cached, plan, poll, submit
from .ports import Engine, JobHandle, JobState, JobStatus, RunnerError, RunnerUnavailable, Resources, VerifyJob, parse_state
from .runners import get_runner
from .workspace import fingerprint, job_workdir, read_manifest, update_manifest

DEFAULT_WORK_ROOT = Path(tempfile.gettempdir()) / "esforge_verify"
ASYNC_DELIVERY_META: dict[str, Any] = {
    "mode": "async_queue",
    "terminal_for_caller": True,
    "poll_recommended": False,
}

# ADR-0003: these identifiers always denote paid 101/113 resources.  The
# ``!paid`` negation is mandatory and is added even when callers supply extra
# tags.  Positives and negations use the crisp_light#220 five-tag taxonomy.
_FORBIDDEN_TAGS = frozenset({
    "paid", "101", "113", "duguex_101", "duguex_113",
    "gpu-v100", "gpu_v100", "gpu-8a100", "gpu_8a100", "cpu-large", "cpu_large",
})
_VALID_TAGS = frozenset({"gpu", "paid", "test", "prime", "fat"})
_LEGACY_TAG_ALIASES = {"free": "!paid"}
_VASP_INPUTS = ("INCAR", "POSCAR", "POTCAR", "KPOINTS")
_OPENMX_INPUTS = ("input.dat", "openmx.dat")
_USAGE = "esforge verify --calc-dir <dir> [--runner null|crisp] [options]"


def _parser() -> SelfCorrectingArgumentParser:
    parser = SelfCorrectingArgumentParser(
        prog="esforge verify",
        description="Materialize and submit a VASP/OpenMX verification job, or observe --job-id once.",
        suggested_command=_USAGE,
        add_help=False,
    )
    parser.add_argument("--calc-dir", help="Directory containing calculation inputs")
    parser.add_argument("--work-dir", help=f"Workspace root (default: {DEFAULT_WORK_ROOT})")
    parser.add_argument("--runner", choices=("null", "crisp"), default=None,
                        help="null: local input-only dry run (default); crisp: async CRISP submission")
    parser.add_argument("--engine", choices=("vasp", "openmx"), default=None,
                        help="Engine (default: infer from calculation inputs)")
    parser.add_argument("--label", help="Filesystem-safe job label (default: calculation directory name)")
    parser.add_argument("--tag", action="append", default=[], metavar="TAG",
                        help="Additional CRISP scheduling tag (taxonomy: gpu/paid/test/prime/fat; "
                             "negation as !tag; !paid is always enforced)")
    parser.add_argument("--idempotency-key", help="Stable receipt key; repeated identical requests reuse the job id")
    parser.add_argument("--job-id", help="Observe an existing job once instead of submitting")
    parser.add_argument("--input", action="append", default=[], metavar="NAME=PATH",
                        help="Additional input file to copy into the workspace (repeatable)")
    parser.add_argument("--nprocs", type=int, default=1, help="Requested process count (default: 1)")
    parser.add_argument("--threads", type=int, default=1, help="Requested threads per process (default: 1)")
    parser.add_argument("--walltime", type=int, default=None, help="Requested walltime in seconds")
    parser.add_argument("--data-path", default=None, help="OpenMX DATA.PATH for terminal preflight")
    return parser


def _help_envelope() -> dict[str, Any]:
    parser = _parser()
    options = []
    for action in parser._actions:
        if action.dest == "help":
            continue
        flags = ", ".join(action.option_strings)
        options.append({"flags": flags, "help": action.help or ""})
    return make_envelope(
        "ok",
        "esforge verify submits asynchronously to CRISP or performs an input-only null run; --job-id observes once without waiting.",
        artifacts={"usage": _USAGE, "options": options, "runner_default": "null", "tag_default": ["!paid"]},
    )


def _safe_tags(raw: list[str]) -> list[str]:
    tags: list[str] = []
    for item in ["!paid", *raw]:
        tag = str(item).strip()
        if not tag:
            raise ContractError("INVALID_CLI_ARGS", "--tag values must not be empty", _USAGE)
        lowered = tag.lower()
        negated = lowered.startswith("!")
        body = lowered[1:] if negated else lowered
        normalized = re.sub(r"[^a-z0-9]+", "-", body).strip("-")
        if negated:
            normalized = f"!{normalized}"
        if not normalized or normalized == "!":
            raise ContractError("INVALID_CLI_ARGS", "--tag values must contain a tag name", _USAGE)
        normalized = _LEGACY_TAG_ALIASES.get(normalized, normalized)
        taxonomy = ", ".join(sorted(_VALID_TAGS))
        if normalized.startswith("!"):
            if normalized[1:] not in _VALID_TAGS:
                raise ContractError(
                    "INVALID_CLI_ARGS",
                    f"Tag {tag!r} is not a valid CRISP tag; use {taxonomy} or negation syntax "
                    "like !paid, !gpu, !test",
                    _USAGE,
                )
        else:
            if normalized in _FORBIDDEN_TAGS or re.search(r"(?:^|-)(?:paid|101|113)(?:$|-)", normalized):
                raise ContractError(
                    "PAID_PARTITION_FORBIDDEN",
                    f"Tag {tag!r} selects a paid 101/113 partition; ADR-0003 permanently forbids paid partitions.",
                    "esforge verify --calc-dir <dir> --runner crisp --tag !paid",
                    artifacts={"rejected_tag": tag, "required_tag": "!paid"},
                )
            if normalized not in _VALID_TAGS:
                raise ContractError(
                    "INVALID_CLI_ARGS",
                    f"Tag {tag!r} is not a valid CRISP tag; use {taxonomy} or negation syntax "
                    "like !paid, !gpu, !test",
                    _USAGE,
                )
        if normalized not in tags:
            tags.append(normalized)
    return tags


def _safe_label(raw: str | None, calc_dir: Path) -> str:
    label = raw or calc_dir.name or "verify"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", label) or label in (".", ".."):
        raise ContractError(
            "INVALID_CLI_ARGS",
            "--label must be filesystem-safe (letters, digits, '.', '_' or '-')",
            _USAGE,
        )
    return label


def _infer_engine(calc_dir: Path, explicit: str | None) -> Engine:
    if explicit:
        return Engine(explicit)
    if any((calc_dir / name).is_file() for name in _OPENMX_INPUTS) or any(calc_dir.glob("*.dat")):
        return Engine.OPENMX
    if any((calc_dir / name).is_file() for name in ("INCAR", "POSCAR")):
        return Engine.VASP
    raise ContractError(
        "VERIFY_ENGINE_REQUIRED",
        "Cannot infer engine: expected INCAR/POSCAR or an OpenMX .dat input; pass --engine explicitly.",
        _USAGE,
    )


def _input_files(calc_dir: Path, engine: Engine, extras: list[str]) -> dict[str, Path]:
    if engine is Engine.VASP:
        candidates = [calc_dir / name for name in _VASP_INPUTS]
    else:
        candidates = [calc_dir / name for name in _OPENMX_INPUTS]
        candidates.extend(sorted(calc_dir.glob("*.dat")))
    files: dict[str, Path] = {}
    for path in candidates:
        if path.is_file() and path.name not in files:
            files[path.name] = path
    for item in extras:
        if "=" not in item:
            raise ContractError("INVALID_CLI_ARGS", "--input must be NAME=PATH", _USAGE)
        name, raw_path = item.split("=", 1)
        name = name.strip()
        path = Path(raw_path).expanduser()
        if not name or Path(name).is_absolute() or ".." in Path(name).parts:
            raise ContractError("INVALID_CLI_ARGS", "--input name must be a safe relative filename", _USAGE)
        if not path.is_file():
            raise ContractError("VERIFY_INPUT_NOT_FOUND", f"Input file does not exist: {path}", _USAGE)
        if name in files and files[name] != path:
            raise ContractError("INVALID_CLI_ARGS", f"Duplicate input name: {name}", _USAGE)
        files[name] = path
    if not files:
        raise ContractError("VERIFY_INPUT_NOT_FOUND", f"No supported inputs found in {calc_dir}", _USAGE)
    return files


def _runner(name: str | None):
    return get_runner(name or "null")


def _check_available(runner: Any) -> None:
    if runner.available():
        return
    if runner.name == "crisp":
        raise ContractError(
            "CRISP_API_UNAVAILABLE",
            "crisp_api is not importable or lacks submit()/status(); install/expose the supported CRISP facade.",
            "esforge verify --calc-dir <dir> --runner null",
        )
    raise ContractError("VERIFY_RUNNER_UNAVAILABLE", f"Verification runner {runner.name!r} is unavailable.", _USAGE)


def _handle_from_manifest(workdir: Path, job_id: str, backend: str) -> JobHandle:
    manifest = read_manifest(workdir)
    return JobHandle(
        job_id=job_id,
        backend=backend,
        label=manifest.label if manifest else workdir.name,
        workdir=workdir,
        fingerprint=manifest.fingerprint if manifest else "",
    )


def _find_workspace(root: Path, job_id: str) -> Path:
    matches = []
    for manifest_path in root.rglob("manifest.json"):
        manifest = read_manifest(manifest_path.parent)
        if manifest is not None and manifest.job_id == job_id:
            matches.append(manifest_path.parent)
    if not matches:
        raise ContractError(
            "VERIFY_JOB_NOT_FOUND",
            f"No manifest for job {job_id!r} under {root}; pass the original --work-dir.",
            "esforge verify --job-id <id> --work-dir <original-workspace-root> --runner crisp",
        )
    if len(matches) > 1:
        raise ContractError(
            "VERIFY_JOB_AMBIGUOUS",
            f"Job {job_id!r} has multiple manifests under {root}; pass a more specific --work-dir.",
            "esforge verify --job-id <id> --work-dir <original-workspace-root> --runner crisp",
        )
    return matches[0]


def _analyze(artifacts: Any, runner: Any, data_path: str | None) -> dict[str, Any]:
    if runner.name == "null":
        return {
            "ok": True,
            "mode": "inputs_only",
            "engine_run": False,
            "checks": ["inputs_materialized"],
        }
    root = Path(artifacts.root)
    if artifacts.handle.label and read_manifest(root) is not None:
        engine = read_manifest(root).engine
    else:
        engine = None
    if engine is Engine.VASP:
        from vasp_guard.verify import verify_outcar

        if artifacts.path("OUTCAR") is None:
            return {
                "ok": False,
                "mode": "outcar",
                "engine_run": True,
                "error_code": "VERIFY_OUTPUT_MISSING",
                "issues": ["CRISP reported a terminal VASP job but OUTCAR is absent."],
            }
        report = verify_outcar(root)
        report.update({"mode": "outcar", "engine_run": True})
        if not report["ok"]:
            report["error_code"] = (report.get("errors") or [{}])[0].get("code", "VERIFY_FAILED")
            report["issues"] = [item["message"] for item in report.get("errors") or []]
        return report
    if engine is Engine.OPENMX:
        from omx_tools.preflight import run_preflight

        report = run_preflight(root, data_path=data_path)
        report.update({"mode": "openmx_preflight", "engine_run": True})
        if not report["ok"]:
            report["error_code"] = (report.get("errors") or [{}])[0].get("code", "VERIFY_FAILED")
            report["issues"] = [item["message"] for item in report.get("errors") or []]
        return report
    return {
        "ok": False,
        "mode": "unknown",
        "engine_run": True,
        "error_code": "VERIFY_ENGINE_UNKNOWN",
        "issues": ["Workspace manifest is missing or has an unknown engine."],
    }


def _emit_artifacts(
    runner: Any,
    handle: JobHandle,
    status: Any,
    *,
    tags: list[str],
    idempotency_key: str | None,
    collected: list[Any] | None = None,
    data_path: str | None = None,
) -> int:
    artifacts: dict[str, Any] = {
        "runner": runner.name,
        "job": handle.to_dict(),
        "status": status.to_dict(),
        "tags": tags,
        "idempotency_key": idempotency_key,
    }
    if runner.name == "crisp":
        artifacts["delivery"] = dict(ASYNC_DELIVERY_META)
    report: dict[str, Any] | None = None
    if status.is_terminal:
        if collected is not None:
            terminal = collected
        elif runner.name == "crisp":
            terminal = [runner.collect(handle, status=status)]
        else:
            terminal = collect([handle], runner, [status])
        if terminal:
            artifacts["outputs"] = terminal[0].to_dict()
            report = _analyze(terminal[0], runner, data_path)
            artifacts["report"] = report
    if report is not None and not report["ok"]:
        emit_envelope(make_envelope(
            "failed",
            f"Verification failed for {handle.label}.",
            error_code=report.get("error_code", "VERIFY_FAILED"),
            suggested_command=f"esforge verify --job-id {handle.job_id} --runner {runner.name}",
            artifacts=artifacts,
        ))
        return 1
    emit_envelope(make_envelope(
        "ok",
        f"Verification job {handle.job_id} is {status.state.value}.",
        artifacts=artifacts,
    ))
    return 0


def _submit(args: argparse.Namespace, runner: Any, tags: list[str]) -> int:
    calc_dir = Path(args.calc_dir).expanduser().resolve()
    if not calc_dir.is_dir():
        raise ContractError("VERIFY_CALC_DIR_NOT_FOUND", f"Calculation directory does not exist: {calc_dir}", _USAGE)
    engine = _infer_engine(calc_dir, args.engine)
    label = _safe_label(args.label, calc_dir)
    if args.nprocs < 1 or args.threads < 1 or (args.walltime is not None and args.walltime < 1):
        raise ContractError("INVALID_CLI_ARGS", "--nprocs/--threads/--walltime must be positive", _USAGE)
    files = _input_files(calc_dir, engine, args.input)
    metadata: dict[str, Any] = {"source_dir": str(calc_dir), "tags": tags}
    if args.idempotency_key:
        metadata["idempotency_key"] = args.idempotency_key
    if args.data_path:
        metadata["data_path"] = str(Path(args.data_path).expanduser().resolve())
    job = VerifyJob(
        label=label,
        engine=engine,
        input_files=files,
        resources=Resources(nprocs=args.nprocs, threads=args.threads, walltime_s=args.walltime),
        metadata=metadata,
    )
    root = Path(args.work_dir).expanduser().resolve() if args.work_dir else DEFAULT_WORK_ROOT
    workdir = job_workdir(root, job)
    existing = read_manifest(workdir)
    if existing is not None and args.idempotency_key:
        old_key = existing.metadata.get("idempotency_key")
        if old_key and old_key != args.idempotency_key:
            raise ContractError(
                "IDEMPOTENCY_KEY_CONFLICT",
                f"Workspace {workdir} is already bound to idempotency key {old_key!r}.",
                "esforge verify --calc-dir <dir> --work-dir <new-workspace-root> --idempotency-key <new-key>",
            )
        if existing.fingerprint != fingerprint(job):
            raise ContractError(
                "IDEMPOTENCY_KEY_CONFLICT",
                f"Idempotency key {args.idempotency_key!r} was already used for different inputs.",
                "esforge verify --calc-dir <dir> --work-dir <new-workspace-root> --idempotency-key <new-key>",
            )
        if not old_key:
            update_manifest(workdir, metadata={**existing.metadata, "idempotency_key": args.idempotency_key})

    planned = plan([job], root)
    manifest = read_manifest(workdir)
    if args.idempotency_key and manifest is not None and manifest.job_id:
        handle = _handle_from_manifest(workdir, manifest.job_id, runner.name)
        if runner.name == "crisp":
            status = JobStatus(
                handle=handle,
                state=parse_state(manifest.state),
                message="idempotent replay: returning the existing CRISP receipt without polling",
            )
        else:
            status = poll([handle], runner)[0]
        return _emit_artifacts(
            runner, handle, status, tags=tags, idempotency_key=args.idempotency_key,
            collected=[] if runner.name == "crisp" else None,
            data_path=args.data_path,
        )

    _check_available(runner)
    handles = submit(planned, runner)
    if handles:
        handle = handles[0]
        if runner.name == "crisp":
            status = JobStatus(
                handle=handle,
                state=JobState.SUBMITTED,
                message="queued asynchronously; caller is terminal and need not poll",
            )
        else:
            status = poll([handle], runner)[0]
        return _emit_artifacts(
            runner, handle, status, tags=tags, idempotency_key=args.idempotency_key,
            data_path=args.data_path,
        )
    cached = collect_cached(planned)
    if not cached:
        raise ContractError("VERIFY_SUBMIT_FAILED", "Runner accepted no job and no cached artifacts were available.", _USAGE)
    manifest = read_manifest(workdir)
    handle = _handle_from_manifest(workdir, manifest.job_id if manifest else "", runner.name)
    status = poll([handle], runner)[0]
    return _emit_artifacts(
        runner, handle, status, tags=tags, idempotency_key=args.idempotency_key,
        collected=cached, data_path=args.data_path,
    )


def _observe(args: argparse.Namespace, runner: Any, tags: list[str]) -> int:
    root = Path(args.work_dir).expanduser().resolve() if args.work_dir else DEFAULT_WORK_ROOT
    workdir = _find_workspace(root, args.job_id)
    manifest = read_manifest(workdir)
    if manifest is not None and manifest.backend and manifest.backend != runner.name:
        raise ContractError(
            "VERIFY_RUNNER_MISMATCH",
            f"Job {args.job_id!r} was submitted with {manifest.backend!r}, not {runner.name!r}.",
            f"esforge verify --job-id {args.job_id} --work-dir {root} --runner {manifest.backend}",
        )
    handle = _handle_from_manifest(workdir, args.job_id, runner.name)
    _check_available(runner)
    status = poll([handle], runner)[0]
    return _emit_artifacts(
        runner, handle, status, tags=tags, idempotency_key=args.idempotency_key,
        data_path=args.data_path or (manifest.metadata.get("data_path") if manifest else None),
    )


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if any(item in ("-h", "--help") for item in raw):
        emit_envelope(_help_envelope())
        return 0
    parser = _parser()
    try:
        args = parser.parse_args(raw)
    except SystemExit as exc:
        return int(exc.code or 0)
    try:
        tags = _safe_tags(args.tag)
        if args.job_id:
            if args.runner:
                runner = _runner(args.runner)
            else:
                # The manifest is the source of truth when --runner is omitted.
                root = Path(args.work_dir).expanduser().resolve() if args.work_dir else DEFAULT_WORK_ROOT
                manifest = read_manifest(_find_workspace(root, args.job_id))
                runner = _runner(manifest.backend if manifest and manifest.backend else "null")
            return _observe(args, runner, tags)
        if not args.calc_dir:
            raise ContractError("INVALID_CLI_ARGS", "--calc-dir is required unless --job-id is supplied", _USAGE)
        runner = _runner(args.runner)
        return _submit(args, runner, tags)
    except ContractError as exc:
        emit_envelope(exc.to_envelope())
        return exc.exit_code
    except RunnerUnavailable as exc:
        emit_envelope(make_envelope(
            "blocked", str(exc), error_code="CRISP_API_UNAVAILABLE",
            suggested_command="esforge verify --calc-dir <dir> --runner null",
        ))
        return 2
    except RunnerError as exc:
        emit_envelope(make_envelope(
            "failed", str(exc), error_code="VERIFY_RUNNER_ERROR",
            suggested_command=_USAGE,
        ))
        return 1
    except (OSError, ValueError) as exc:
        emit_envelope(make_envelope(
            "blocked", str(exc), error_code="VERIFY_INPUT_INVALID",
            suggested_command=_USAGE,
        ))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
