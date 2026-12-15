#!/usr/bin/env python3
"""Zero-dependency shared primitives for ADR-0012 v2 Pure-Agent tools.

Provides:
- Envelope construction & pure JSON emission (agent_tools.envelope/v2)
- Output-budget primitives: project_fields (--fields) & apply_output_budget (--max-bytes spill-to-file)
- Async delivery metadata (QUEUED_DELIVERY_META)
- --unsafe-override parsing, reason & whitelist enforcement, JSONL audit log
- Preflight -> Canary -> Bulk contract_hash & canary_token issuance/verification
- SelfCorrectingArgumentParser (exits 2 with envelope/v2 on bad CLI flags)
- Assertion helpers for tests/test_agent_misuse.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

ENVELOPE_SCHEMA = "agent_tools.envelope/v2"
CAPABILITIES_SCHEMA = "agent_tools.capabilities/v1"
CANARY_SCHEMA = "agent_tools.canary_token/v1"
PLAN_SCHEMA = "agent_tools.rollout_plan/v1"
CLI_SCHEMA = "agent_tools.cli_schema/v1"

DEFAULT_AUDIT_LOG = Path.home() / ".local/state/agent_tools/unsafe_overrides.jsonl"
DEFAULT_OUTPUT_MAX_BYTES = 16384

QUEUED_DELIVERY_META: dict[str, Any] = {
    "mode": "queued_for_daemon",
    "terminal_for_caller": True,
    "poll_recommended": False,
    "note": "已安全入库交付后台异步处理；调用方职责已完成，无需轮询等待。",
}


class ContractError(Exception):
    """Structured entry-gate failure that renders directly into envelope/v2."""

    def __init__(
        self,
        error_code: str,
        message: str,
        suggested_command: str,
        *,
        status: str = "blocked",
        exit_code: int = 2,
        next_actions: Iterable[str] = (),
        human_required: bool = False,
        artifacts: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.message = message
        self.suggested_command = suggested_command
        self.status = status
        self.exit_code = exit_code
        self.next_actions = list(next_actions)
        self.human_required = human_required
        self.artifacts = dict(artifacts or {})

    def to_envelope(self) -> dict[str, Any]:
        return make_envelope(
            self.status,
            self.message,
            error_code=self.error_code,
            suggested_command=self.suggested_command,
            next_actions=self.next_actions,
            human_required=self.human_required,
            artifacts=self.artifacts,
        )


def make_envelope(
    status: str,
    message: str,
    *,
    error_code: str | None = None,
    suggested_command: str | None = None,
    warnings: Iterable[str] = (),
    next_actions: Iterable[str] = (),
    human_required: bool = False,
    artifacts: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if status not in ("ok", "blocked", "failed", "not_measured"):
        raise ValueError(f"invalid envelope status: {status!r}")
    if status in ("blocked", "failed"):
        if not error_code:
            raise ValueError("error_code is required when status is blocked or failed")
        if not suggested_command or not suggested_command.strip():
            raise ValueError("suggested_command is required when status is blocked or failed")
    return {
        "schema": ENVELOPE_SCHEMA,
        "status": status,
        "error_code": error_code,
        "message": message,
        "suggested_command": suggested_command,
        "warnings": [str(w) for w in warnings],
        "next_actions": [str(a) for a in next_actions],
        "human_required": bool(human_required),
        "artifacts": dict(artifacts or {}),
    }


def emit_envelope(payload: Mapping[str, Any], *, human: bool = False, stream: Any = None) -> None:
    out = stream or sys.stdout
    if not human:
        print(json.dumps(dict(payload), ensure_ascii=False, indent=2), file=out)
        return
    print(f"[{payload['status']}] {payload['message']}", file=out)
    if payload.get("error_code"):
        print(f"  error_code: {payload['error_code']}", file=out)
    if payload.get("suggested_command"):
        print(f"  suggested_command: {payload['suggested_command']}", file=out)
    for w in payload.get("warnings") or ():
        print(f"  warning: {w}", file=out)
    if payload.get("artifacts"):
        print(json.dumps(payload["artifacts"], ensure_ascii=False, indent=2), file=out)


def project_fields(data: Any, fields: Iterable[str] | str | None) -> Any:
    """Project selected top-level keys from a dict or list of dicts (--fields)."""
    if not fields:
        return data
    if isinstance(fields, str):
        keys = [k.strip() for k in fields.split(",") if k.strip()]
    else:
        keys = [str(k).strip() for k in fields if str(k).strip()]
    if not keys:
        return data
    if isinstance(data, Mapping):
        return {k: data.get(k) for k in keys if k in data}
    if isinstance(data, list):
        return [
            {k: item.get(k) for k in keys if k in item} if isinstance(item, Mapping) else item
            for item in data
        ]
    return data


def apply_output_budget(
    artifacts: Mapping[str, Any],
    *,
    max_bytes: int = DEFAULT_OUTPUT_MAX_BYTES,
    spill_dir: Path | None = None,
    prefix: str = "agent_tool_output",
) -> tuple[dict[str, Any], bool]:
    """Enforce context-window byte budget on artifacts; spill full JSON to disk if exceeded.

    Returns ``(final_artifacts, was_spilled)``. Pass ``max_bytes=0`` to disable spilling.
    """
    art_dict = dict(artifacts)
    if not max_bytes or max_bytes <= 0:
        return art_dict, False
    serialized = json.dumps(art_dict, ensure_ascii=False, default=str)
    byte_len = len(serialized.encode("utf-8"))
    if byte_len <= max_bytes:
        return art_dict, False

    target_dir = spill_dir or (Path(tempfile.gettempdir()) / "agent_tools_spill")
    target_dir.mkdir(parents=True, exist_ok=True)
    spill_path = target_dir / f"{prefix}_{uuid.uuid4().hex[:10]}.json"
    spill_path.write_text(serialized + "\n", encoding="utf-8")

    summary: dict[str, Any] = {
        "spilled": True,
        "artifact_file": str(spill_path),
        "byte_size": byte_len,
        "max_bytes": max_bytes,
        "top_level_keys": list(art_dict.keys()),
    }
    for k, v in art_dict.items():
        if isinstance(v, list):
            summary[f"{k}_count"] = len(v)
        elif isinstance(v, (int, float, bool, str)) and len(str(v)) <= 120:
            summary[k] = v
    return summary, True


def parse_unsafe_overrides(
    raw_overrides: Iterable[str] | None,
    reason: str | None,
    *,
    allowed_keys: Iterable[str],
    tool: str,
    command: str,
    standard_command: str,
    audit_log_path: Path | None = None,
    record_audit: bool = True,
) -> dict[str, str]:
    """Parse and validate --unsafe-override key=value pairs + mandatory reason."""
    items = [x for x in (raw_overrides or ()) if x is not None]
    if not items:
        return {}

    clean_reason = (reason or "").strip()
    if len(clean_reason) < 4:
        raise ContractError(
            "OVERRIDE_REASON_REQUIRED",
            "使用 --unsafe-override 必须同时提供非空 --override-reason（至少 4 个字符）。",
            standard_command,
            next_actions=[
                f'{standard_command} --unsafe-override {" --unsafe-override ".join(items)} --override-reason "<说明原因>"'
            ],
        )

    allowed = set(allowed_keys)
    parsed: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ContractError(
                "INVALID_OVERRIDE_SYNTAX",
                f"--unsafe-override 参数格式应为 key=value，实际收到: {item!r}",
                standard_command,
            )
        k, v = item.split("=", 1)
        k = k.strip()
        v = v.strip()
        if k not in allowed:
            raise ContractError(
                "UNKNOWN_OVERRIDE_KEY",
                f"不允许覆写键 {k!r}；允许的覆写键: {sorted(allowed)}",
                standard_command,
                artifacts={"allowed_keys": sorted(allowed), "rejected_key": k},
            )
        parsed[k] = v

    if record_audit:
        log_path = audit_log_path or DEFAULT_AUDIT_LOG
        log_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "tool": tool,
            "command": command,
            "overrides": parsed,
            "reason": clean_reason,
            "cwd": os.getcwd(),
        }
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    return parsed


def compute_contract_hash(contract_payload: Mapping[str, Any]) -> str:
    """Compute canonical sha256:<hex> hash for Preflight/Canary/Bulk locking."""
    canonical = json.dumps(contract_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"sha256:{digest}"


@dataclass(frozen=True)
class CanaryToken:
    tool: str
    token_id: str
    contract_hash: str
    canary_sample: str
    verdict: str
    checks: tuple[dict[str, Any], ...]
    issued_at: str
    expires_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": CANARY_SCHEMA,
            "tool": self.tool,
            "token_id": self.token_id,
            "contract_hash": self.contract_hash,
            "canary_sample": self.canary_sample,
            "verdict": self.verdict,
            "checks": list(self.checks),
            "issued_at": self.issued_at,
            "expires_at": self.expires_at,
        }


def issue_canary_token(
    *,
    tool: str,
    contract_hash: str,
    canary_sample: str,
    checks: Iterable[Mapping[str, Any]],
    gate_dir: Path,
    ttl_hours: float = 24.0,
) -> tuple[CanaryToken, Path]:
    """Issue and persist a canary token under gate_dir."""
    check_list = [dict(c) for c in checks]
    all_passed = bool(check_list) and all(bool(c.get("passed")) for c in check_list)
    verdict = "pass" if all_passed else "fail"
    now = datetime.now(timezone.utc)
    expires = now + timedelta(hours=ttl_hours)
    token_id = f"canary_{uuid.uuid4().hex[:12]}"
    token = CanaryToken(
        tool=tool,
        token_id=token_id,
        contract_hash=contract_hash,
        canary_sample=canary_sample,
        verdict=verdict,
        checks=tuple(check_list),
        issued_at=now.isoformat().replace("+00:00", "Z"),
        expires_at=expires.isoformat().replace("+00:00", "Z"),
    )
    gate_dir.mkdir(parents=True, exist_ok=True)
    short_hash = contract_hash.split(":", 1)[-1][:12]
    token_path = gate_dir / f"{token_id}_{short_hash}.json"
    token_path.write_text(json.dumps(token.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return token, token_path


def verify_canary_token(
    token_path: Path | None,
    *,
    expected_tool: str,
    expected_contract_hash: str,
    canary_command: str,
) -> dict[str, Any]:
    """Verify a canary token before allowing Bulk execution."""
    if token_path is None:
        raise ContractError(
            "CANARY_TOKEN_REQUIRED",
            "批量操作必须先通过 Canary 验证并传入 --canary-token。",
            canary_command,
        )
    if not token_path.is_file():
        raise ContractError(
            "CANARY_TOKEN_NOT_FOUND",
            f"找不到 Canary 令牌文件: {token_path}",
            canary_command,
        )
    try:
        data = json.loads(token_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(
            "CANARY_TOKEN_INVALID",
            f"无法解析 Canary 令牌: {exc}",
            canary_command,
        ) from exc

    if data.get("schema") != CANARY_SCHEMA or data.get("tool") != expected_tool:
        raise ContractError(
            "CANARY_TOKEN_MISMATCH",
            f"Canary 令牌不适用于工具 {expected_tool!r}。",
            canary_command,
        )
    if data.get("verdict") != "pass":
        raise ContractError(
            "CANARY_VERDICT_FAILED",
            f"Canary 体检未通过（verdict={data.get('verdict')!r}），禁止放量。",
            canary_command,
            artifacts={"checks": data.get("checks", [])},
        )
    if data.get("contract_hash") != expected_contract_hash:
        raise ContractError(
            "CANARY_HASH_MISMATCH",
            "当前批量契约哈希与 Canary 令牌不一致（配置或输入已变化），请重新运行 Canary。",
            canary_command,
            artifacts={
                "token_hash": data.get("contract_hash"),
                "current_hash": expected_contract_hash,
            },
        )
    try:
        exp = datetime.fromisoformat(str(data.get("expires_at", "")).replace("Z", "+00:00"))
        if exp.tzinfo is None:
            exp = exp.replace(tzinfo=timezone.utc)
    except ValueError as exc:
        raise ContractError(
            "CANARY_TOKEN_INVALID",
            f"Canary 令牌过期时间格式非法: {exc}",
            canary_command,
        ) from exc

    if exp <= datetime.now(timezone.utc):
        raise ContractError(
            "CANARY_TOKEN_EXPIRED",
            f"Canary 令牌已于 {data.get('expires_at')} 过期，请重新运行 Canary。",
            canary_command,
        )
    return data


class SelfCorrectingArgumentParser(argparse.ArgumentParser):
    """argparse subclass that emits envelope/v2 and exits 2 on invalid CLI arguments."""

    def __init__(self, *args: Any, suggested_command: str, **kwargs: Any) -> None:
        self._suggested_command = suggested_command
        super().__init__(*args, **kwargs)

    def error(self, message: str) -> None:
        env = make_envelope(
            "blocked",
            f"参数错误: {message}",
            error_code="INVALID_CLI_ARGS",
            suggested_command=self._suggested_command,
        )
        emit_envelope(env, human=False)
        sys.exit(2)


def assert_blocked_envelope(
    payload: Mapping[str, Any],
    *,
    expected_code: str | None = None,
    suggested_contains: str | None = None,
) -> None:
    """Reusable assertion helper for tests/test_agent_misuse.py across repos."""
    assert payload.get("schema") == ENVELOPE_SCHEMA, f"bad schema: {payload.get('schema')!r}"
    assert payload.get("status") in ("blocked", "failed"), f"expected blocked/failed, got {payload.get('status')!r}"
    assert payload.get("error_code"), "missing error_code"
    if expected_code is not None:
        assert payload.get("error_code") == expected_code, (
            f"expected error_code={expected_code!r}, got {payload.get('error_code')!r}"
        )
    sc = payload.get("suggested_command")
    assert isinstance(sc, str) and sc.strip(), "missing suggested_command"
    if suggested_contains is not None:
        assert suggested_contains in sc, f"expected {suggested_contains!r} in suggested_command {sc!r}"
