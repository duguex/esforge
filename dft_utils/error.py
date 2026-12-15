"""Compatibility helpers for ADR-0012 pure-machine JSON CLIs.

The canonical implementation lives in :mod:`dft_utils.agent_contract`.
"""

from dft_utils.agent_contract import (  # noqa: F401
    ENVELOPE_SCHEMA,
    SelfCorrectingArgumentParser,
    emit_envelope,
    make_envelope,
)


class AgentArgumentParser(SelfCorrectingArgumentParser):
    """Self-correcting parser with a default suggestion for nested parsers."""

    def __init__(self, *args, suggested_command="dft capabilities", **kwargs):
        super().__init__(*args, suggested_command=suggested_command, **kwargs)


def make_error(msg: str, suggestion: str = "", **extra) -> dict:
    return make_envelope(
        "blocked",
        msg,
        error_code="TOOL_ERROR",
        suggested_command=suggestion or "dft capabilities",
        artifacts=extra,
    )


def make_suggestion_response(hint: str, matches: list[str], **extra) -> dict:
    """Build an envelope for an ambiguous match."""
    return make_envelope(
        "ok", hint, warnings=[hint], artifacts={"matches": matches, **extra}
    )


def print_error(msg: str, suggestion: str = "", **extra) -> None:
    """Emit a blocked envelope and exit 1 (legacy helper)."""
    emit_envelope(make_error(msg, suggestion, **extra))
    raise SystemExit(1)


def make_debug_response(data: dict, debug_log: list[str]) -> dict:
    """Attach debug information to an existing payload."""
    data["_debug"] = debug_log
    return data
