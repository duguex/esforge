"""Contract tests: esforge verify tags use the crisp five-tag queue taxonomy.

crisp_light#220 retired the legacy ``free`` tag; ``esforge verify`` must emit
only positive/negated tags from the five-tag vocabulary and its default tag
must match at least one queue in the crisp template inventory.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from dft_utils.agent_contract import ContractError
from dft_utils.verify.cli import _safe_tags

INVENTORY_FILE = Path(
    os.environ.get(
        "CRISP_TEMPLATE_INVENTORY",
        "/home/duguex/agent_tools/crisp/inventory/clusters.json",
    )
)


def _queue_matches_tag_filter(queue_tags: set[str], tag_filter: list[str]) -> bool:
    """Mirror crisp shared.scheduling.queue_matches_tag_filter."""
    for raw in tag_filter:
        if raw.startswith("!"):
            if raw[1:] in queue_tags:
                return False
        elif raw not in queue_tags:
            return False
    return True


def _inventory_queue_tag_sets(path: Path) -> list[set[str]]:
    clusters = json.loads(path.read_text(encoding="utf-8"))
    queues: list[set[str]] = []
    for cluster in clusters:
        for queue in cluster.get("queues", []):
            raw = queue.get("tags", [])
            if isinstance(raw, str):
                raw = json.loads(raw)
            queues.append({str(tag) for tag in raw if isinstance(tag, str)})
    return queues


def test_safe_tags_defaults_and_alias_to_negated_free_queue() -> None:
    assert _safe_tags([]) == ["!paid"]
    assert _safe_tags(["free"]) == ["!paid"]
    assert _safe_tags(["gpu"]) == ["!paid", "gpu"]
    assert _safe_tags(["!gpu"]) == ["!paid", "!gpu"]
    assert "free" not in _safe_tags(["free"])


def test_safe_tags_rejects_retired_and_unknown_positive_tags() -> None:
    for tag in ("cpu", "long", "short", "v100"):
        with pytest.raises(ContractError) as exc:
            _safe_tags([tag])
        assert exc.value.error_code == "INVALID_CLI_ARGS"
    for tag in ("paid", "101", "113"):
        with pytest.raises(ContractError) as exc:
            _safe_tags([tag])
        assert exc.value.error_code == "PAID_PARTITION_FORBIDDEN"


def test_emitted_tags_match_crisp_template_inventory_queue() -> None:
    if not INVENTORY_FILE.is_file():
        pytest.skip(f"crisp template inventory unavailable at {INVENTORY_FILE}")
    queues = _inventory_queue_tag_sets(INVENTORY_FILE)
    assert queues, "crisp template inventory exposes no queues"
    for raw in ([], ["free"], ["gpu"]):
        tags = _safe_tags(raw)
        assert any(_queue_matches_tag_filter(queue, tags) for queue in queues), (
            f"emitted tags {tags} match no queue in {INVENTORY_FILE}"
        )
