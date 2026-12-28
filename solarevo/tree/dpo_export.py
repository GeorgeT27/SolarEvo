"""Preference pairs from rollout trees: two continuations of the same prompt, of which one did clearly better.

Read the output with ``json.loads`` per line, for the reason given in ``solarevo.runtime.sft_export``.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

from solarevo.runtime.external_hints import find_leaks, strip_block
from solarevo.runtime.messages import drop_nulls
from solarevo.runtime.sft_export import (
    HINT_LEAK_MODES,
    REASONING_MODES,
    _drop_format_error_turns,
    _model_text,
    _to_template_message,
    current_tools,
    is_truncated,
    tree_path,
)
from solarevo.tools import FailureTag

from .advantage import check_tree

logger = logging.getLogger(__name__)

L1_FAILURE_SCORE, L2_FAILURE_SCORE = -1.0, -0.5
_DOUBTFUL = {FailureTag.UNCONFIRMED_NOISE.value, FailureTag.BOARD_REGRESSION.value}
_TREE_KEYS = ("tree_id", "base_model", "station_id", "split_group", "model", "policy", "prompt_version", "significance_delta", "compact_tool_history")


def pair_score(node: Mapping[str, Any]) -> Optional[float]:
    """How good a node is, in terms of gain over its parent. None if it proves nothing, e.g. because it was cut off."""
    if is_truncated(node):
        return None
    if node.get("l1_passed") is False:
        return L1_FAILURE_SCORE
    gain = node.get("marginal_gain")
    if gain is not None:
        return min(gain, 0.0) - 0.01 if _is_doubtful(node) else gain
    crashed = node.get("l1_passed") and node["segment"].get("fold_reason") == "l2_result" and node.get("delta_gain") is None
    return L2_FAILURE_SCORE if crashed else None


def check_options(*, min_margin: Optional[float], max_pairs_per_group: int, reasoning_mode: str, hint_leaks: str) -> None:
    """Raises ValueError for options that make no sense."""
    if min_margin is not None and not (math.isfinite(min_margin) and min_margin >= 0):
        raise ValueError(f"min_margin must be a number of at least 0, got {min_margin}")
    if max_pairs_per_group < 1:
        raise ValueError(f"max_pairs_per_group must be at least 1, got {max_pairs_per_group}")
    if reasoning_mode not in REASONING_MODES:
        raise ValueError(f"reasoning_mode must be one of {REASONING_MODES}, got '{reasoning_mode}'.")
    if hint_leaks not in HINT_LEAK_MODES:
        raise ValueError(f"hint_leaks must be one of {HINT_LEAK_MODES}, got '{hint_leaks}'.")


def tree_to_dpo_pairs(
    tree: Mapping[str, Any],
    *,
    min_margin: Optional[float] = None,
    max_pairs_per_group: int = 2,
    reasoning_mode: str = "think",
    strip_external_hints: bool = True,
    hint_leaks: str = "drop",
    allow_compacted: bool = False,
) -> List[Dict[str, Any]]:
    """The pairs of one tree.

    In each group of siblings the best reliable node is preferred to the worst one that reached L2, then to one
    that failed L1, then to the others in this order.

    Args:
        min_margin: Least difference in ``pair_score``. Default: ``significance_delta``, but at least 0.002.
        reasoning_mode: As for ``episode_to_sft_samples``.
        strip_external_hints: Remove the hints from the prompts.
        hint_leaks: Then "drop" leaves out nodes that still refer to hints of their path; "keep" marks their pairs.

    Raises:
        ValueError: Not a rollout_tree, or one with compacted tool results without ``allow_compacted``.
    """
    check_options(min_margin=min_margin, max_pairs_per_group=max_pairs_per_group, reasoning_mode=reasoning_mode, hint_leaks=hint_leaks)
    check_tree(tree, allow_compacted=allow_compacted)
    tools = current_tools(tree)
    margin = max(tree.get("significance_delta") or 0.0, 0.002) if min_margin is None else min_margin

    groups: Dict[str, List[Mapping[str, Any]]] = {}
    for node in tree["nodes"]:
        if pair_score(node) is not None:
            groups.setdefault(node["sibling_group_id"], []).append(node)
    pairs = []
    leaking = 0
    for group, nodes in groups.items():
        if any(node.get("prompt_sha256") != nodes[0].get("prompt_sha256") or _prompt(node) != _prompt(nodes[0]) for node in nodes):
            logger.warning("Tree %s: the siblings %s had different prompts and were left out", tree["tree_id"], group)
            continue
        sides = [side for node in nodes if (side := _side(tree, node, strip_external_hints))]
        if hint_leaks == "drop":
            leaking += sum(bool(side["leaks"]) for side in sides)
            sides = [side for side in sides if not side["leaks"]]
        for chosen, rejected in _choose(sides, margin, max_pairs_per_group):
            metadata = {
                **{key: tree[key] for key in _TREE_KEYS if key in tree},
                "sibling_group_id": group,
                "prompt_sha256": chosen["node"].get("prompt_sha256"),  # of the original prompt, with the hints
                "chosen_node_id": chosen["node"]["node_id"],
                "rejected_node_id": rejected["node"]["node_id"],
                "chosen_score": chosen["score"],
                "rejected_score": rejected["score"],
                "margin": round(chosen["score"] - rejected["score"], 6),
                "rejected_failure_tag": rejected["node"]["segment"].get("failure_tag"),
                "hint_leaks": sorted({*chosen["leaks"], *rejected["leaks"]}) or None,
            }
            pairs.append(drop_nulls({
                "prompt": [_to_template_message(message, reasoning_mode) for message in chosen["messages"][:2]],
                "chosen": [_to_template_message(message, reasoning_mode) for message in chosen["messages"][2:]],
                "rejected": [_to_template_message(message, reasoning_mode) for message in rejected["messages"][2:]],
                "tools": tools,
                "metadata": metadata,
            }))
    if leaking:
        logger.warning("Tree %s: left out %d nodes that refer to the external hints", tree["tree_id"], leaking)
    return pairs


def convert_tree_file(trace_path: Union[str, Path], output_path: Union[str, Path], *, allow_compacted: bool = False, **options: Any) -> int:
    """Write the pairs of all rollout trees of a file and return their number; see ``tree_to_dpo_pairs`` for the options."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    count = other_mode = compacted = 0
    with Path(trace_path).open(encoding="utf-8") as source, output.open("w", encoding="utf-8") as sink:
        for line in source:
            if not line.strip():
                continue
            tree = json.loads(line)
            if tree.get("mode", "rollout_tree") != "rollout_tree":
                other_mode += 1
                continue
            if tree.get("compact_tool_history") and not allow_compacted:
                compacted += 1
                continue
            for pair in tree_to_dpo_pairs(tree, allow_compacted=allow_compacted, **options):
                sink.write(json.dumps(pair, ensure_ascii=False) + "\n")
                count += 1
    if other_mode:
        logger.warning("Skipped %d trees that are not rollout_tree", other_mode)
    if compacted:
        logger.warning("Skipped %d trees with compact_tool_history: their model saw shortened tool results", compacted)
    return count


def _is_doubtful(node: Mapping[str, Any]) -> bool:
    return bool(node.get("regression_guard_triggered")) or node["segment"].get("failure_tag") in _DOUBTFUL


def _prompt(node: Mapping[str, Any]) -> List[Any]:
    return [(message["role"], message["content"]) for message in node["segment"]["messages"][:2]]


def _side(tree: Mapping[str, Any], node: Mapping[str, Any], strip: bool) -> Optional[Dict[str, Any]]:
    """A node as one side of a pair; None if no usable turn of the model is left."""
    segment = node["segment"]
    messages, _ = _drop_format_error_turns(segment["messages"])
    if not any(message["role"] == "assistant" for message in messages):
        return None
    leaks: List[str] = []
    if strip:
        if "external_hints_meta" in segment:
            messages[1] = {**messages[1], "content": strip_block(messages[1]["content"])}
        # A hypothesis inspired by the hints of an ancestor comes back through the lineage table.
        path = [step.get("segment", {}) for step in tree_path(tree, node["node_id"])]
        metas = [step["external_hints_meta"] for step in path if "external_hints_meta" in step]
        leaks = find_leaks(_model_text(messages), metas) if metas else []
    return {"node": node, "score": pair_score(node), "messages": messages, "leaks": leaks}


def _choose(sides: Sequence[Dict[str, Any]], margin: float, limit: int) -> List[tuple[Dict[str, Any], Dict[str, Any]]]:
    reliable = [side for side in sides if side["node"].get("l1_passed") is True and "marginal_gain" in side["node"]
                and not _is_doubtful(side["node"])]
    if not reliable:
        return []
    best = max(reliable, key=lambda side: side["score"])
    worse = [side for side in sides if side is not best and best["score"] - side["score"] >= margin - 1e-9]  # 0.012 - 0.010 < 0.002
    broken = [side for side in worse if side["node"]["l1_passed"] is False]
    scored = sorted((side for side in worse if side["node"]["l1_passed"]), key=lambda side: side["score"])
    return [(best, side) for side in [*scored[:1], *broken[:1], *scored[1:], *broken[1:]][:limit]]
