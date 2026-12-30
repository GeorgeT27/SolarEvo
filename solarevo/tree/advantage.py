"""Advantages of the nodes of rollout trees, for Tree-GRPO / GiGPO. Standard library only.

A leaf is worth its reward. Any other node is worth its own reward plus a share of what its children add to it on
average. Trees expand only their best nodes, so failed children must not make those worth less than siblings that were
never expanded. A node's advantage compares its value with all nodes of the batch, and with its siblings, which started
from the same prompt.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Literal, Mapping, Optional, Sequence, Tuple, Union, get_args

from solarevo.runtime.sft_export import is_truncated, tree_path
from solarevo.tools import FailureTag

from .schema import ROOT_ID, TREE_SCHEMA_VERSION, TreeRecord

Node = Mapping[str, Any]
Tree = Mapping[str, Any]
LeafReward = Callable[[Node, Sequence[Node], Tree], float]
GlobalScope = Literal["all", "depth"]
LocalSignal = Literal["value", "marginal_gain"]
ParentBackup = Literal["floored_blend", "child_mean"]


@dataclass(frozen=True)
class RewardWeights:
    """Constants of the composite reward of doc/02, section 3.2.

    Its terms for alignment and for the number of parameters are left out: tree traces do not record them.
    """

    gain_cap: float = 5.0  # gains are in units of significance_delta; losses are cut at -1
    hpo_cap: float = 2.0
    hpo_after_gain: float = 0.65  # value of tuning once the mechanism itself has a significant gain
    hpo_alone: float = 0.20
    l2_cost: float = 0.05
    hpo_cost: float = 0.1
    hpo_growth: float = 1.5  # each further search costs this many times the one before
    failure: float = 2.0  # below any scored result of usual depth, or crashing would pay off after a bad idea


@dataclass(frozen=True)
class NodeAdvantage:
    """One node; ``(tree_id, node_id)`` identifies it, its exp_id would not."""

    tree_id: str
    node_id: str
    sibling_group_id: str
    depth: int
    value: float
    global_advantage: float
    local_advantage: float
    advantage: float
    weight: float = 1.0  # never the number of leaves below it


@dataclass(frozen=True)
class AdvantageBatch:
    items: List[NodeAdvantage]
    is_zero_variance_group: bool  # all values are equal: nothing to learn, skip the batch
    excluded_nodes: List[Tuple[str, str]] = field(default_factory=list)  # (tree_id, node_id)


def default_leaf_reward(node: Node, path_nodes: Sequence[Node], tree: Tree, *, weights: RewardWeights = RewardWeights()) -> float:
    """Reward of the path that ends in ``node``: gain of the mechanism, discounted gain of tuning, minus the costs."""
    if not node.get("l1_passed") or node.get("marginal_gain") is None:
        return -weights.failure
    delta = tree.get("significance_delta") or 0.002
    gains, runs = {"arch": 0.0, "hpo": 0.0}, {"arch": 0, "hpo": 0}
    for step in path_nodes:
        gain = _net_gain(step)
        if gain is None:
            continue
        kind = "hpo" if step["segment"].get("trial_kind", "arch") == "hpo" else "arch"
        gains[kind] += gain
        runs[kind] += 1
    discount = weights.hpo_after_gain if gains["arch"] > delta else weights.hpo_alone
    gain = _clip(gains["arch"] / delta, -1.0, weights.gain_cap) + discount * _clip(gains["hpo"] / delta, 0.0, weights.hpo_cap)
    cost = weights.l2_cost * runs["arch"] + weights.hpo_cost * sum(weights.hpo_growth ** index for index in range(runs["hpo"]))
    return gain - cost


def compute_tree_advantages(
    trees: Sequence[Union[Tree, TreeRecord]],
    *,
    leaf_reward_fn: LeafReward = default_leaf_reward,
    local_weight: float = 0.5,
    global_scope: GlobalScope = "all",
    local_signal: LocalSignal = "value",
    parent_backup: ParentBackup = "floored_blend",
    child_weight: float = 0.5,
    normalize_std: bool = False,
    allow_compacted: bool = False,
    eps: float = 1e-8,
) -> AdvantageBatch:
    """Advantages of all valid nodes of one batch: trees of the same task, as records or as lines of the trace.

    Args:
        leaf_reward_fn: Called as ``(node, path_nodes, tree)`` with the dicts of the trace; the path starts below the root.
        global_scope: Compare with all nodes, or only with those of the same depth.
        local_signal: What siblings are compared by. With "marginal_gain", those without a score are left out of
            the comparison and have no local advantage.
        parent_backup: Value of a node with children, retests not counted. "floored_blend":
            ``(1 - child_weight) * own + child_weight * max(own, mean of the children)``, never below its own reward.
            "child_mean": only the mean, for trees in which every node was expanded.
        child_weight: From 0 to 1; for "floored_blend".
        normalize_std: Also divide by the standard deviation. Off as in Dr. GRPO, because it favours easy tasks.
        allow_compacted: Accept trees whose model saw shortened tool results, unlike the messages recorded.

    Raises:
        ValueError: A wrong option, a tree of another mode or format, siblings with different prompts, or a broken tree.
    """
    if global_scope not in get_args(GlobalScope):
        raise ValueError(f"global_scope must be one of {get_args(GlobalScope)}, got {global_scope!r}")
    if local_signal not in get_args(LocalSignal):
        raise ValueError(f"local_signal must be one of {get_args(LocalSignal)}, got {local_signal!r}")
    if parent_backup not in get_args(ParentBackup):
        raise ValueError(f"parent_backup must be one of {get_args(ParentBackup)}, got {parent_backup!r}")
    if not 0.0 <= child_weight <= 1.0:
        raise ValueError(f"child_weight must be between 0 and 1, got {child_weight!r}")
    share = child_weight if parent_backup == "floored_blend" else None

    nodes: Dict[Tuple[str, str], Node] = {}
    values: Dict[Tuple[str, str], float] = {}
    excluded: List[Tuple[str, str]] = []
    seen = set()
    for item in trees:
        tree = item.to_dict() if isinstance(item, TreeRecord) else item
        _check(tree, allow_compacted)
        tree_id = tree["tree_id"]
        if tree_id in seen:
            raise ValueError(f"tree_id {tree_id!r} occurs twice in the batch")
        seen.add(tree_id)
        excluded += [(tree_id, node["node_id"]) for node in tree["nodes"] if is_truncated(node)]
        valid = [node for node in tree["nodes"] if not is_truncated(node)]
        nodes.update({(tree_id, node["node_id"]): node for node in valid})
        values.update({(tree_id, name): value for name, value in _values(tree, valid, leaf_reward_fn, share).items()})

    everywhere: Dict[Any, Dict[Tuple[str, str], float]] = {}
    siblings: Dict[Tuple[str, str], Dict[Tuple[str, str], float]] = {}
    prompts: Dict[Tuple[str, str], Optional[str]] = {}
    for key, node in nodes.items():
        everywhere.setdefault(node["depth"] if global_scope == "depth" else None, {})[key] = values[key]
        group = (key[0], node["sibling_group_id"])
        if prompts.setdefault(group, node.get("prompt_sha256")) != node.get("prompt_sha256"):
            raise ValueError(f"The siblings {group[1]} of tree {group[0]!r} have different prompt_sha256")
        signal = values[key] if local_signal == "value" else _net_gain(node)
        if signal is not None:
            siblings.setdefault(group, {})[key] = signal

    global_part = _center(everywhere, normalize_std, eps)
    local_part = _center(siblings, normalize_std, eps)
    items = []
    for key, node in nodes.items():
        overall, local = global_part[key], local_part.get(key, 0.0)
        total = overall + local_weight * local
        items.append(NodeAdvantage(key[0], key[1], node["sibling_group_id"], node["depth"], values[key], overall, local, total))
    return AdvantageBatch(items, _variance(list(values.values())) <= eps, excluded)


def _check(tree: Tree, allow_compacted: bool) -> None:
    check_tree(tree, allow_compacted=allow_compacted)
    depths = {ROOT_ID: 0}
    for node in sorted(tree["nodes"], key=lambda node: node["depth"]):
        name, parent = node["node_id"], node["parent_node_id"]
        if name in depths:
            raise ValueError(f"Tree {tree['tree_id']!r} has two nodes {name!r}")
        if depths.get(parent) != node["depth"] - 1:
            raise ValueError(f"Node {name!r} of tree {tree['tree_id']!r}: its parent {parent!r} is not one level above it")
        depths[name] = node["depth"]


def check_tree(tree: Tree, *, allow_compacted: bool) -> None:
    """Raises ValueError unless the tree is on-policy data of the known format."""
    if tree.get("trace_schema_version") != TREE_SCHEMA_VERSION:
        raise ValueError(f"Expected a {TREE_SCHEMA_VERSION} record, got {tree.get('trace_schema_version')!r}")
    if tree.get("mode") != "rollout_tree":
        raise ValueError(f"Tree {tree.get('tree_id')!r} has mode {tree.get('mode')!r}; only rollout_tree is on-policy")
    if tree.get("compact_tool_history") and not allow_compacted:
        raise ValueError(f"The model of tree {tree.get('tree_id')!r} saw compacted tool results, not those recorded; see allow_compacted")


def _values(tree: Tree, valid: Sequence[Node], leaf_reward_fn: LeafReward, child_weight: Optional[float]) -> Dict[str, float]:
    """Values by node_id. ``child_weight`` None: a node with children is worth their mean, whatever it earned itself."""
    values: Dict[str, float] = {}
    below: Dict[str, List[float]] = {}
    for node in sorted(valid, key=lambda node: -node["depth"]):
        name = node["node_id"]
        children = below.get(name)
        mean = math.fsum(children) / len(children) if children else None
        if mean is not None and child_weight is None:
            value = mean
        else:
            value = float(leaf_reward_fn(node, tree_path(tree, name), tree))
            if not math.isfinite(value):
                raise ValueError(f"The reward of node {name!r} of tree {tree['tree_id']!r} is {value}")
            if mean is not None and child_weight is not None:
                value = (1 - child_weight) * value + child_weight * max(value, mean)
        values[name] = value
        if not _is_retest(node):
            below.setdefault(node["parent_node_id"], []).append(value)
    return values


def _is_retest(node: Node) -> bool:
    """Whether the node ran an inherited version again. Older traces lack the mark but show the parent's exp_id."""
    if node.get("is_retest"):
        return True
    return bool(node.get("exp_id")) and node.get("exp_id") == node.get("parent_exp_id") and node.get("marginal_gain") is None


def _net_gain(node: Node) -> Optional[float]:
    """The gain over the parent; 0 if it is not to be trusted, None without a score."""
    gain = node.get("marginal_gain")
    doubtful = node.get("regression_guard_triggered") or (node.get("segment") or {}).get("failure_tag") == FailureTag.UNCONFIRMED_NOISE.value
    return 0.0 if gain is not None and doubtful else gain


def _center(groups: Mapping[Any, Mapping[Tuple[str, str], float]], normalize_std: bool, eps: float) -> Dict[Tuple[str, str], float]:
    """Each number minus the mean of its group; 0 where all are practically equal."""
    result = {}
    for group in groups.values():
        numbers = list(group.values())
        mean, variance = math.fsum(numbers) / len(numbers), _variance(numbers)
        scale = math.sqrt(variance) + eps if normalize_std else 1.0
        result.update({key: 0.0 if variance <= eps else (number - mean) / scale for key, number in group.items()})
    return result


def _variance(numbers: Sequence[float]) -> float:
    if len(numbers) < 2:
        return 0.0
    mean = math.fsum(numbers) / len(numbers)
    return math.fsum((number - mean) ** 2 for number in numbers) / len(numbers)


def _clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))
