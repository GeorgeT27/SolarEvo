"""One line of ``tree_trace.jsonl``: a whole tree. Absent values are left out, never null."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from solarevo.runtime.messages import drop_nulls

TREE_SCHEMA_VERSION = "solarevo-tree/1"
ROOT_ID = "root"


@dataclass
class TreeNode:
    """One branch: one trial on top of ``parent_exp_id``. Siblings number their experiments alike, so an
    ``exp_id`` means something only together with the node."""

    node_id: str
    parent_node_id: str
    depth: int  # from 1
    parent_exp_id: str
    prompt_sha256: Optional[str] = None  # None: the branch could not be created
    exp_id: Optional[str] = None
    l1_passed: Optional[bool] = None
    delta_gain: Optional[float] = None  # over exp_0
    marginal_gain: Optional[float] = None  # over parent_exp_id
    target_region: Optional[str] = None
    slice_effect: Optional[str] = None
    regression_guard_triggered: bool = False
    selected_for_expand: bool = False
    is_retest: bool = False  # ran a version it inherited instead of a new one; says nothing about the parent
    error: Optional[str] = None
    segment: Optional[Dict[str, Any]] = None  # as in solarevo-trace/1

    def to_dict(self) -> Dict[str, Any]:
        record = {
            "node_id": self.node_id,
            "parent_node_id": self.parent_node_id,
            "depth": self.depth,
            "sibling_group_id": f"{self.parent_node_id}:d{self.depth}",
            "prompt_sha256": self.prompt_sha256,
            "parent_exp_id": self.parent_exp_id,
            "exp_id": self.exp_id,
            "l1_passed": self.l1_passed,
            "delta_gain": self.delta_gain,
            "marginal_gain": self.marginal_gain,
            "target_region": self.target_region,
            "slice_effect": self.slice_effect,
            "regression_guard_triggered": self.regression_guard_triggered or None,
            "selected_for_expand": self.selected_for_expand or None,
            "is_retest": self.is_retest or None,
            "error": self.error,
            "segment": self.segment,
        }
        return dict(drop_nulls(record))


@dataclass
class TreeRecord:
    tools_schema_version: str
    tree_id: str
    mode: str
    base_model: str
    station_id: str
    split_group: str
    model: str
    policy: str
    prompt_version: str
    significance_delta: float
    max_depth: int
    best_node_id: str
    best_exp_id: str
    best_delta_gain: float
    total_l2_runs: int
    total_hpo_runs: int
    branch_factor: Optional[int] = None  # rollout_tree
    beam_width: Optional[int] = None
    candidate_patches: Optional[int] = None  # inference_funnel
    eval_top_k: Optional[int] = None
    compact_tool_history: Optional[bool] = None  # True: the model saw shortened tool results, not those in the segments
    nodes: List[TreeNode] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        values = {name: value for name, value in vars(self).items() if name != "nodes"}
        record = {"trace_schema_version": TREE_SCHEMA_VERSION, **values, "root_node_id": ROOT_ID}
        return {**drop_nulls(record), "nodes": [node.to_dict() for node in self.nodes]}
