"""Structured tool response protocol, failure taxonomy, and action enums.

Designed for 100% compatibility with OpenAI Chat Completions tool-calling
and veRL / ReSum-GRPO multi-turn trajectory recording.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, Mapping, Optional


class ActionType(str, Enum):
    """AgentX-Model four atomic research action types."""

    DIAGNOSE = "Diagnose"
    REPRODUCE = "Reproduce"
    FOLLOW_UP = "Follow-up"
    COMPOSITION = "Composition"


class FailureTag(str, Enum):
    """Deterministic step-level failure attribution tags for SGPO & GRPO."""

    FORMAT_ERR = "FORMAT_ERR"
    L1_SYNTAX_SHAPE = "L1_SYNTAX_SHAPE"
    L1_NAN_BUDGET = "L1_NAN_BUDGET"
    HYPOTHESIS_MISMATCH = "HYPOTHESIS_MISMATCH"
    NO_SIGNIFICANT_GAIN = "NO_SIGNIFICANT_GAIN"
    UNCONFIRMED_NOISE = "UNCONFIRMED_NOISE"  # a gain with one seed that did not hold with more
    BOARD_REGRESSION = "BOARD_REGRESSION"  # a gain that is not accepted because one board got worse
    BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"


class Region(str, Enum):
    """Parts of a forecasting model that a patch can target."""

    NORM_EMBED = "norm_embed"
    BACKBONE_BLOCK = "backbone_block"
    COVARIATE_FUSION = "covariate_fusion"
    LOSS_HEAD = "loss_head"
    MACRO_TOPOLOGY = "macro_topology"
    REGULARIZATION_CAPACITY = "regularization_capacity"


# Sections of a two-layer diagnosis (solarevo/diagnose/pv_diagnose.py). The first one is the default.
DIAGNOSIS_SECTIONS = ("summary", "hourly", "stations", "worst_cases", "compare")


def diagnosis_sections(diagnosis: Mapping[str, Any]) -> Mapping[str, Any]:
    """The sections a stored diagnosis offers, by name.

    A dictionary that is not a two-layer diagnosis (hand-written or from an older run) is its own summary.
    """
    if isinstance(diagnosis.get("summary"), dict) and set(diagnosis) <= set(DIAGNOSIS_SECTIONS):
        return diagnosis
    return {"summary": diagnosis}


@dataclass
class TrajectoryBudget:
    """Remaining budget snapshot attached to every tool observation."""

    max_trials: int
    used_trials: int
    remaining_trials: int
    l1_retries_used: int
    max_l1_retries: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ToolResponse:
    """Uniform structured envelope returned by all 5 atomic tools.

    Never emits redundant null keys in serialized payloads.
    """

    ok: bool
    result: Optional[Dict[str, Any]] = None
    error: Optional[Dict[str, Any]] = None
    failure_tag: Optional[str] = None
    trajectory_budget: Optional[TrajectoryBudget] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"ok": self.ok}
        if self.result is not None:
            payload["result"] = self.result
        if self.error is not None:
            payload["error"] = self.error
        if self.failure_tag is not None:
            payload["failure_tag"] = self.failure_tag
        if self.trajectory_budget is not None:
            payload["trajectory_budget"] = self.trajectory_budget.to_dict()
        if self.meta:
            payload["meta"] = self.meta
        return payload


def truncate_traceback(text: str, max_lines: int = 30, max_chars: int = 2400) -> str:
    """Keep only the tail of long tracebacks to prevent context bloat."""
    if not text:
        return ""
    lines = text.splitlines()
    if len(lines) > max_lines:
        lines = ["... [traceback truncated] ..."] + lines[-max_lines:]
    joined = "\n".join(lines)
    if len(joined) > max_chars:
        joined = "... [truncated] ...\n" + joined[-max_chars:]
    return joined
