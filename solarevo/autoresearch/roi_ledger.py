"""Trials of an episode, what each one gained on top of the version it was built on, and per region.

``delta_gain`` compares with ``exp_0``. After one good trial every later one inherits its gain, so only the
marginal gain, against the nearest scored ancestor, shows whether a region is exhausted.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

from solarevo.tools import ToolContext
from solarevo.tools.protocol import Region, diagnosis_sections

BOARD_REGRESSION = -0.01  # relative; the same limit as the L2 regression guard


@dataclass(frozen=True)
class Noise:
    """Changes smaller than this happen by chance. Measured by ``noise.estimate_noise``; these are the minimums."""

    gain: float = 0.002  # weighted relative gain, the unit of delta_gain
    clear_sky: float = 0.2  # nRMSE, % of capacity
    cloudy_ramp: float = 0.2

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


class Status(str, Enum):
    UNEXPLORED = "unexplored"
    ACTIVE = "active"
    SATURATED = "saturated"
    FAILED = "failed"


@dataclass(frozen=True)
class Trial:
    exp_id: str
    base_exp_id: str  # nearest scored ancestor
    regions: Tuple[Region, ...]
    marginal_gain: Optional[float]  # None: never scored
    slices: Mapping[str, float] = field(default_factory=dict)  # change of nRMSE, negative is better
    conflict: Optional[str] = None
    failure: Optional[str] = None
    kind: str = "arch"  # ExperimentNode.trial_kind


@dataclass(frozen=True)
class RegionRecord:
    attempts: int
    best_gain: Optional[float]
    last_gain: Optional[float]
    status: Status


class Segment(Protocol):
    """The part of ``runtime.env.FoldedSegment`` used here."""

    exp_id: Optional[str]
    fold_reason: str
    failure_tag: Optional[str]


def collect_trials(ctx: ToolContext, segments: Sequence[Segment], noise: Noise) -> List[Trial]:
    """One entry per trial that was paid for, oldest first. All patches of a trial, repairs included, count once."""
    trials: Dict[str, Trial] = {}
    for segment in segments:
        abandoned = segment.fold_reason == "rollback" and not segment.failure_tag
        if segment.exp_id is None or abandoned or segment.exp_id in trials:
            continue
        node = ctx.lineage[segment.exp_id]
        patches = [node]
        while (parent := ctx.lineage[patches[-1].parent_exp_id or "exp_0"]).parent_exp_id and parent.delta_gain is None:
            patches.append(parent)
        # Tuning says nothing about whether changing a region's code pays off, so it counts for none.
        regions = tuple(dict.fromkeys(Region(patch.target_region) for patch in patches if patch.target_region and patch.trial_kind != "hpo"))
        if node.delta_gain is None:
            trials[node.exp_id] = Trial(node.exp_id, parent.exp_id, regions, None,
                                        failure=segment.failure_tag or node.failure_tag, kind=node.trial_kind)
            continue
        slices = _slice_changes(ctx, node.exp_id, parent.exp_id)
        trials[node.exp_id] = Trial(
            exp_id=node.exp_id,
            base_exp_id=parent.exp_id,
            regions=regions,
            marginal_gain=node.delta_gain - (parent.delta_gain or 0.0),
            slices=slices,
            conflict=_conflict(slices, _board_gains(ctx, node.exp_id, parent.exp_id), noise),
            kind=node.trial_kind,
        )
    return list(trials.values())


def build_ledger(trials: Sequence[Trial], significance_delta: float) -> Dict[Region, RegionRecord]:
    return {region: _record([trial for trial in trials if region in trial.regions], significance_delta) for region in Region}


def _record(trials: Sequence[Trial], delta: float) -> RegionRecord:
    gains = [trial.marginal_gain for trial in trials if trial.marginal_gain is not None]
    if not trials:
        return RegionRecord(0, None, None, Status.UNEXPLORED)
    if not gains:
        return RegionRecord(len(trials), None, None, Status.FAILED)
    flat = 0
    while flat < len(gains) and abs(gains[-1 - flat]) <= delta:
        flat += 1
    if flat >= 2 or (flat == 1 and max(gains) > delta):  # one flat first try proves little
        status = Status.SATURATED
    elif max(gains) < -delta:
        status = Status.FAILED
    else:
        status = Status.ACTIVE
    return RegionRecord(len(trials), max(gains), gains[-1], status)


def render_ledger(ledger: Mapping[Region, RegionRecord], significance_delta: float) -> str:
    lines = [f"Region ledger (gain over the version built on; within ±{significance_delta:.4f} is noise):"]
    for region, record in ledger.items():
        if record.attempts:
            tries = f"{record.attempts} {'try' if record.attempts == 1 else 'tries'}"
            gains = "" if record.best_gain is None else f"best {record.best_gain:+.4f}, last {record.last_gain:+.4f}, "
            lines.append(f"{region.value}: {tries}, {gains}{record.status.value}")
    unexplored = [region.value for region, record in ledger.items() if record.status is Status.UNEXPLORED]
    if unexplored:
        lines.append(f"{Status.UNEXPLORED.value}: {', '.join(unexplored)}")
    return "\n".join(lines)


def render_hpo(ctx: ToolContext) -> str:
    """Which versions were tuned and which good ones could still be; "" where tuning is not offered."""
    if not ctx.allow_hpo or ctx.hpo_tuner is None:
        return ""
    done = [node.exp_id for node in ctx.lineage.values() if node.hpo_done and node.trial_kind != "hpo"]
    strong = [node for node in ctx.lineage.values() if ctx.is_effective(node) and not node.hpo_done]
    strong.sort(key=lambda node: -(node.delta_gain or 0.0))
    offers = ", ".join(f"{node.exp_id} {node.delta_gain:+.4f}" for node in strong[:3])
    return f"HPO ledger (l2_hpo, once per version): tuned {', '.join(done) or 'none'}; untuned with a clear gain {offers or 'none'}."


def render_slices(slices: Mapping[str, float]) -> Optional[str]:
    return ",".join(f"{name}:{change:+.2f}" for name, change in slices.items()) or None


# -- one trial against its base --------------------------------------------------------------------


def _summary(ctx: ToolContext, exp_id: str) -> Mapping[str, Any]:
    return diagnosis_sections(ctx.diagnoses.get(exp_id, {}))["summary"]


def _slice_changes(ctx: ToolContext, exp_id: str, base: str) -> Dict[str, float]:
    changes = {}
    for name, regime in (("clear", "clear_sky"), ("ramp", "cloudy_ramp")):
        try:
            now, before = (_summary(ctx, which)["regime_breakdown"][regime]["nrmse_pct"] for which in (exp_id, base))
            changes[name] = round(now - before, 2) + 0.0
        except (KeyError, TypeError):  # no diagnosis, or one of another format
            continue
    return changes


def _board_gains(ctx: ToolContext, exp_id: str, base: str) -> Dict[str, float]:
    now = ctx.lineage[exp_id].l2_metrics or {}
    before = ctx.lineage[base].l2_metrics or _summary(ctx, base).get("scores") or {}
    return {board: score / before[board] - 1 for board, score in now.items() if score is not None and before.get(board)}


def _conflict(slices: Mapping[str, float], boards: Mapping[str, float], noise: Noise) -> Optional[str]:
    """A trade: one part of the score clearly better, another clearly worse. All worse is only a bad idea."""
    limits = {"clear": noise.clear_sky, "ramp": noise.cloudy_ramp}
    better = [name for name in slices if slices[name] < -limits[name]]
    worse = [name for name in slices if slices[name] > limits[name]]
    if better and worse:
        return f"nRMSE {better[0]} {slices[better[0]]:+.2f} but {worse[0]} {slices[worse[0]]:+.2f}"
    if boards:
        best, worst = max(boards, key=boards.__getitem__), min(boards, key=boards.__getitem__)
        if boards[best] > noise.gain and boards[worst] < min(BOARD_REGRESSION, -noise.gain):
            return f"{best} {boards[best]:+.1%} but {worst} {boards[worst]:+.1%}"
    return None
