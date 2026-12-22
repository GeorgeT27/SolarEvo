"""Episode totals for the reward of Phase 4 (doc/02, section 3.2). Recorded only; nothing here is a reward."""

from __future__ import annotations

from typing import Any, Dict

from .context import ToolContext


def reward_telemetry(ctx: ToolContext) -> Dict[str, Any]:
    """Where the gain of the best effective experiment came from, and what the episode spent.

    The gain is split along the path from exp_0 to that experiment: each scored version adds its gain over the
    nearest scored ancestor to ``delta_arch`` or ``delta_hpo``, by its ``trial_kind``. So an architecture built
    on a tuned version does not get credit for the tuning. The two add up to the experiment's ``delta_gain``;
    both are 0 if no gain was beyond the noise and, where confirmation is on, confirmed.
    """
    parts = {"arch": 0.0, "hpo": 0.0}
    node = ctx.lineage[ctx.best_exp_id()]
    while node.parent_exp_id is not None:
        ancestor = ctx.lineage[node.parent_exp_id]
        while ancestor.parent_exp_id is not None and ancestor.delta_gain is None:
            ancestor = ctx.lineage[ancestor.parent_exp_id]
        base = (ancestor.delta_gain or 0.0) if ancestor.parent_exp_id is not None else 0.0
        parts[node.trial_kind] += (node.delta_gain or 0.0) - base
        node = ancestor
    return {
        "delta_arch": round(parts["arch"], 6),
        "delta_hpo": round(parts["hpo"], 6),
        "n_l2_runs": ctx.n_l2_runs,
        "n_hpo_runs": ctx.n_hpo_runs,
        "hpo_trials_total": ctx.hpo_trials_total,
    }
