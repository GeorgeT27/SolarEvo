"""One contrast between a good and a bad trial, in the manner of ReEvo but computed instead of generated."""

from __future__ import annotations

from typing import Dict, List, Sequence

from .roi_ledger import Trial, render_slices


def contrast(trials: Sequence[Trial], *, regions: bool = True) -> str:
    """At most two lines; "" if nothing can be compared.

    Only trials built on the same version are compared: otherwise the difference is not due to the change.
    Of several such groups the latest is shown.
    """
    groups: Dict[str, List[Trial]] = {}
    for trial in trials:
        groups.setdefault(trial.base_exp_id, []).append(trial)
    for trial in reversed(trials):
        siblings = groups[trial.base_exp_id]
        scored = [sibling for sibling in siblings if sibling.marginal_gain is not None]
        if len(siblings) < 2 or not scored:
            continue
        best = max(scored, key=lambda sibling: sibling.marginal_gain)
        rest = [sibling for sibling in siblings if sibling is not best]
        worst = min(rest, key=lambda sibling: float("-inf") if sibling.marginal_gain is None else sibling.marginal_gain)
        return f"Contrast of trials built on {trial.base_exp_id}: {_describe(best, regions)}; {_describe(worst, regions)}."
    return ""


def _describe(trial: Trial, regions: bool) -> str:
    name = trial.exp_id if not regions else f"{'+'.join(region.value for region in trial.regions) or ('HPO' if trial.kind == 'hpo' else 'unlabelled')} ({trial.exp_id})"
    if trial.marginal_gain is None:
        return f"{name} failed: {trial.failure or 'no score'}"
    slices = render_slices(trial.slices)
    return f"{name} {trial.marginal_gain:+.4f}" + (f" [{slices}]" if slices else "")
