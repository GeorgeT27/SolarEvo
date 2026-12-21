"""Thin system prompt and the per-segment user prompt (diagnosis + lineage table)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from solarevo.tools import ExperimentNode, TrajectoryBudget
from solarevo.tools.protocol import diagnosis_sections

from .messages import compact_json

# Deliberately says nothing about <think> tags: reasoning markup is model-specific and
# is added by the serving stack or by the SFT exporter.
SYSTEM_PROMPT = """\
You are SolarEvo, an autonomous researcher improving a photovoltaic power forecasting model.

Goal: raise the weighted ODS/Nanwang 4-board score over baseline exp_0 within a limited trial budget.

Workflow for each trial:
1. Study the diagnosis (clear-sky vs cloudy-ramp error, horizon decay, periodicity) and the lineage table.
2. Read only the code you need with read_code.
3. State one mechanism-grounded hypothesis and implement it with apply_patch. Use action_type \
'Follow-up' for hyperparameter or local tuning and 'Composition' for module or MoE changes.
4. Run verify_and_run(mode='l1'). If it fails, repair the patch; repairs per trial are limited.
5. After L1 passes, run verify_and_run(mode='l2') to measure delta_gain. An L2 run costs one trial; so does running out of L1 repairs or rolling back after an L1 failure.
6. Use rollback_or_finish(mode='rollback') to branch from a better experiment, or mode='finish' to submit the best one.

Rules:
- Act through exactly one tool call per turn.
- Only files under forecast_backbones/exp_*/ are writable; pipelines and evaluation code are frozen.
- After every trial the conversation is reset. Only the lineage table carries over, so make each hypothesis self-explanatory.
- Do not repeat a hypothesis that the lineage table already shows as failed.
"""

NO_TOOL_CALL_NUDGE = (
    "Your last message contained no valid tool call. Continue by calling exactly one tool, "
    "or call rollback_or_finish(mode='finish') to submit."
)

LINEAGE_HEADER = "exp_id | parent | action_type | hypothesis_brief | L1 | delta_gain | tag"
_BRIEF_CHARS = 80


def render_lineage_row(node: ExperimentNode, parent_exp_id: Optional[str]) -> str:
    brief = " ".join(node.hypothesis.replace("|", "/").split())
    if len(brief) > _BRIEF_CHARS:
        brief = brief[: _BRIEF_CHARS - 3] + "..."
    l1 = "pass" if node.l1_passed else "fail" if node.failure_tag else "untested"
    gain = f"{node.delta_gain:+.4f}" if node.delta_gain is not None else "-"
    return " | ".join(
        [node.exp_id, parent_exp_id or "-", node.action_type, brief, l1, gain, node.failure_tag or "-"]
    )


def render_user_prompt(
    *,
    baseline_diagnosis: Optional[Dict[str, Any]],
    lineage_rows: List[str],
    current_exp_id: str,
    budget: TrajectoryBudget,
    restore_note: Optional[str] = None,
) -> str:
    parts = []
    if baseline_diagnosis:
        # Only the summary: the drill-down sections are several times larger and are read on demand.
        sections = diagnosis_sections(baseline_diagnosis)
        text = "Baseline diagnosis (exp_0):\n" + compact_json(sections["summary"])
        if len(sections) > 1:
            names = ", ".join(name for name in sections if name != "summary")
            text += f"\nMore detail with get_diagnosis(exp_id='exp_0', section=...): {names}."
        parts.append(text)
    parts.append("Lineage table:\n" + "\n".join([LINEAGE_HEADER, *lineage_rows]))
    parts.append(
        f"Workspace is at {current_exp_id}. Trials remaining: {budget.remaining_trials}/{budget.max_trials}."
    )
    if restore_note:
        parts.append(restore_note)
    if budget.remaining_trials == 0:
        parts.append("The trial budget is used up. Call rollback_or_finish(mode='finish') with the best exp_id now.")
    return "\n\n".join(parts)
