"""Thin system prompt and the per-segment user prompt (diagnosis + lineage table)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from solarevo.tools import ExperimentNode, TrajectoryBudget
from solarevo.tools.common import describe_files
from solarevo.tools.context import CORE_FILES
from solarevo.tools.protocol import diagnosis_sections

from .external_hints import ExternalHints, neutralize_markers, wrap_block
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
- Only files in the model directory given in the user message are writable; pipelines and evaluation code are frozen.
- After every trial the conversation is reset. Only the lineage table carries over, so make each hypothesis self-explanatory.
- Do not repeat a hypothesis that the lineage table already shows as failed.
"""

NO_TOOL_CALL_NUDGE = "Your last message contained no valid tool call. Continue by calling exactly one tool."
BUDGET_USED_UP = "The trial budget is used up. Call rollback_or_finish(mode='finish') with the best exp_id now."

LINEAGE_HEADER = "exp_id | parent | action_type | hypothesis_brief | L1 | delta_gain | tag"
EXTENDED_LINEAGE_HEADER = "exp_id | parent | action_type | region | hypothesis_brief | L1 | delta_gain | slice_effect | tag"
_BRIEF_CHARS = 80


def with_tool_hints(system_prompt: str, hints: Sequence[str]) -> str:
    """The system prompt with one line for each optional tool that is offered (``tools.registry.prompt_hints``)."""
    return system_prompt if not hints else "\n".join([system_prompt.rstrip(), "", "Optional tools:", *(f"- {hint}" for hint in hints), ""])


@dataclass(frozen=True)
class PromptContext:
    """What a context provider adds to the user prompt of the next segment."""

    notes: Sequence[str] = ()  # stays in the training data
    external_hints: Optional[ExternalHints] = None  # is removed from it
    extended_lineage: bool = False  # adds the columns region and slice_effect


def render_lineage_row(node: ExperimentNode, parent_exp_id: Optional[str], *, extended: bool = False) -> str:
    brief = " ".join(node.hypothesis.replace("|", "/").split())
    if len(brief) > _BRIEF_CHARS:
        brief = brief[: _BRIEF_CHARS - 3] + "..."
    l1 = "pass" if node.l1_passed else "fail" if node.failure_tag else "untested"
    gain = f"{node.delta_gain:+.4f}" if node.delta_gain is not None else "-"
    if node.confirmed_multi_seed is not None and node.seed_scores:
        gain += f" ({len(node.seed_scores)} seed{'s' * (len(node.seed_scores) > 1)})"
    action = "HPO" if node.trial_kind == "hpo" else node.action_type
    tags = [node.failure_tag] if node.failure_tag else []
    if node.hpo_done and node.trial_kind != "hpo":
        tags.append("hpo_done")
    cells = [node.exp_id, parent_exp_id or "-", action, brief, l1, gain, ",".join(tags) or "-"]
    if extended:
        cells.insert(6, node.slice_effect or "-")
        cells.insert(3, node.target_region or "-")
    return " | ".join(cells)


def render_user_prompt(
    *,
    baseline_diagnosis: Optional[Dict[str, Any]],
    lineage_rows: List[str],
    current_exp_id: str,
    budget: TrajectoryBudget,
    restore_note: Optional[str] = None,
    context: PromptContext = PromptContext(),
    model_dir: Optional[str] = None,
    files: Sequence[Tuple[str, int]] = (),
    code_outline: str = "",
) -> str:
    parts = []
    if baseline_diagnosis:
        # Only the summary: the drill-down sections are several times larger and are read on demand.
        sections = diagnosis_sections(baseline_diagnosis)
        # The training log is left out, too: it is on request like that of every other version, and prompts stay as they were.
        summary = {name: value for name, value in sections["summary"].items() if name != "training_log_summary"}
        text = "Baseline diagnosis (exp_0):\n" + compact_json(summary)
        if len(sections) > 1:
            names = ", ".join(name for name in sections if name != "summary")
            text += f"\nMore detail with get_diagnosis(exp_id='exp_0', section=...): {names}."
        parts.append(text)
    title, header = "Lineage table:", LINEAGE_HEADER
    if context.extended_lineage:
        title, header = "Lineage table (slice_effect = ΔnRMSE%, negative is better):", EXTENDED_LINEAGE_HEADER
    parts.append("\n".join([title, header, *lineage_rows]))
    parts.extend(context.notes)
    if model_dir:
        listing = "\n".join(f"- {line}" for line in describe_files(files))
        core = " and ".join(path for path, _ in files if path.removeprefix(model_dir) in CORE_FILES)
        reads = f"L1 and L2 training starts from {core}; any other file matters only if the code there uses it.\n" if core else ""
        parts.append(f"Model directory, the only writable one: {model_dir}\n{reads}Its files; use these paths as they are:\n{listing}")
    if code_outline:
        parts.append(code_outline)
    parts = [neutralize_markers(part) for part in parts]
    if context.external_hints:
        parts.append(wrap_block(context.external_hints.text))
    parts.append(
        f"Current code version: {current_exp_id} (an experiment ID, not a directory). Trials remaining: {budget.remaining_trials}/{budget.max_trials}."
    )
    if restore_note:
        parts.append(neutralize_markers(restore_note))
    if budget.remaining_trials == 0:
        parts.append(BUDGET_USED_UP)
    return "\n\n".join(parts)
