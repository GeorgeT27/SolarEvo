"""Builds the notes in front of each trial. Pass an instance to ``SolarEvoEnv(context_provider=...)``."""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Mapping, Optional, Protocol, Sequence

from solarevo.runtime.external_hints import ExternalHints
from solarevo.runtime.prompts import PromptContext
from solarevo.tools import ExperimentNode, ToolContext
from solarevo.tools.protocol import diagnosis_sections

from .attribution import Finding, attribute, render_findings
from .reflection import contrast
from .regions import Symptom, infer_region
from .roi_ledger import Noise, Segment, Status, Trial, build_ledger, collect_trials, render_ledger, render_slices


class HintSource(Protocol):
    """Finds reference material for symptoms, or returns None if it has nothing new to offer."""

    def reset(self) -> None: ...

    def request(self, trigger: str, symptoms: Sequence[Symptom]) -> Optional[ExternalHints]: ...


class ResearchContext:
    """Serves one episode at a time; an episode without finished segments starts it afresh.

    Args:
        probe: Result of the sensitivity probe of ``exp_0``.
        hints: Consulted at the start and after a conflict, a saturated region or a loss. Its last answer
            stays in the prompt until there is a new one, because every trial starts with an empty context.
        notes: False leaves out everything but the hints.
    """

    def __init__(
        self, *, noise: Noise = Noise(), probe: Optional[Mapping[str, Any]] = None, hints: Optional[HintSource] = None, notes: bool = True
    ) -> None:
        self._noise, self._probe, self._source, self._notes = noise, probe, hints, notes
        self._start()

    def _start(self) -> None:
        self._trials_seen = 0
        self._trigger: Optional[str] = "start"
        self._hints: Optional[ExternalHints] = None
        if self._source is not None:
            self._source.reset()

    def __call__(self, ctx: ToolContext, segments: Sequence[Segment]) -> PromptContext:
        if not segments:
            self._start()
        for node in ctx.lineage.values():
            if node.parent_exp_id and node.target_region is None:
                node.target_region = _classify(ctx, node)
        trials = collect_trials(ctx, segments, self._noise)
        for trial in trials:
            ctx.lineage[trial.exp_id].slice_effect = render_slices(trial.slices)
        findings = attribute(diagnosis_sections(ctx.diagnoses.get(ctx.current_exp_id, {}))["summary"], probe=self._probe)
        self._update_hints(trials, findings)
        notes = self._render(ctx, trials, findings) if self._notes else []
        return PromptContext(notes=notes, external_hints=self._hints, extended_lineage=self._notes)

    def _render(self, ctx: ToolContext, trials: List[Trial], findings: List[Finding]) -> List[str]:
        notes = [render_findings(ctx.current_exp_id, findings), render_ledger(build_ledger(trials, self._noise.gain), self._noise.gain)]
        conflicts = [trial for trial in trials if trial.conflict]
        if conflicts:
            last = conflicts[-1]
            notes.append(f"structural_conflict ({last.exp_id} vs {last.base_exp_id}): {last.conflict}.")
        notes.append(contrast(trials))
        if ctx.budget().remaining_trials == 1:
            notes.append("This is the last trial.")
        return [note for note in notes if note]

    def _update_hints(self, trials: List[Trial], findings: List[Finding]) -> None:
        if self._source is None:
            return
        if len(trials) > self._trials_seen:
            self._trials_seen = len(trials)
            self._trigger = self._reason(trials) or None
        if self._trigger is None:
            return
        symptoms = [finding.symptom for finding in findings]
        if self._trigger == "structural_conflict":
            symptoms.insert(0, Symptom.REGIME_CONFLICT)
        found = self._source.request(self._trigger, symptoms)
        if found is not None:
            self._hints = found
            self._trigger = None  # until then keep asking: after a loss the agent first has to roll back

    def _reason(self, trials: List[Trial]) -> Optional[str]:
        last = trials[-1]
        if last.conflict:
            return "structural_conflict"
        ledger = build_ledger(trials, self._noise.gain)
        if any(ledger[region].status is Status.SATURATED for region in last.regions):
            return "saturated"
        if last.marginal_gain is None or last.marginal_gain < -self._noise.gain:
            return "setback"
        return None


def _classify(ctx: ToolContext, node: ExperimentNode) -> str:
    """The label of an unlabelled patch, from the snapshots before and after it."""
    path = node.changed_files[0] if node.changed_files else ""
    before, after = (_read(ctx.lineage[exp_id].snapshot_dir, path) for exp_id in (node.parent_exp_id, node.exp_id))
    return infer_region(path, before, after, node.action_type, node.hypothesis).value


def _read(snapshot: Optional[str], path: str) -> str:
    try:
        return Path(snapshot or "", path).read_text(encoding="utf-8") if snapshot and path else ""
    except (OSError, UnicodeDecodeError):  # a new file has no version before the patch
        return ""
