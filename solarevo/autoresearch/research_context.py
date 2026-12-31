"""Builds the notes in front of each trial. Pass an instance to ``SolarEvoEnv(context_provider=...)``."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

from solarevo.runtime.external_hints import ExternalHints
from solarevo.runtime.prompts import PromptContext
from solarevo.tools import ExperimentNode, ToolContext
from solarevo.tools.protocol import diagnosis_sections

from .attribution import Finding, attribute, render_findings, undertrained_note
from .reflection import contrast
from .regions import Symptom, infer_region
from .roi_ledger import Noise, Segment, Status, Trial, build_ledger, collect_trials, render_hpo, render_ledger, render_slices


class HintSource(Protocol):
    """Finds reference material for symptoms, or returns None if it has nothing new to offer.

    Two optional extras, found by duck typing: a source with ``accepts_context = True`` gets a third
    argument, ``context=`` (see ``hint_context``), and one with a ``settle(credits)`` method is told after the
    episode what each item of its hints was worth (see ``settle``).
    """

    def reset(self) -> None: ...

    def request(self, trigger: str, symptoms: Sequence[Symptom]) -> Optional[ExternalHints]: ...


@dataclass(frozen=True)
class HintCredit:
    """One hint item's share of the marginal gain of a trial whose prompt showed it."""

    paper_id: str  # the item's id
    delta_gain: float  # 0.0 if the trial's change was within the noise
    symptoms: Tuple[str, ...] = ()  # the symptoms the hints were asked for
    exp_id: str = ""
    region: str = ""
    patch_summary: str = ""  # the hypothesis of a trial that gained


@dataclass(frozen=True)
class ContextModules:
    """Which blocks the prompt of a trial has."""

    include_error_ceiling: bool = True  # how much error could be removed at most, by symptom
    include_region_prior: bool = True  # adds to it the part of the model where a fix usually sits
    include_roi_ledger: bool = True  # gains by region, with the region columns of the lineage table and advice for the last trial
    include_sibling_contrast: bool = True  # the best and the worst trial on the same version, and opposite effects by regime
    include_hpo_ledger: bool = True
    passive_hints: bool = True  # papers chosen by symptom, without being asked for

    @classmethod
    def for_policy(cls, policy: str) -> "ContextModules":
        if policy == "base":
            return cls(False, False, False, False, False)
        if policy == "open":  # facts only: no block that names a part of the model
            return cls(include_region_prior=False, include_roi_ledger=False, passive_hints=False)
        return cls()


class ResearchContext:
    """Serves one episode at a time; an episode without finished segments starts it afresh.

    Args:
        probe: Result of the sensitivity probe of ``exp_0``.
        hints: Consulted at the start and after a conflict, a saturated region or a loss. Its last answer
            stays in the prompt until there is a new one, because every trial starts with an empty context.
        notes: False leaves out everything but the hints.
        modules: Which blocks to show; default: all of them.
    """

    def __init__(
        self, *, noise: Noise = Noise(), probe: Optional[Mapping[str, Any]] = None, hints: Optional[HintSource] = None, notes: bool = True,
        modules: ContextModules = ContextModules()
    ) -> None:
        self._noise, self._probe, self._source, self._notes = noise, probe, hints if modules.passive_hints else None, notes
        self._modules = modules
        self._start()

    def _start(self) -> None:
        self._trials_seen = 0
        self._trigger: Optional[str] = "start"
        self._hints: Optional[ExternalHints] = None
        if self._source is not None:
            self._source.reset()

    def clone(self) -> "ResearchContext":
        """A copy that goes its own way: which hints one path of a tree was shown must not depend on the others.

        Lists, sets and dicts of the hint source are copied; what else it holds, like its knowledge base, is shared.
        """
        clone, source = copy.copy(self), copy.copy(self._source)
        for name, value in list(getattr(source, "__dict__", {}).items()):
            if isinstance(value, (list, set, dict)):
                setattr(source, name, copy.copy(value))
        clone._source = source
        return clone

    def __call__(self, ctx: ToolContext, segments: Sequence[Segment]) -> PromptContext:
        if not segments:
            self._start()
        for node in ctx.lineage.values():
            if node.parent_exp_id and node.target_region is None and node.trial_kind != "hpo":
                node.target_region = _classify(ctx, node)
        trials = collect_trials(ctx, segments, self._noise)
        for trial in trials:
            ctx.lineage[trial.exp_id].slice_effect = render_slices(trial.slices)
        findings = attribute(diagnosis_sections(ctx.diagnoses.get(ctx.current_exp_id, {}))["summary"], probe=self._probe)
        self._update_hints(ctx, trials, findings)
        notes = self._render(ctx, trials, findings) if self._notes else []
        return PromptContext(notes=notes, external_hints=self._hints, extended_lineage=self._notes and self._modules.include_roi_ledger)

    def _render(self, ctx: ToolContext, trials: List[Trial], findings: List[Finding]) -> List[str]:
        show, notes = self._modules, []
        if show.include_error_ceiling:
            notes += [undertrained_note(self._probe), render_findings(ctx.current_exp_id, findings, regions=show.include_region_prior)]
        if show.include_roi_ledger:
            notes.append(render_ledger(build_ledger(trials, self._noise.gain), self._noise.gain))
        if show.include_hpo_ledger:
            notes.append(render_hpo(ctx))
        if show.include_sibling_contrast:
            conflicts = [trial for trial in trials if trial.conflict]
            if conflicts:
                last = conflicts[-1]
                notes.append(f"structural_conflict ({last.exp_id} vs {last.base_exp_id}): {last.conflict}.")
            notes.append(contrast(trials, regions=show.include_roi_ledger))
        if ctx.insights:
            notes.append("\n".join(["Latest insights noted on this branch:", *(f"- {entry['lesson']} ({entry['exp_id']})" for entry in ctx.insights[-2:])]))
        if show.include_roi_ledger and ctx.budget().remaining_trials == 1:
            best = ctx.best_exp_id()
            notes.append("This is the last trial, and nothing beats exp_0 yet. Use it for a low-risk change, preferably in an unexplored "
                         "region; do not finish without it." if best == "exp_0" else
                         f"This is the last trial. Refine {best} slightly, or finish with it.")
        return [note for note in notes if note]

    def _update_hints(self, ctx: ToolContext, trials: List[Trial], findings: List[Finding]) -> None:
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
        if getattr(self._source, "accepts_context", False) is True:
            found = self._source.request(self._trigger, symptoms, context=self.hint_context(ctx, trials))  # type: ignore[call-arg]
        else:
            found = self._source.request(self._trigger, symptoms)
        if found is not None:
            self._hints = found
            self._trigger = None  # until then keep asking: after a loss the agent first has to roll back

    def hint_context(self, ctx: ToolContext, trials: Sequence[Trial]) -> Dict[str, Any]:
        """What a source that asks for it gets: the trials so far and the hypotheses that did not pay off."""
        rows = [
            {"exp_id": trial.exp_id, "regions": [region.value for region in trial.regions], "marginal_gain": trial.marginal_gain,
             "failure": trial.failure, "hypothesis": ctx.lineage[trial.exp_id].hypothesis}
            for trial in trials
        ]
        failed = [row["hypothesis"] for row in rows if row["marginal_gain"] is None or row["marginal_gain"] < -self._noise.gain]
        return {"current_exp_id": ctx.current_exp_id, "trials": rows, "failed_hypotheses": [text for text in failed if text]}

    def settle(self, ctx: ToolContext, segments: Sequence[Segment]) -> int:
        """After the episode: give a source with ``settle`` the credits of its hints; returns what it reports."""
        settle = getattr(self._source, "settle", None)
        if not callable(settle):
            return 0
        return int(settle(hint_credits(ctx, segments, self._noise)) or 0)

    def _reason(self, trials: List[Trial]) -> Optional[str]:
        last = trials[-1]
        if last.kind == "hpo":
            return None  # papers are about changes of the model
        if last.conflict:
            return "structural_conflict"
        ledger = build_ledger(trials, self._noise.gain)
        if any(ledger[region].status is Status.SATURATED for region in last.regions):
            return "saturated"
        if last.marginal_gain is None or last.marginal_gain < -self._noise.gain:
            return "setback"
        return None


def hint_credits(ctx: ToolContext, segments: Sequence[Segment], noise: Noise) -> List[HintCredit]:
    """Each scored trial's marginal gain, split evenly among the hint items its prompt showed.

    A change within the noise counts as 0, so a paper that is shown often and never helps sinks towards no
    effect; losses count with their sign. Trials that were never scored (L1 failures) give nothing: they say
    more about the patch than about the idea.
    """
    shown: Dict[str, Mapping[str, Any]] = {}
    for segment in segments:
        meta = getattr(segment, "external_hints_meta", None)
        if segment.exp_id and meta and segment.exp_id not in shown:
            shown[segment.exp_id] = meta
    credits = []
    for trial in collect_trials(ctx, segments, noise):
        meta = shown.get(trial.exp_id)
        items = [item for item in (meta or {}).get("items", []) if item.get("id")]
        if trial.marginal_gain is None or not items or trial.kind == "hpo":
            continue
        gain = trial.marginal_gain if abs(trial.marginal_gain) > noise.gain else 0.0
        summary = " ".join(ctx.lineage[trial.exp_id].hypothesis.split())[:300] if gain > 0 else ""
        region = trial.regions[0].value if trial.regions else ""
        credits += [HintCredit(str(item["id"]), gain / len(items), tuple(meta.get("symptoms", ())), trial.exp_id, region, summary)  # type: ignore[union-attr]
                    for item in items]
    return credits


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
