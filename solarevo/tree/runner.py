"""Grow one tree of experiments. Every branch is a fork of its parent's environment that ends after one trial.

``rollout_tree`` runs all branches of a level to their end. ``inference_funnel`` stops them right before their
L2 run and lets only the most promising ones go on. Everything that needs a GPU, a network or a trained model is
reached through ``episode.Components``, as in ``run_episode``.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import sys
import threading
import uuid
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from solarevo.autoresearch.research_context import ResearchContext
from solarevo.autoresearch.roi_ledger import Noise
from solarevo.episode import Components, EpisodeCancelled, _baseline, _CancellableClient, _diagnosis_module, _GpuPool
from solarevo.runtime import SolarEvoEnv, TraceLogger, normalize_assistant_message, prompt_sha256
from solarevo.runtime.messages import parse_tool_arguments
from solarevo.runtime.prompts import PromptContext
from solarevo.runtime.runner import compact_messages_for_request
from solarevo.runtime.trace_logger import mask_secrets
from solarevo.tools import ExperimentNode, FailureTag, ToolContext
from solarevo.verifiers.workspace import _code_digest

from .config import TreeSearchConfig
from .schema import ROOT_ID, TreeNode, TreeRecord

logger = logging.getLogger(__name__)

_L2_MODES = ("l2", "l2_hpo")
_LAST_TRIAL = "This is the last trial"  # how the note of ResearchContext about it begins
_UNRELIABLE = {FailureTag.UNCONFIRMED_NOISE.value, FailureTag.BOARD_REGRESSION.value}

VerifierResult = Tuple[bool, Dict[str, Any]]


def run_tree(
    config: TreeSearchConfig,
    components: Components = Components(),
    *,
    api_key: Optional[str] = None,
    stop: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """Grow one tree, append it to ``config.tree_path`` and return a summary.

    A branch that fails is recorded with its ``error`` and does not stop the others; if all fail, this raises
    RuntimeError. The trace is written and the workspaces are removed in every case. If this thread is interrupted
    or ``stop`` is set, running branches end before their next LLM call or training.
    """
    return _Tree(config, components, api_key, stop or threading.Event()).run()


@dataclasses.dataclass
class _Branch:
    """A node of the tree while it is alive. The root has no ``client`` and no trial of its own."""

    node_id: str
    depth: int = 0
    parent: Optional["_Branch"] = None
    client: Any = None
    workspace: Optional[Path] = None
    env: Optional[SolarEvoEnv] = None
    provider: Optional[ResearchContext] = None  # set when the node is expanded, with the hint state of its path
    node: Optional[TreeNode] = None  # set when the trial is over
    frozen: Optional[PromptContext] = None  # what all children read about the state of the search
    prompt_hash: Optional[str] = None
    error: Optional[str] = None
    turns: int = 0
    pending: Optional[Dict[str, Any]] = None  # inference_funnel: the turn that starts the L2 run
    guarded: Set[str] = dataclasses.field(default_factory=set)  # experiments with a regressed board

    @property
    def running(self) -> "SolarEvoEnv":
        assert self.env is not None
        return self.env

    @property
    def exp_id(self) -> str:
        """The version that children start from."""
        return (self.node.exp_id if self.node else None) or "exp_0"

    @property
    def experiment(self) -> ExperimentNode:
        return self.running.ctx.lineage[self.exp_id]


class _L2Gate:
    """The L2 budget of the tree, and one training at a time per GPU."""

    def __init__(self, limit: int, gpus: Sequence[str], stop: threading.Event) -> None:
        self._limit, self._stop = limit, stop
        self._lock = threading.Lock()
        self._slots = threading.BoundedSemaphore(max(1, len(gpus)))  # _GpuPool chooses a device but never waits for one
        self._pool = _GpuPool(gpus)
        self.runs = {"l2": 0, "l2_hpo": 0}

    @property
    def exhausted(self) -> bool:
        with self._lock:
            return sum(self.runs.values()) >= self._limit

    def run(self, kind: str, train: Callable[[Optional[str]], VerifierResult]) -> VerifierResult:
        with self._lock:
            if sum(self.runs.values()) >= self._limit:
                message = f"The L2 budget of the search ({self._limit} runs) is used up; nothing was trained."
                return False, {"message": message, "failure_tag": FailureTag.BUDGET_EXHAUSTED.value}
            self.runs[kind] += 1
        with self._slots, self._pool.lease() as gpu:
            if self._stop.is_set():
                raise EpisodeCancelled("The tree search was interrupted")
            return train(gpu)


class _GatedTuner:
    """An HpoTuner that plans freely but searches only within the gate."""

    def __init__(self, gate: _L2Gate, make: Callable[[Optional[str]], Any]) -> None:
        self._gate, self._make = gate, make

    def plan(self, workspace_root: Path, node: ExperimentNode, space: Mapping[str, Any]) -> Any:
        return self._make(None).plan(workspace_root, node, space)

    def run(self, workspace_root: Path, node: ExperimentNode, plan: Any) -> VerifierResult:
        return self._gate.run("l2_hpo", lambda gpu: self._make(gpu).run(workspace_root, node, plan))


class _Tree:
    def __init__(self, config: TreeSearchConfig, components: Components, api_key: Optional[str], stop: threading.Event) -> None:
        self.config, self.episode, self.components = config, config.episode, components
        self.api_key, self.stop = api_key, stop
        self.secrets = [api_key] if api_key else []
        self.tree_id = config.tree_id or self.episode.episode_id or f"tree_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}"
        # Branches must not leave artifacts of their own; the best code is kept by _keep_best.
        self.manager = dataclasses.replace(self.episode, keep_mutable=False).workspace_manager()
        self.gate = _L2Gate(config.max_total_l2_runs, config.gpus, stop)
        self.funnel = config.mode == "inference_funnel"
        self.root = _Branch(ROOT_ID)
        self.branches: List[_Branch] = []
        self.best = self.root
        self.hints: Any = None

    def run(self) -> Dict[str, Any]:
        self._spare_client = self._make_client()  # first: a missing package must not surface after the baseline
        self.model = self._spare_client.model
        with self.episode.libraries() as self.libraries:
            return self._run()

    def _run(self) -> Dict[str, Any]:
        artifact = None
        try:
            try:
                self._plant()
                self._grow()
            finally:
                try:
                    if self.root.env is not None:
                        self._write()
                        artifact = self._keep_best() if self.episode.keep_mutable else None
                finally:
                    self._drop([self.root, *self.branches])
            failed = [branch.error for branch in self.branches if branch.error]
            if len(failed) == len(self.branches):
                raise RuntimeError(f"All {len(failed)} branches failed, the first with {failed[0]}")
            if not self.funnel:
                self._settle_hints()
        finally:
            if callable(getattr(self.hints, "close", None)):
                self.hints.close()
        summary = {
            "tree_id": self.tree_id,
            "mode": self.config.mode,
            **self._best_result(),
            "significance_delta": round(self.noise.gain, 4),
            "nodes": len(self.branches),
            "failed_branches": len(failed),
            "l1_passed": sum(bool(branch.node and branch.node.l1_passed) for branch in self.branches),
            "total_l2_runs": self.gate.runs["l2"],
            "total_hpo_runs": self.gate.runs["l2_hpo"],
            "baseline_cached": self.cached,
            "tree_path": str(self.config.tree_path),
            "artifact_path": artifact,
        }
        return {key: value for key, value in summary.items() if value is not None}

    # ------------------------------------------------------------------ setup

    def _make_client(self) -> Any:
        episode = self.episode
        if self.config.branch_temperature is not None:
            episode = dataclasses.replace(episode, request_params={**episode.request_params, "temperature": self.config.branch_temperature})
        return _CancellableClient(self.components.make_client(episode, self.api_key), self.stop)

    def _next_client(self) -> Any:
        client, self._spare_client = self._spare_client or self._make_client(), None
        return client

    def _plant(self) -> None:
        """Workspace, baseline and environment of the root, which holds exp_0."""
        episode = self.episode
        self.root.workspace = workspace = self.manager.create(self.tree_id)
        if self.stop.is_set():
            raise EpisodeCancelled("The tree search was interrupted")
        self.diagnosis = _diagnosis_module()
        l2_config = episode.l2_config()
        if self.config.gpus:
            l2_config = dataclasses.replace(l2_config, cuda_visible_devices=self.config.gpus[0])
        baseline, self.cached = _baseline(episode, l2_config, self.components, workspace, self.manager.mutable_rel, self.diagnosis)
        logger.info("%s: baseline %s, growing the tree", self.tree_id, "from cache" if self.cached else "computed")

        self.metrics = baseline.metrics
        self.noise = Noise(**baseline.extras["noise"])
        self.probe = baseline.extras.get("probe")
        by_seed = {int(seed): metrics for seed, metrics in baseline.extras.get("seed_metrics", {}).items()}
        self.l2_config = dataclasses.replace(l2_config, seed_baselines=by_seed)
        self.l1_verifier = self.components.make_l1_verifier()
        ctx = ToolContext(
            workspace,
            model_dir=self.manager.mutable_rel,
            snapshots_root=self.manager.snapshots_root(workspace),
            diagnoses={"exp_0": baseline.diagnosis} if baseline.diagnosis else {},
            # Never spent, because the root has no trial. A branch counts the levels from its own on; see _open.
            max_trials=self.config.max_depth + 1,
            max_l1_retries=episode.max_l1_retries,
            significance_delta=self.noise.gain,
            l1_verifier=self.l1_verifier,
            allow_hpo=episode.allow_hpo,
            hpo_trial_cost=1,  # not the setting: the last level has one trial, so a higher cost would rule tuning out
        )
        ctx.papers, ctx.experience = self.libraries["papers"], self.libraries["experience"]
        ctx.store_run_files("exp_0", baseline.extras.get("run_files", {}))
        self._bind_verifiers(self.root, ctx)
        self.hints = episode.hint_source(self.tree_id) if episode.context_modules.passive_hints else None
        self.root.provider = ResearchContext(noise=self.noise, probe=self.probe, hints=self.hints, modules=episode.context_modules)
        env = SolarEvoEnv(
            ctx,
            system_prompt=episode.system_prompt,
            # Turns are counted in _step: an environment that ends itself on its last step could not be forked.
            max_steps=sys.maxsize,
            context_provider=self.root.provider,
            include_code_outline=episode.include_code_outline,
            enabled_tools=episode.enabled_tools,
        )
        env.reset()
        self.root.env = env

    def _bind_verifiers(self, branch: _Branch, ctx: ToolContext) -> None:
        """Verifiers whose callback stores diagnoses in the branch's own context."""
        callback = self.diagnosis.make_l2_diagnosis_callback(ctx, covariates=self.episode.valid_dir) if self.diagnosis else None
        parts = {"on_l2_complete": callback, "pre_run_check": self.manager.verify_frozen}

        def config_for(gpu: Optional[str]) -> Any:
            return self.l2_config if gpu is None else dataclasses.replace(self.l2_config, cuda_visible_devices=gpu)

        def verify_l2(workspace: Path, node: ExperimentNode) -> VerifierResult:
            ok, info = self.gate.run(
                "l2", lambda gpu: self.components.make_l2_verifier(config_for(gpu), self.metrics, **parts)(workspace, node))
            return note_guard(node, ok, info)

        def note_guard(node: ExperimentNode, ok: bool, info: Dict[str, Any]) -> VerifierResult:
            if ok and info.get("regression_guard_triggered"):
                branch.guarded.add(node.exp_id)
            return ok, info

        class Tuner(_GatedTuner):
            def run(self, workspace_root: Path, node: ExperimentNode, plan: Any) -> VerifierResult:
                return note_guard(node, *super().run(workspace_root, node, plan))

        ctx.l2_verifier = verify_l2
        if self.episode.allow_hpo:
            ctx.hpo_tuner = Tuner(self.gate, lambda gpu: self.components.make_hpo_tuner(
                self.episode, config_for(gpu), self.metrics, l1_verifier=self.l1_verifier, **parts))

    # ------------------------------------------------------------------ levels

    def _grow(self) -> None:
        frontier = [self.root]
        for depth in range(1, self.config.max_depth + 1):
            level = self._make_level(frontier, depth)
            if self.funnel:
                self._parallel(self._propose, level)
                chosen = self._pick_candidates(level)
                rejected = [branch for branch in level if branch not in chosen]
                for branch in rejected:
                    self._close(branch, "not_selected")
                self._drop(rejected)
                self._parallel(self._evaluate, chosen)
            else:
                self._parallel(self._play, level)

            for branch in level:
                if self._gained(branch) and (branch.experiment.delta_gain or 0.0) > (self.best.experiment.delta_gain or 0.0):
                    self.best = branch
            scored = sum(self._scored(branch) for branch in level)  # while the snapshots still exist
            more = depth < self.config.max_depth and not self.gate.exhausted
            frontier = self._select(level) if more else []
            for branch in frontier:
                branch.node.selected_for_expand = True  # type: ignore[union-attr]
            self._drop(branch for branch in [self.root, *self.branches] if branch not in frontier and branch is not self.best)
            logger.info("%s: level %d has %d nodes, %d scored; best so far %s", self.tree_id, depth, len(level), scored, self.best.node_id)
            if not frontier:
                return

    def _make_level(self, frontier: Sequence[_Branch], depth: int) -> List[_Branch]:
        """The branches of a level, not started yet. The prompts are fixed here, in one thread: asking for hints has side effects."""
        count = self.config.candidate_patches if self.funnel else self.config.branch_factor
        level: List[_Branch] = []
        for parent in frontier:
            if parent is not self.root:
                self._prepare_parent(parent)
            parent.frozen = self._frozen_context(parent)
            level += [_Branch(f"n_{depth}_{len(level) + i}", depth, parent, self._next_client()) for i in range(count)]
        self.branches += level
        return level

    def _prepare_parent(self, parent: _Branch) -> None:
        ctx = parent.running.ctx
        if ctx.current_exp_id != parent.exp_id:
            restored, message = ctx.restore_snapshot(parent.exp_id)
            if not restored:
                raise RuntimeError(message)
        assert parent.parent is not None and parent.parent.provider is not None
        parent.provider = parent.parent.provider.clone()

    def _frozen_context(self, parent: _Branch) -> PromptContext:
        """What all children of ``parent`` read. A child cannot finish without a trial, so nothing may suggest that."""
        if parent is self.root:
            context = parent.running.current_prompt_context
        else:
            try:
                assert parent.provider is not None
                context = parent.provider(parent.running.ctx, parent.running.segments)
            except Exception:
                logger.exception("%s: the notes for the children failed; their prompts have none", parent.node_id)
                context = PromptContext()
        notes = [note for note in context.notes if not note.startswith(_LAST_TRIAL)]
        return dataclasses.replace(context, notes=[*notes, self._branch_note(parent)])

    def _branch_note(self, parent: _Branch) -> str:
        ctx, exp_id = parent.running.ctx, parent.exp_id
        tunable = ctx.allow_hpo and ctx.hpo_tuner is not None and not parent.experiment.hpo_done
        tuning = ", or verify_and_run(mode='l2_hpo', ...)" if tunable else ""
        return (f"Tree branch (depth {parent.depth + 1}/{self.config.max_depth}): propose and verify one new change on top of {exp_id} "
                f"(apply_patch, then verify_and_run with mode='l1' and mode='l2'{tuning}). Do not call finish right away and do not "
                f"run {exp_id} again.")

    def _parallel(self, work: Callable[[_Branch], None], branches: Sequence[_Branch]) -> None:
        executor = ThreadPoolExecutor(self.config.branch_workers, thread_name_prefix="branch")
        try:
            pending = {executor.submit(self._guard, work, branch) for branch in branches}
            while pending:
                # The timeout lets this thread notice a signal that the system delivered to another one.
                done, pending = wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)
                for future in done:
                    future.result()
        except BaseException:
            self.stop.set()
            logger.warning("Stopping: running branches finish their current step, then the tree is logged and cleaned up")
            raise
        finally:
            executor.shutdown(wait=True, cancel_futures=True)

    def _guard(self, work: Callable[[_Branch], None], branch: _Branch) -> None:
        """A failure belongs to its branch. Only an interrupted search goes on to the caller."""
        try:
            work(branch)
        except Exception as exc:
            branch.error, branch.pending = f"{type(exc).__name__}: {exc}", None
            logger.warning("%s: %s failed: %s", self.tree_id, branch.node_id, mask_secrets(branch.error, self.secrets))
            if isinstance(exc, EpisodeCancelled):
                raise
        finally:
            if branch.pending is None:
                self._close(branch, "runner_error")

    # ------------------------------------------------------------------ one branch

    def _play(self, branch: _Branch) -> None:
        self._open(branch)
        while not self._over(branch):
            self._step(branch, self._ask(branch))

    def _propose(self, branch: _Branch) -> None:
        """Run a candidate until its trial is over, or until its next call would start an L2 run (``pending``).

        A turn with several calls is split in front of an L2 call, so that this call waits as well.
        """
        self._open(branch)
        while not self._over(branch):
            action: Optional[Dict[str, Any]] = normalize_assistant_message(self._ask(branch), call_id_prefix=f"call_{branch.turns + 1}")
            while action is not None and not self._over(branch):
                calls = action.get("tool_calls", [])
                index = next((i for i, item in enumerate(calls) if _l2_arguments(item) is not None), None)
                if index == 0 and self._would_train(branch, _l2_arguments(calls[0]) or {}):
                    branch.pending = action
                    return
                if index is None:
                    self._step(branch, action)
                    break
                index = max(index, 1)  # a refused L2 call costs nothing, but the calls after it may train
                self._step(branch, {**action, "tool_calls": calls[:index]})
                rest = calls[index:]
                action = {"role": "assistant", "content": "", "tool_calls": rest} if rest else None

    def _evaluate(self, branch: _Branch) -> None:
        action, branch.pending = branch.pending, None
        self._step(branch, action)
        while not self._over(branch):
            self._step(branch, self._ask(branch))

    def _open(self, branch: _Branch) -> None:
        parent = branch.parent
        assert parent is not None and parent.workspace is not None
        parent_env = parent.running
        branch.workspace = self.manager.fork_workspace(
            parent.workspace, f"{self.tree_id}.{branch.node_id}", snapshot_dir=parent.experiment.snapshot_dir)
        ctx = parent_env.ctx.fork_to(
            branch.workspace,
            target_exp_id=parent.exp_id,
            # The levels that are left. Shown as the last trial, a branch would shy away from structural changes;
            # _over ends it after one trial anyway.
            max_trials=self.config.max_depth - branch.depth + 1,
            l1_verifier=self.l1_verifier,
            l2_verifier=None,
            hpo_tuner=None,
            snapshots_root=self.manager.snapshots_root(branch.workspace),
        )
        self._bind_verifiers(branch, ctx)
        branch.env = parent_env.fork(ctx, prompt_context=parent.frozen, context_provider=lambda _ctx, _segments: PromptContext())
        branch.prompt_hash = prompt_sha256(branch.env.messages)

    def _over(self, branch: _Branch) -> bool:
        env = branch.running
        if not env.new_segments and branch.turns >= self.episode.max_turns:
            env.abort("max_steps")
        return bool(env.new_segments)

    def _ask(self, branch: _Branch) -> Any:
        messages = branch.running.messages
        if self.episode.compact_tool_history:
            messages = compact_messages_for_request(messages)
        return branch.client.complete(messages, branch.running.tools)

    def _step(self, branch: _Branch, action: Any) -> None:
        branch.turns += 1
        branch.running.step(action)

    def _would_train(self, branch: _Branch, arguments: Mapping[str, Any]) -> bool:
        """Whether an L2 call may get past the checks of the tool. True in doubt: then it waits for its selection."""
        ctx = branch.running.ctx
        node = ctx.lineage.get(str(arguments.get("exp_id") or ctx.current_exp_id).strip())
        if node is None or not node.l1_passed or node.exp_id != ctx.current_exp_id:
            return False  # the last: STALE_WORKSPACE
        if arguments["mode"] == "l2":
            return node.delta_gain is None  # else ALREADY_SCORED, which the model has to see
        return node.parent_exp_id is None or node.delta_gain is not None

    def _close(self, branch: _Branch, reason: str) -> None:
        """End the trial if it is still running, and describe it. ``reason`` is its fold_reason in that case."""
        if branch.node is not None:
            return
        assert branch.parent is not None
        node = TreeNode(branch.node_id, branch.parent.node_id, branch.depth, branch.parent.exp_id, branch.prompt_hash, error=branch.error)
        branch.pending = None
        if branch.env is not None:
            env = branch.env
            if not env.new_segments:
                env.abort(reason)
            self._label(branch)
            segments = env.episode_record()["segments"]
            node.segment = segments[0] if segments else None
            node.exp_id = (node.segment or {}).get("exp_id")
        if node.exp_id:
            experiment = branch.running.ctx.lineage[node.exp_id]
            node.l1_passed, node.delta_gain = experiment.l1_passed, experiment.delta_gain
            node.target_region, node.slice_effect = experiment.target_region, experiment.slice_effect
            node.regression_guard_triggered = node.exp_id in branch.guarded
            node.is_retest = node.exp_id in branch.parent.running.ctx.lineage
            if experiment.delta_gain is not None and not node.is_retest:
                node.marginal_gain = experiment.delta_gain - (branch.parent.experiment.delta_gain or 0.0)
        branch.node = node

    def _label(self, branch: _Branch) -> None:
        """Set target_region and slice_effect of the new experiments, as the notes of a next trial would."""
        try:
            ResearchContext(noise=self.noise, probe=self.probe, notes=False)(branch.running.ctx, branch.running.segments)
        except Exception:
            logger.exception("%s: no region labels", branch.node_id)

    # ------------------------------------------------------------------ selection

    def _scored(self, branch: _Branch) -> bool:
        """Has an L2 score that belongs to changed code and is not known to be misleading."""
        if branch.node is None or branch.error or branch.node.delta_gain is None or branch.node.regression_guard_triggered:
            return False
        if not branch.node.l1_passed or branch.experiment.failure_tag in _UNRELIABLE:
            return False
        return self._is_new(branch, branch.experiment)

    def _is_new(self, branch: _Branch, experiment: ExperimentNode) -> bool:
        assert branch.parent is not None
        if experiment.exp_id in branch.parent.running.ctx.lineage:
            return False
        if experiment.trial_kind == "hpo":
            return True  # tuned training settings are not part of the code
        inherited = branch.running.ctx.lineage[branch.parent.exp_id]
        return self._digest(experiment) != self._digest(inherited)

    def _digest(self, experiment: ExperimentNode) -> str:
        return _code_digest(Path(experiment.snapshot_dir or "", self.manager.mutable_rel))

    def _gained(self, branch: _Branch) -> bool:
        return self._scored(branch) and branch.running.ctx.is_effective(branch.experiment)

    def _select(self, level: Sequence[_Branch]) -> List[_Branch]:
        """The nodes to expand: largest gains first, but another region before a second node of the same one."""
        candidates = [branch for branch in level if self._gained(branch)]
        if not candidates and self.config.expand_on_no_gain:
            candidates = [branch for branch in level if self._scored(branch)]
        candidates.sort(key=lambda branch: -(branch.experiment.delta_gain or 0.0))
        width = 1 if self.funnel else self.config.beam_width
        return _diverse(candidates, width, lambda branch: (branch.experiment.target_region,))

    def _pick_candidates(self, level: Sequence[_Branch]) -> List[_Branch]:
        """Which candidates get an L2 run: distinct changes, first of all of different regions and action types."""
        distinct: Dict[Tuple[str, str], _Branch] = {}
        traits: Dict[str, Tuple[Optional[str], str]] = {}
        for branch in level:
            if branch.pending is None:
                continue
            ctx = branch.running.ctx
            arguments = _l2_arguments(branch.pending["tool_calls"][0]) or {}
            experiment = ctx.lineage[str(arguments.get("exp_id") or ctx.current_exp_id).strip()]
            tuning = arguments["mode"] == "l2_hpo"
            if not tuning and not self._is_new(branch, experiment):
                continue
            self._label(branch)
            space = json.dumps(arguments.get("hpo_space"), sort_keys=True) if tuning else ""
            distinct.setdefault((self._digest(experiment), space), branch)
            traits[branch.node_id] = ("hpo", "hpo") if tuning else (experiment.target_region, experiment.action_type)
        return _diverse(list(distinct.values()), self.config.eval_top_k, lambda branch: traits[branch.node_id])

    # ------------------------------------------------------------------ results

    def _best_result(self) -> Dict[str, Any]:
        gain = self.best.experiment.delta_gain if self.best is not self.root else 0.0
        return {"best_node_id": self.best.node_id, "best_exp_id": self.best.exp_id, "best_delta_gain": gain}

    def _write(self) -> None:
        for branch in self.branches:
            if branch.node is None and branch.env is None and branch.error is None:
                branch.error = "EpisodeCancelled: not started"
            self._close(branch, "runner_error")
        config, episode = self.config, self.episode
        shape: Dict[str, Any] = (
            {"candidate_patches": config.candidate_patches, "eval_top_k": config.eval_top_k}
            if self.funnel
            else {"branch_factor": config.branch_factor, "beam_width": config.beam_width}
        )
        tools, policy = self.root.running.tools_record(), episode.policy_record()
        record = TreeRecord(
            tools_schema_version=tools["tools_schema_version"],
            tree_id=self.tree_id,
            mode=config.mode,
            base_model=episode.base_model,
            station_id=episode.station_id,
            split_group=episode.split_group,
            model=self.model,
            policy=policy["policy"],
            prompt_version=policy["prompt_version"],
            significance_delta=round(self.noise.gain, 4),
            max_depth=config.max_depth,
            **self._best_result(),
            total_l2_runs=self.gate.runs["l2"],
            total_hpo_runs=self.gate.runs["l2_hpo"],
            **shape,
            compact_tool_history=episode.compact_tool_history or None,
            nodes=[branch.node for branch in self.branches if branch.node],
        )
        TraceLogger(config.tree_path, secrets=self.secrets).write({**record.to_dict(), **tools, **policy})

    def _keep_best(self) -> Optional[str]:
        """Move the model code of the best node to ``<runs_root>/<tree_id>/artifacts``, before its workspace is deleted."""
        assert self.best.workspace is not None
        restored, message = self.best.running.ctx.restore_snapshot(self.best.exp_id)
        if not restored:
            logger.warning("%s: the best model code could not be kept: %s", self.tree_id, message)
            return None
        source = self.best.workspace / self.manager.mutable_rel
        artifact = self.manager.runs_root / self.tree_id / "artifacts" / source.name
        artifact.parent.mkdir(parents=True, exist_ok=True)  # the directory went with the workspace of the root
        source.rename(artifact)
        return str(artifact)

    def _settle_hints(self) -> None:
        """Credit the papers shown on the way to the best node; a failure here must not cost the finished tree."""
        if self.best is self.root:
            return
        try:
            assert self.root.provider is not None
            written = self.root.provider.settle(self.best.running.ctx, self.best.running.segments)
        except Exception:
            logger.exception("%s: the paper outcomes were not recorded", self.tree_id)
            return
        if written:
            logger.info("%s: recorded %d paper outcomes", self.tree_id, written)

    def _drop(self, branches: Any) -> None:
        """Delete workspaces. One that cannot be deleted must not keep the others."""
        for branch in branches:
            if branch.workspace is None:
                continue
            workspace, branch.workspace = branch.workspace, None
            try:
                self.manager.cleanup(workspace)
            except Exception as exc:
                logger.warning("%s: could not remove %s: %s", self.tree_id, workspace, exc)


def _l2_arguments(tool_call: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """The arguments of a call that asks for an L2 run, else None."""
    function = tool_call["function"]
    arguments = parse_tool_arguments(function["arguments"]) if function["name"] == "verify_and_run" else None
    return arguments if arguments and arguments.get("mode") in _L2_MODES else None


def _diverse(ranked: List[_Branch], count: int, traits: Callable[[_Branch], Tuple[Optional[str], ...]]) -> List[_Branch]:
    """Take ``count`` in order, but prefer those whose traits (the most important first) were not taken yet."""
    remaining, chosen, seen = list(ranked), [], set()  # type: ignore[var-annotated]
    while remaining and len(chosen) < count:
        branch = min(remaining, key=lambda item: [pair in seen for pair in enumerate(traits(item))])  # min keeps the order of equals
        remaining.remove(branch)
        chosen.append(branch)
        seen.update(enumerate(traits(branch)))
    return chosen
