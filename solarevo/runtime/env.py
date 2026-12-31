"""Pure-Python episode state machine: tools, state folding, budgets and termination.

This module has no HTTP or OpenAI SDK dependency. Two drivers share it:

- `OpenAIRunner` sends `env.messages` to `/v1/chat/completions` (Phases 1-3, production).
- A veRL multi-turn rollout loop (Phase 4) tokenizes the prompt once, samples token ids,
  and appends only the observations returned by `step`. The environment never hands back
  a re-rendered assistant turn, so the sampled ids stay the training ids.

        messages = env.reset()
        while not done:
            action, ids = generate(...)
            observations, folded, done, info = env.step(action, response_token_ids=ids)
            # folded is None -> append tokenized observations to the current sequence
            # otherwise      -> close this sequence; start a new one from info["next_messages"]
"""

from __future__ import annotations

import copy
import logging
import threading
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from solarevo.tools import (
    OPENAI_TOOL_SCHEMAS,
    FailureTag,
    ToolContext,
    ToolRegistry,
    ToolResponse,
    ToolSpec,
    TrajectoryBudget,
    build_code_outline,
    reward_telemetry,
)
from solarevo.tools.common import hide_roots

from .messages import compact_json, drop_nulls, normalize_assistant_message, parse_tool_arguments, tools_schema_version
from .prompts import BUDGET_USED_UP, NO_TOOL_CALL_NUDGE, SYSTEM_PROMPT, PromptContext, render_lineage_row, render_user_prompt

logger = logging.getLogger(__name__)

TRACE_SCHEMA_VERSION = "solarevo-trace/1"

_TERMINAL_FOLDS = {"finish", "trial_budget_exhausted", "no_tool_call", "max_steps"}
_L1_FAILURE_CODES = {"AST_SYNTAX_ERROR", "L1_CONTRACT_FAILED", "L1_RETRY_LIMIT_REACHED"}
_L1_ERROR_CHARS = 300
_HIDDEN_DETAILS = {"message", "failure_tag", "run_dir", "log_path"}
_JSON_TYPES = {"string": str, "integer": int, "object": dict, "array": list}

StepResult = Tuple[List[Dict[str, Any]], Optional["FoldedSegment"], bool, Dict[str, Any]]


@dataclass
class FoldedSegment:
    """One closed context window (usually one trial) of an episode."""

    trial_index: int
    fold_reason: str
    messages: List[Dict[str, Any]]
    exp_id: Optional[str] = None
    parent_exp_id: Optional[str] = None
    action_type: Optional[str] = None
    hypothesis: Optional[str] = None
    failure_tag: Optional[str] = None
    delta_gain: Optional[float] = None
    telemetry: Dict[str, Any] = field(default_factory=dict)  # ExperimentNode.telemetry() when the segment ended
    external_hints_meta: Optional[Dict[str, Any]] = None  # which hints this segment's prompt contained
    # Sampled ids, one entry per assistant message. In-memory only: ids are tokenizer-specific.
    response_token_ids: List[Optional[List[int]]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Trace representation, without null keys or tokenizer-specific data."""
        return drop_nulls(
            {
                "trial_index": self.trial_index,
                "exp_id": self.exp_id,
                "parent_exp_id": self.parent_exp_id,
                "action_type": self.action_type,
                "hypothesis": self.hypothesis,
                "messages": self.messages,
                "fold_reason": self.fold_reason,
                "failure_tag": self.failure_tag,
                "delta_gain": self.delta_gain,
                **self.telemetry,
                "external_hints_meta": self.external_hints_meta,
            }
        )


ContextProvider = Callable[[ToolContext, Sequence[FoldedSegment]], PromptContext]


class SolarEvoEnv:
    """Single-agent research episode with trial-level state folding.

    Args:
        context: A ToolContext (good for one episode) or a zero-argument factory that builds
            a fresh one per `reset`. Parallel rollouts need separate workspaces.
        metadata: Episode fields copied into the trace (episode_id, station_id, split_group, ...).
        max_steps: Upper bound on assistant turns per episode.
        max_no_tool_turns: Consecutive turns without a tool call that end the episode.
        context_provider: Called with the segments so far before each prompt; adds notes and hints to it. If
            it fails, the error is logged and the prompt goes out without them.
        include_code_outline: List the classes and functions of the model code with their lines in each prompt.
        enabled_tools: Optional tools to offer beside the five core ones (``solarevo.tools.registry.OPTIONAL_TOOLS``). The
            system prompt is taken as given; see ``prompts.with_tool_hints``.
    """

    def __init__(
        self,
        context: Union[ToolContext, Callable[[], ToolContext]],
        *,
        metadata: Optional[Dict[str, Any]] = None,
        system_prompt: str = SYSTEM_PROMPT,
        max_steps: int = 60,
        max_no_tool_turns: int = 3,
        context_provider: Optional[ContextProvider] = None,
        include_code_outline: bool = True,
        enabled_tools: Iterable[Union[str, ToolSpec]] = (),
    ) -> None:
        self._context = context
        self.metadata = dict(metadata or {})
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.max_no_tool_turns = max_no_tool_turns
        self._context_provider = context_provider
        self._provider_lock = threading.Lock()  # shared with the forks that share the provider
        self._include_code_outline = include_code_outline
        self._enabled_tools = tuple(enabled_tools)
        self._ctx: Optional[ToolContext] = None
        self._done = True

    # ------------------------------------------------------------------ public API

    def reset(self) -> List[Dict[str, Any]]:
        """Start a new episode and return its initial [system, user] messages."""
        if isinstance(self._context, ToolContext):
            if self._ctx is not None:
                raise RuntimeError("A ToolContext serves one episode; pass a factory to reset repeatedly.")
            self._ctx = self._context
        else:
            self._ctx = self._context()
        self._start()
        self._open_segment()
        return self.messages

    def fork(
        self,
        child_ctx: ToolContext,
        *,
        metadata: Optional[Dict[str, Any]] = None,
        context_provider: Optional[ContextProvider] = None,
        prompt_context: Optional[PromptContext] = None,
        max_steps: Optional[int] = None,
    ) -> "SolarEvoEnv":
        """A running environment for a branch of this episode, with its first segment open: do not ``reset`` it.

        Args:
            child_ctx: From ``self.ctx.fork_to(...)``.
            metadata: Updates a copy of this environment's metadata, e.g. with an episode_id of its own.
            context_provider: Default: the one of this environment, called by one fork at a time. A stateful
                one is still shared by the later segments of all siblings; give each its own to separate them.
            prompt_context: For the first prompt. Default: what this environment's current prompt was made
                with, unless there is a new provider. So siblings with equal contexts start with equal
                prompts (``prompt_sha256``). It describes the current version; pass another one with a
                ``child_ctx`` that starts elsewhere.
            max_steps: Counted from the fork. Default: that of this environment.

        Raises:
            RuntimeError: The episode is not running, or its current segment already has turns.
            ValueError: ``child_ctx`` is not a fork of this environment's context.
        """
        if self._done or self._token_ids:
            raise RuntimeError("Can only fork a running SolarEvoEnv at a clean segment boundary")
        if child_ctx is self.ctx:
            raise ValueError("The child needs a context of its own; see ToolContext.fork_to.")
        if missing := sorted(self._lineage_parents.keys() - child_ctx.lineage.keys()):
            raise ValueError(f"child_ctx lacks the experiments {missing}; make it with ToolContext.fork_to.")
        child = SolarEvoEnv(
            child_ctx,
            metadata=copy.deepcopy({**self.metadata, **(metadata or {})}),
            system_prompt=self.system_prompt,
            max_steps=self.max_steps if max_steps is None else max_steps,
            max_no_tool_turns=self.max_no_tool_turns,
            context_provider=self._context_provider if context_provider is None else context_provider,
            include_code_outline=self._include_code_outline,
            enabled_tools=self._enabled_tools,
        )
        if context_provider is None:
            child._provider_lock = self._provider_lock
            prompt_context = prompt_context or self._current_prompt_context
        child._ctx = child_ctx
        child._start()
        child._lineage_parents = dict(self._lineage_parents)
        child._visible_exp_ids = self._visible_exp_ids | {child_ctx.current_exp_id}
        child._segments = copy.deepcopy(self._segments)
        child._fork_segment_offset = len(self._segments)
        if child_ctx.current_exp_id == self.ctx.current_exp_id:
            child._restore_note = self._current_restore_note
        child._open_segment(prompt_context)
        return child

    def _start(self) -> None:
        """The state of an episode before its first segment."""
        self._registry = ToolRegistry(self.ctx, self._enabled_tools)
        self._param_types = {
            item["function"]["name"]: {
                key: spec.get("type") for key, spec in item["function"]["parameters"]["properties"].items()
            }
            for item in self.tools
        }
        self._lineage_parents: Dict[str, Optional[str]] = {"exp_0": None}
        # Rows of the lineage table: each trial's outcome plus versions the workspace was left at.
        # Other intermediate repair patches stay folded.
        self._visible_exp_ids = {"exp_0"}
        self._restore_note: Optional[str] = None
        self._segments: List[FoldedSegment] = []
        self._fork_segment_offset = 0
        self._steps = 0
        self._no_tool_turns = 0
        self._termination_reason: Optional[str] = None
        self._done = False

    def step(self, action: Any, *, response_token_ids: Optional[Sequence[int]] = None) -> StepResult:
        """Apply one assistant turn.

        Args:
            action: Assistant message with `content`/`reasoning`/`tool_calls` (dict or SDK object).
            response_token_ids: Sampled ids of this turn, kept on the segment untouched.

        Returns:
            (observations, folded_segment, done, info). Observations are the `loss_mask=0`
            messages that follow the action: tool results, or a user nudge if the action had no
            tool call. `folded_segment` is set when the action closed the current context;
            `info["next_messages"]` then holds the next prompt unless the episode is done.
        """
        if self._done:
            raise RuntimeError("Episode is not running; call reset() first.")
        self._steps += 1
        assistant = normalize_assistant_message(action, call_id_prefix=f"call_{self._steps}")
        self._messages.append(assistant)
        self._token_ids.append(None if response_token_ids is None else list(response_token_ids))

        if assistant.get("tool_calls"):
            self._no_tool_turns = 0
            observations, fold_reason = self._run_tool_calls(assistant["tool_calls"])
        else:
            self._no_tool_turns += 1
            if self._no_tool_turns >= self.max_no_tool_turns:
                observations, fold_reason = [], "no_tool_call"
            else:
                nudge = NO_TOOL_CALL_NUDGE if self._budget().remaining_trials else f"{NO_TOOL_CALL_NUDGE} {BUDGET_USED_UP}"
                observations = [{"role": "user", "content": nudge, "loss_mask": 0}]
                fold_reason = None
        self._messages.extend(observations)

        out_of_steps = self._steps >= self.max_steps
        if fold_reason is None and out_of_steps:
            fold_reason = "max_steps"

        info: Dict[str, Any] = {"step": self._steps}
        folded = None
        if fold_reason is not None:
            folded = self._fold(fold_reason)
            if fold_reason in _TERMINAL_FOLDS or out_of_steps:
                self._finish(fold_reason if fold_reason in _TERMINAL_FOLDS else "max_steps")
                info["termination_reason"] = self._termination_reason
            else:
                self._open_segment()
                info["next_messages"] = self.messages
        return copy.deepcopy(observations), folded, self._done, info

    def abort(self, reason: str) -> None:
        """End a running episode early (e.g. the LLM endpoint failed), keeping what was collected."""
        if not self._done:
            if self._token_ids:
                self._fold(reason)
            self._finish(reason)

    @property
    def segments(self) -> Tuple[FoldedSegment, ...]:
        """The segments folded so far, as the context provider sees them; in a fork also those of its ancestors."""
        return tuple(self._segments)

    @property
    def new_segments(self) -> Tuple[FoldedSegment, ...]:
        """The segments folded by this environment itself, without those from before the fork."""
        return tuple(self._segments[self._fork_segment_offset :])

    @property
    def current_prompt_context(self) -> PromptContext:
        """What the context provider added to the prompt of the current segment."""
        if self._ctx is None:
            raise RuntimeError("Call reset() first.")
        return self._current_prompt_context

    def episode_record(self) -> Dict[str, Any]:
        """The model-agnostic trace.jsonl record of the segments folded so far; a fork leaves out its ancestors'."""
        return drop_nulls(
            {
                "trace_schema_version": TRACE_SCHEMA_VERSION,
                **self.metadata,
                **self.tools_record(),
                "segments": [{**segment.to_dict(), **self._labels(segment.exp_id)} for segment in self.new_segments],
                "best_exp_id": self._best_exp_id(),
                **reward_telemetry(self.ctx),
                "termination_reason": self._termination_reason,
                "insights": self.ctx.insights or None,
            }
        )

    def tools_record(self) -> Dict[str, Any]:
        """What a trace says about the tools: with optional ones also their schemas, which an export needs."""
        extended = {} if self.tools == OPENAI_TOOL_SCHEMAS else {"tools": self.tools}
        return {"tools_schema_version": tools_schema_version(self.tools), "active_tools": self._registry.active_tools, **extended}

    def _labels(self, exp_id: Optional[str]) -> Dict[str, Any]:
        """Set on the node by the tools or by the context provider, which runs after the segment is folded."""
        node = self.ctx.lineage[exp_id] if exp_id else None
        return {"target_region": node.target_region, "slice_effect": node.slice_effect} if node else {}

    @property
    def ctx(self) -> ToolContext:
        if self._ctx is None:
            raise RuntimeError("Call reset() first.")
        return self._ctx

    @property
    def tools(self) -> List[Dict[str, Any]]:
        """OpenAI tool schemas to send with every request."""
        return self._registry.schemas

    @property
    def messages(self) -> List[Dict[str, Any]]:
        """Copy of the current context window."""
        return copy.deepcopy(self._messages)

    # ------------------------------------------------------------------ tool execution

    def _run_tool_calls(self, tool_calls: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Optional[str]]:
        observations: List[Dict[str, Any]] = []
        fold_reason: Optional[str] = None
        for tool_call in tool_calls:
            if fold_reason is None:
                response, fold_reason = self._execute(tool_call["function"])
            else:  # every tool_call_id still needs an answer
                response = self._format_error(
                    "SKIPPED_AFTER_FOLD", "Not executed: an earlier call in this turn ended the trial."
                )
            observations.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call["id"],
                    "content": compact_json(drop_nulls(response.to_dict())),
                    "loss_mask": 0,
                }
            )
        return observations, fold_reason

    def _execute(self, function: Dict[str, Any]) -> Tuple[ToolResponse, Optional[str]]:
        ctx, name = self.ctx, function["name"]
        arguments = parse_tool_arguments(function["arguments"])
        if arguments is None:
            return self._format_error("INVALID_JSON_ARGS", "Tool arguments must be one valid JSON object."), None
        type_error = self._check_types(name, arguments)
        if type_error:
            return self._format_error("INVALID_ARG_TYPE", type_error), None

        trials_used = ctx.used_trials
        try:
            response = self._registry.dispatch(name, arguments)
        except (OSError, ValueError) as exc:
            if name == "verify_and_run":
                raise  # a verifier/infrastructure failure, not the model's mistake
            return self._format_error("INVALID_FILE_OPERATION", hide_roots(f"{type(exc).__name__}: {exc}", ctx)), None

        response.error = hide_roots(response.error, ctx)
        if name == "verify_and_run":  # the content of a file stays as it is, or a patch would not find it
            response.result = hide_roots(response.result, ctx)
        fold_reason = self._advance_trial(name, arguments, response, trial_consumed=ctx.used_trials > trials_used)
        response.trajectory_budget = self._budget()
        _clean_details(response)
        return response, fold_reason

    def _advance_trial(
        self, name: str, arguments: Dict[str, Any], response: ToolResponse, *, trial_consumed: bool
    ) -> Optional[str]:
        """Update per-trial state after a tool ran; return the fold reason if it ended the trial."""
        ctx = self.ctx
        if name == "apply_patch" and response.ok:
            self._trial_exp_id = ctx.current_exp_id
            self._lineage_parents[ctx.current_exp_id] = self._base_exp_id
        elif name == "verify_and_run":
            target = str(arguments.get("exp_id") or ctx.current_exp_id).strip()
            code = (response.error or {}).get("code")
            if trial_consumed:
                if arguments.get("mode") == "l2_hpo":  # its result is a new experiment, built on the target
                    target = ctx.current_exp_id
                    self._lineage_parents[target] = ctx.lineage[target].parent_exp_id
                self._trial_exp_id = target
                return "l2_result"
            if code == "TRIAL_BUDGET_EXHAUSTED":
                return "trial_budget_exhausted"
            if arguments.get("mode") == "l1":
                return self._record_l1(target, code, response)
        elif name == "rollback_or_finish" and response.ok:
            if ctx.finished:
                return "finish"
            self._visible_exp_ids.add(ctx.current_exp_id)
            if self._l1_failures:
                ctx.used_trials += 1  # otherwise writing broken code and rolling back would be free
            return "rollback"
        return None

    def _record_l1(self, target: str, code: Optional[str], response: ToolResponse) -> Optional[str]:
        """Count L1 failures of the whole trial.

        The tool's own counter restarts with every patch, so it cannot bound a
        patch-and-fail loop. Passing runs are never counted.
        """
        ctx = self.ctx
        if response.ok:
            if target == ctx.current_exp_id:
                self._last_passed_exp_id = target
            return None
        if code not in _L1_FAILURE_CODES or ctx.lineage[target].l1_passed:
            return None  # a malformed call, or the tool refusing to re-check a version that passed

        self._l1_failures += 1
        self._last_l1_error = summarize_error(str((response.error or {}).get("message", "")))
        if ctx.used_trials >= ctx.max_trials:
            return "trial_budget_exhausted"  # nothing left to verify for; only finish was useful
        if self._l1_failures > ctx.max_l1_retries:
            ctx.used_trials += 1  # otherwise broken patches alone could go on until max_steps
            return "l1_exhausted"
        return None

    def _budget(self) -> TrajectoryBudget:
        """Tool budget with the trial-wide count of repairs already used."""
        budget = self.ctx.budget()
        used = min(max(0, self._l1_failures - 1), budget.max_l1_retries)
        return replace(budget, l1_retries_used=used)

    def _check_types(self, name: str, arguments: Dict[str, Any]) -> Optional[str]:
        """The atomic tools assume schema-typed values; reject others before they can raise."""
        for key, value in arguments.items():
            type_name = self._param_types.get(name, {}).get(key)
            expected = _JSON_TYPES.get(type_name or "")
            if value is not None and expected and not isinstance(value, expected):
                return f"Argument '{key}' of '{name}' must be a JSON {type_name}, got {type(value).__name__}."
        return None

    def _format_error(self, code: str, message: str) -> ToolResponse:
        return ToolResponse(
            ok=False,
            error={"code": code, "message": message},
            failure_tag=FailureTag.FORMAT_ERR.value,
            trajectory_budget=self._budget(),
        )

    # ------------------------------------------------------------------ state folding

    def _open_segment(self, prompt_context: Optional[PromptContext] = None) -> None:
        ctx = self.ctx
        self._base_exp_id = ctx.current_exp_id
        self._trial_exp_id: Optional[str] = None
        self._last_passed_exp_id: Optional[str] = None
        self._l1_failures = 0
        self._last_l1_error = ""
        self._token_ids: List[Optional[List[int]]] = []
        context = self._prompt_context() if prompt_context is None else prompt_context
        self._current_prompt_context = context
        self._hints_meta = context.external_hints.meta if context.external_hints else None
        files = ctx.list_files(ctx.model_dir) if ctx.model_dir else []
        user_prompt = render_user_prompt(
            baseline_diagnosis=ctx.diagnoses.get("exp_0"),
            lineage_rows=[
                render_lineage_row(ctx.lineage[exp_id], parent, extended=context.extended_lineage)
                for exp_id, parent in self._lineage_parents.items()
                if exp_id in self._visible_exp_ids
            ],
            current_exp_id=ctx.current_exp_id,
            budget=ctx.budget(),
            restore_note=self._restore_note,
            context=context,
            model_dir=ctx.model_dir,
            files=files,
            code_outline=build_code_outline(ctx.workspace_root, files) if self._include_code_outline else "",
        )
        self._current_restore_note, self._restore_note = self._restore_note, None
        self._messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt, "loss_mask": 0},
            {"role": "user", "content": user_prompt, "loss_mask": 0},
        ]

    def _prompt_context(self) -> PromptContext:
        if self._context_provider is None:
            return PromptContext()
        try:
            with self._provider_lock:
                return self._context_provider(self.ctx, tuple(self._segments))
        except Exception:
            logger.exception("The context provider failed; this prompt has no notes")
            return PromptContext()

    def _fold(self, reason: str) -> FoldedSegment:
        ctx = self.ctx
        node = ctx.lineage[self._trial_exp_id] if self._trial_exp_id else None
        failure_tag = node.failure_tag if node else None
        if reason == "no_tool_call":
            failure_tag = FailureTag.FORMAT_ERR.value
        elif reason == "trial_budget_exhausted" or (reason == "max_steps" and not failure_tag):
            failure_tag = FailureTag.BUDGET_EXHAUSTED.value

        segment = FoldedSegment(
            trial_index=len(self._segments) + 1,
            fold_reason=reason,
            messages=self._messages,
            exp_id=node.exp_id if node else None,
            parent_exp_id=self._lineage_parents.get(node.exp_id) if node else None,
            action_type=node.action_type if node else None,
            hypothesis=node.hypothesis if node else None,
            failure_tag=failure_tag,
            delta_gain=node.delta_gain if node else None,
            telemetry=node.telemetry() if node else {},
            external_hints_meta=self._hints_meta,
            response_token_ids=self._token_ids,
        )
        self._segments.append(segment)

        if segment.exp_id:
            self._visible_exp_ids.add(segment.exp_id)
        if reason == "l1_exhausted":
            self._restore_working_version()
        return segment

    def _restore_working_version(self) -> None:
        """Leave the workspace on the trial's last L1-passing version, or on its base.

        The next context cannot see the traceback, so it must not start on broken code. The
        restore is not a model action, hence the explicit note in the next prompt.
        """
        target = self._last_passed_exp_id or self._base_exp_id
        restored, message = self.ctx.restore_snapshot(target)
        if not restored:
            raise RuntimeError(message)
        self._visible_exp_ids.add(target)
        self._restore_note = (
            f"The previous trial failed L1 too many times, so the workspace was restored to {target}. "
            f"Last L1 error: {self._last_l1_error}"
        )

    def _finish(self, reason: str) -> None:
        self._done = True
        self._termination_reason = reason

    def _best_exp_id(self) -> str:
        return self.ctx.final_exp_id or self.ctx.best_exp_id()


def summarize_error(message: str) -> str:
    """One line: the headline, or the exception line at the end of a bare traceback."""
    lines = [line.strip() for line in message.splitlines() if line.strip()]
    if not lines:
        return ""
    is_traceback = lines[0].startswith(("Traceback", "... ["))  # "... [" marks a truncated one
    return lines[-1 if is_traceback else 0][:_L1_ERROR_CHARS]


def _clean_details(response: ToolResponse) -> None:
    """Drop what the tools already copied to the top level, and host paths the model cannot open."""
    details = (response.error or {}).get("details")
    if response.error and isinstance(details, dict):
        response.error["details"] = {k: v for k, v in details.items() if k not in _HIDDEN_DETAILS}
