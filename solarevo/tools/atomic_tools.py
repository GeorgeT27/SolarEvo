"""Implementation of SolarEvo's 5 controlled atomic tools and dispatcher.

Tools:
1. get_diagnosis(exp_id, section="summary")
2. read_code(path, start_line, end_line)
3. apply_patch(file_path, mode, action_type, hypothesis, replacement, target_block=None, target_region=None)
4. verify_and_run(mode, exp_id=None)
5. rollback_or_finish(mode, target_exp_id, summary)
"""

from __future__ import annotations

import ast
import difflib
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .context import ExperimentNode, ToolContext
from .protocol import (
    DIAGNOSIS_SECTIONS,
    ActionType,
    FailureTag,
    Region,
    ToolResponse,
    diagnosis_sections,
    truncate_traceback,
)
from .schemas import OPENAI_TOOL_SCHEMAS

MAX_READ_LINES = 120


def _fail(
    ctx: ToolContext,
    code: str,
    message: str,
    failure_tag: FailureTag = FailureTag.FORMAT_ERR,
    extra: Optional[Dict[str, Any]] = None,
) -> ToolResponse:
    err: Dict[str, Any] = {"code": code, "message": message}
    if extra:
        err.update(extra)
    return ToolResponse(
        ok=False,
        error=err,
        failure_tag=failure_tag.value,
        trajectory_budget=ctx.budget(),
    )


def get_diagnosis(ctx: ToolContext, *, exp_id: str, section: str = "summary") -> ToolResponse:
    """Tool 1: Read one section of the compact mechanism diagnosis of an experiment."""
    if not isinstance(exp_id, str) or not exp_id.strip():
        return _fail(ctx, "INVALID_ARG", "exp_id must be a non-empty string.")
    exp_id = exp_id.strip()
    if exp_id not in ctx.diagnoses:
        return _fail(
            ctx,
            "DIAGNOSIS_NOT_FOUND",
            f"No diagnosis report found for '{exp_id}'. Available: {sorted(ctx.diagnoses.keys())}",
        )
    diagnosis = ctx.diagnoses[exp_id]
    sections = diagnosis_sections(diagnosis)
    available = list(sections)
    if not isinstance(section, str) or section not in sections:
        known = isinstance(section, str) and section in DIAGNOSIS_SECTIONS
        problem = f"Section '{section}' was not generated for '{exp_id}'" if known else f"Unknown section {section!r}"
        return _fail(
            ctx,
            "SECTION_NOT_AVAILABLE" if known else "INVALID_SECTION",
            f"{problem}. Available: {available}",
            extra={"available_sections": available},
        )
    result: Dict[str, Any] = {"exp_id": exp_id, "diagnosis": sections[section]}
    if sections is diagnosis:  # a two-layer diagnosis; a flat one keeps its original response
        result = {"exp_id": exp_id, "section": section, "diagnosis": sections[section]}
        if section == "summary":
            result["other_sections"] = [name for name in available if name != "summary"]
    return ToolResponse(ok=True, result=result, trajectory_budget=ctx.budget())


def read_code(ctx: ToolContext, *, path: str, start_line: int, end_line: int) -> ToolResponse:
    """Tool 2: Read a bounded line slice (<=120 lines) from an allowlisted file."""
    if not isinstance(start_line, int) or not isinstance(end_line, int) or start_line < 1 or end_line < start_line:
        return _fail(ctx, "INVALID_LINE_RANGE", "start_line and end_line must be positive integers with start_line <= end_line.")
    if (end_line - start_line + 1) > MAX_READ_LINES:
        return _fail(
            ctx,
            "LINE_RANGE_TOO_LARGE",
            f"Requested {end_line - start_line + 1} lines; max allowed per call is {MAX_READ_LINES}.",
        )

    resolved, err_msg = ctx.resolve_safe_path(path, for_write=False)
    if err_msg or resolved is None:
        return _fail(ctx, "READ_FORBIDDEN", err_msg or "Invalid path.")
    if not resolved.exists() or not resolved.is_file():
        return _fail(ctx, "FILE_NOT_FOUND", f"File does not exist: {path}")

    lines = resolved.read_text(encoding="utf-8").splitlines()
    total_lines = len(lines)
    clamped_end = min(end_line, total_lines)
    numbered = [f"{i}: {lines[i - 1]}" for i in range(start_line, clamped_end + 1)]
    return ToolResponse(
        ok=True,
        result={
            "path": path,
            "start_line": start_line,
            "end_line": clamped_end,
            "total_lines": total_lines,
            "content": "\n".join(numbered),
        },
        trajectory_budget=ctx.budget(),
    )


def apply_patch(
    ctx: ToolContext,
    *,
    file_path: str,
    mode: str,
    action_type: str,
    hypothesis: str,
    replacement: str,
    target_block: Optional[str] = None,
    target_region: Optional[str] = None,
) -> ToolResponse:
    """Tool 3: Apply a hypothesis-bound edit inside the mutable whitelist and snapshot it."""
    if action_type not in (ActionType.FOLLOW_UP.value, ActionType.COMPOSITION.value):
        return _fail(
            ctx,
            "INVALID_ACTION_TYPE",
            f"action_type must be 'Follow-up' or 'Composition', got '{action_type}'.",
        )
    if not isinstance(hypothesis, str) or len(hypothesis.strip()) < 10:
        return _fail(
            ctx,
            "MISSING_HYPOTHESIS",
            "hypothesis must be a concrete mechanism rationale (>= 10 characters).",
            failure_tag=FailureTag.HYPOTHESIS_MISMATCH,
        )
    if mode not in ("replace_block", "write_file"):
        return _fail(ctx, "INVALID_MODE", f"mode must be 'replace_block' or 'write_file', got '{mode}'.")

    regions = [region.value for region in Region]
    if target_region is not None and target_region not in regions:
        return _fail(ctx, "INVALID_TARGET_REGION", f"target_region must be one of {regions}, got '{target_region}'.")

    resolved, err_msg = ctx.resolve_safe_path(file_path, for_write=True)
    if err_msg or resolved is None:
        return _fail(ctx, "WRITE_FORBIDDEN", err_msg or "Write denied.")

    old_text = resolved.read_text(encoding="utf-8") if resolved.exists() else ""

    if mode == "replace_block":
        if not resolved.exists():
            return _fail(ctx, "FILE_NOT_FOUND", f"Cannot replace_block on missing file: {file_path}")
        if not target_block:
            return _fail(ctx, "MISSING_TARGET_BLOCK", "target_block is required when mode='replace_block'.")
        count = old_text.count(target_block)
        if count == 0:
            return _fail(ctx, "TARGET_NOT_FOUND", "target_block not found verbatim in file.")
        if count > 1:
            return _fail(
                ctx,
                "TARGET_AMBIGUOUS",
                f"target_block matched {count} times; provide more surrounding lines for a unique match.",
            )
        new_text = old_text.replace(target_block, replacement, 1)
    else:
        resolved.parent.mkdir(parents=True, exist_ok=True)
        new_text = replacement

    resolved.write_text(new_text, encoding="utf-8")

    diff_lines = list(
        difflib.unified_diff(
            old_text.splitlines(),
            new_text.splitlines(),
            fromfile=f"a/{file_path}",
            tofile=f"b/{file_path}",
            lineterm="",
            n=2,
        )
    )
    diff_summary = truncate_traceback("\n".join(diff_lines), max_lines=40, max_chars=2400)

    parent_id = ctx.current_exp_id
    new_exp_id = ctx.next_exp_id()
    node = ExperimentNode(
        exp_id=new_exp_id,
        parent_exp_id=parent_id,
        action_type=action_type,
        hypothesis=hypothesis.strip(),
        # Not as typed: checks and snapshots know neither stray blanks nor the alias forecast_backbones/<base>.
        changed_files=[resolved.relative_to(ctx.workspace_root).as_posix()],
        diff_summary=diff_summary,
        l1_passed=False,
        target_region=target_region,
    )
    ctx.lineage[new_exp_id] = node
    ctx.current_exp_id = new_exp_id
    ctx.l1_retries_used = 0
    ctx._snapshot_mutable_area(new_exp_id)

    return ToolResponse(
        ok=True,
        result={
            "exp_id": new_exp_id,
            "parent_exp_id": parent_id,
            "action_type": action_type,
            "hypothesis": node.hypothesis,
            "file_path": file_path,
            "diff_summary": diff_summary,
        },
        trajectory_budget=ctx.budget(),
    )


def _check_python_ast(workspace_root: Path, changed_files: List[str]) -> Optional[str]:
    for rel in changed_files:
        if not rel.endswith(".py"):
            continue
        p = workspace_root / rel
        if not p.exists():
            return f"Modified Python file missing: {rel}"
        try:
            ast.parse(p.read_text(encoding="utf-8"), filename=rel)
        except SyntaxError as exc:
            return f"SyntaxError in {rel} line {exc.lineno}: {exc.msg}"
    return None


def verify_and_run(ctx: ToolContext, *, mode: str, exp_id: Optional[str] = None) -> ToolResponse:
    """Tool 4: Multi-fidelity sandbox verifier (L1 fast contract check / L2 proxy / L3 full)."""
    if mode not in ("l1", "l2", "l3"):
        return _fail(ctx, "INVALID_MODE", f"mode must be 'l1', 'l2', or 'l3', got '{mode}'.")

    target_id = (exp_id or ctx.current_exp_id).strip()
    if target_id not in ctx.lineage:
        return _fail(ctx, "UNKNOWN_EXP_ID", f"Unknown exp_id '{target_id}'.")
    node = ctx.lineage[target_id]

    if mode == "l1":
        if target_id != ctx.current_exp_id:
            # The check runs on the files in the workspace, so its result would be recorded for the wrong code.
            return _fail(
                ctx,
                "STALE_WORKSPACE",
                f"The workspace holds {ctx.current_exp_id}, not {target_id}. "
                f"Run rollback_or_finish(mode='rollback', target_exp_id='{target_id}') first.",
            )
        if ctx.l1_retries_used >= max(1, ctx.max_l1_retries):  # without retries there is still the first check
            node.failure_tag = FailureTag.BUDGET_EXHAUSTED.value
            return _fail(
                ctx,
                "L1_RETRY_LIMIT_REACHED",
                f"Reached max L1 self-repair retries ({ctx.max_l1_retries}) for {target_id}. Rollback or start a new branch.",
                failure_tag=FailureTag.BUDGET_EXHAUSTED,
            )
        ctx.l1_retries_used += 1

        # 1) Mandatory fast AST check on all modified Python files
        ast_err = _check_python_ast(ctx.workspace_root, node.changed_files)
        if ast_err:
            node.l1_passed = False
            node.failure_tag = FailureTag.L1_SYNTAX_SHAPE.value
            return _fail(ctx, "AST_SYNTAX_ERROR", ast_err, failure_tag=FailureTag.L1_SYNTAX_SHAPE)

        # 2) Pluggable M6 contract / forward-backward shape / NaN / param-budget verifier
        details: Dict[str, Any] = {"ast_ok": True}
        if ctx.l1_verifier is not None:
            passed, v_info = ctx.l1_verifier(ctx.workspace_root, node)
            details.update(v_info or {})
            if not passed:
                node.l1_passed = False
                tag_str = str(details.get("failure_tag", FailureTag.L1_SYNTAX_SHAPE.value))
                tag = FailureTag(tag_str) if tag_str in FailureTag._value2member_map_ else FailureTag.L1_SYNTAX_SHAPE
                node.failure_tag = tag.value
                msg = truncate_traceback(str(details.get("message", "L1 contract verification failed.")))
                return _fail(ctx, "L1_CONTRACT_FAILED", msg, failure_tag=tag, extra={"details": details})

        node.l1_passed = True
        node.failure_tag = None
        return ToolResponse(
            ok=True,
            result={"exp_id": target_id, "mode": "l1", "l1_passed": True, "details": details},
            trajectory_budget=ctx.budget(),
        )

    if mode == "l2":
        if not node.l1_passed:
            return _fail(
                ctx,
                "L1_REQUIRED_BEFORE_L2",
                f"{target_id} has not passed L1 verification yet. Run verify_and_run(mode='l1') first.",
                failure_tag=FailureTag.L1_SYNTAX_SHAPE,
            )
        if ctx.used_trials >= ctx.max_trials:
            node.failure_tag = FailureTag.BUDGET_EXHAUSTED.value
            return _fail(
                ctx,
                "TRIAL_BUDGET_EXHAUSTED",
                f"Trial budget exhausted ({ctx.used_trials}/{ctx.max_trials}). Call rollback_or_finish(mode='finish').",
                failure_tag=FailureTag.BUDGET_EXHAUSTED,
            )
        if ctx.l2_verifier is None:
            return _fail(ctx, "L2_VERIFIER_NOT_CONFIGURED", "No L2 proxy runner is attached to ToolContext.")

        ctx.used_trials += 1
        ok_run, l2_info = ctx.l2_verifier(ctx.workspace_root, node)
        if not ok_run:
            msg = truncate_traceback(str(l2_info.get("message", "L2 proxy training failed.")))
            tag_str = str(l2_info.get("failure_tag", FailureTag.L1_NAN_BUDGET.value))
            tag = FailureTag(tag_str) if tag_str in FailureTag._value2member_map_ else FailureTag.L1_NAN_BUDGET
            node.failure_tag = tag.value
            return _fail(ctx, "L2_RUN_FAILED", msg, failure_tag=tag, extra={"details": l2_info})

        metrics = l2_info.get("metrics", {})
        delta_gain = float(l2_info.get("delta_gain", 0.0))
        node.l2_metrics = metrics
        node.delta_gain = delta_gain
        significant = delta_gain > ctx.significance_delta
        if not significant:
            node.failure_tag = FailureTag.NO_SIGNIFICANT_GAIN.value
        else:
            node.failure_tag = None

        # A single board that got worse behind a positive weighted gain must stay visible.
        guard = {
            key: l2_info[key]
            for key in ("regression_guard_triggered", "regressed_boards", "lost_metrics")
            if l2_info.get(key)
        }
        return ToolResponse(
            ok=True,
            result={
                "exp_id": target_id,
                "mode": "l2",
                "metrics": metrics,
                "delta_gain": delta_gain,
                "significant_gain": significant,
                "significance_threshold": ctx.significance_delta,
                "failure_tag": node.failure_tag,
                **guard,
            },
            trajectory_budget=ctx.budget(),
        )

    # mode == "l3"
    if not ctx.allow_l3:
        return _fail(
            ctx,
            "L3_DISABLED",
            "mode='l3' full evaluation is disabled in fast sandbox / RL rollout mode.",
        )
    if not node.l1_passed:
        return _fail(
            ctx,
            "L1_REQUIRED_BEFORE_L3",
            f"{target_id} must pass L1 verification before L3 full evaluation.",
            failure_tag=FailureTag.L1_SYNTAX_SHAPE,
        )
    if ctx.l3_verifier is None:
        return _fail(ctx, "L3_VERIFIER_NOT_CONFIGURED", "No L3 full evaluator is attached to ToolContext.")

    ok_run, l3_info = ctx.l3_verifier(ctx.workspace_root, node)
    if not ok_run:
        msg = truncate_traceback(str(l3_info.get("message", "L3 full evaluation failed.")))
        return _fail(ctx, "L3_RUN_FAILED", msg, failure_tag=FailureTag.L1_NAN_BUDGET)
    return ToolResponse(
        ok=True,
        result={"exp_id": target_id, "mode": "l3", **l3_info},
        trajectory_budget=ctx.budget(),
    )


def rollback_or_finish(
    ctx: ToolContext,
    *,
    mode: str,
    target_exp_id: str,
    summary: str,
) -> ToolResponse:
    """Tool 5: Roll back to a prior experiment node or finalize and submit the best patch."""
    if mode not in ("rollback", "finish"):
        return _fail(ctx, "INVALID_MODE", f"mode must be 'rollback' or 'finish', got '{mode}'.")
    if not isinstance(summary, str) or len(summary.strip()) < 5:
        return _fail(ctx, "INVALID_SUMMARY", "summary must be at least 5 characters.")

    if mode == "rollback":
        ok, msg = ctx.restore_snapshot(target_exp_id)
        if not ok:
            return _fail(ctx, "ROLLBACK_FAILED", msg)
        return ToolResponse(
            ok=True,
            result={
                "mode": "rollback",
                "restored_exp_id": target_exp_id,
                "message": msg,
                "summary": summary.strip(),
            },
            trajectory_budget=ctx.budget(),
        )

    # mode == "finish"
    if target_exp_id not in ctx.lineage:
        return _fail(ctx, "UNKNOWN_EXP_ID", f"Cannot finish with unknown target_exp_id '{target_exp_id}'.")
    if target_exp_id != ctx.current_exp_id:
        ok, msg = ctx.restore_snapshot(target_exp_id)
        if not ok:
            return _fail(ctx, "FINISH_RESTORE_FAILED", msg)

    ctx.finished = True
    ctx.final_exp_id = target_exp_id
    ctx.final_summary = summary.strip()
    node = ctx.lineage[target_exp_id]
    return ToolResponse(
        ok=True,
        result={
            "mode": "finish",
            "best_exp_id": target_exp_id,
            "action_type": node.action_type,
            "l2_metrics": node.l2_metrics,
            "delta_gain": node.delta_gain,
            "summary": ctx.final_summary,
        },
        trajectory_budget=ctx.budget(),
    )


class ToolRegistry:
    """Single dispatch entry for OpenAI Chat Completions tool calls."""

    def __init__(self, ctx: ToolContext) -> None:
        self.ctx = ctx
        self._handlers: Dict[str, Callable[..., ToolResponse]] = {
            "get_diagnosis": get_diagnosis,
            "read_code": read_code,
            "apply_patch": apply_patch,
            "verify_and_run": verify_and_run,
            "rollback_or_finish": rollback_or_finish,
        }
        self._allowed_keys: Dict[str, set[str]] = {
            item["function"]["name"]: set(item["function"]["parameters"]["properties"].keys())
            for item in OPENAI_TOOL_SCHEMAS
        }

    @property
    def schemas(self) -> List[Dict[str, Any]]:
        return OPENAI_TOOL_SCHEMAS

    def dispatch(self, name: str, arguments: Dict[str, Any] | str) -> ToolResponse:
        """Validate tool name and arguments (rejecting unknown keys & stripping null noise), then execute."""
        if name not in self._handlers:
            return _fail(
                self.ctx,
                "UNKNOWN_TOOL",
                f"Unknown tool '{name}'. Allowed tools: {sorted(self._handlers.keys())}",
            )

        if isinstance(arguments, str):
            try:
                parsed = json.loads(arguments)
            except json.JSONDecodeError as exc:
                return _fail(self.ctx, "INVALID_JSON_ARGS", f"Failed to parse JSON arguments: {exc}")
        elif isinstance(arguments, dict):
            parsed = dict(arguments)
        else:
            return _fail(self.ctx, "INVALID_ARGS_TYPE", "arguments must be a dict or JSON string.")

        # Strip None values for optional keys while rejecting unknown keys
        cleaned = {k: v for k, v in parsed.items() if v is not None}
        unknown = set(cleaned.keys()) - self._allowed_keys[name]
        if unknown:
            return _fail(
                self.ctx,
                "UNKNOWN_ARGUMENTS",
                f"Unexpected arguments for '{name}': {sorted(unknown)}",
            )

        try:
            return self._handlers[name](self.ctx, **cleaned)
        except TypeError as exc:
            return _fail(self.ctx, "MISSING_OR_BAD_ARGS", str(exc))
