"""Tools that run the current version (L1, L2, hyperparameter search, L3), go back to an earlier one, or finish."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from .common import fail
from .context import SCORE_FIELDS, ExperimentNode, HpoSpaceError, ToolContext
from .protocol import ActionType, FailureTag, ToolResponse, truncate_traceback
from .train_log import LOG_FILE, STATE_FILE, locate_run_files


def _check_python_ast(workspace_root: Path, changed_files: List[str]) -> Optional[str]:
    for rel in changed_files:
        if not rel.endswith(".py"):
            continue
        p = workspace_root / rel
        if not p.is_file():
            return f"Modified Python file missing: {rel}"
        try:
            ast.parse(p.read_text(encoding="utf-8"), filename=rel)
        except SyntaxError as exc:
            return f"SyntaxError in {rel} line {exc.lineno}: {exc.msg}"
        except (ValueError, RecursionError, MemoryError) as exc:  # not UTF-8, or nested too deeply for the parser
            return f"{rel} cannot be parsed: {type(exc).__name__}: {exc}"
    return None


def _tag_of(value: Any, default: FailureTag) -> FailureTag:
    return FailureTag(value) if value in FailureTag._value2member_map_ else default


def _record_run_files(node: ExperimentNode, info: Mapping[str, Any]) -> None:
    files = locate_run_files(info.get("run_dir"), info.get("log_path"))
    node.train_log_path, node.trainer_state_path = files.get(LOG_FILE), files.get(STATE_FILE)


def _record_l2(ctx: ToolContext, node: ExperimentNode, info: Mapping[str, Any]) -> Dict[str, Any]:
    """Store a successful L2 result on its node and return what the model gets to see."""
    node.l2_metrics = info.get("metrics", {})
    node.delta_gain = float(info.get("delta_gain", 0.0))
    for name in SCORE_FIELDS:
        setattr(node, name, info.get(name))
    significant = node.delta_gain > ctx.significance_delta
    refuted = node.confirmed_multi_seed is False and len(node.seed_scores or {}) > 1
    tag = None
    if node.confirmed_multi_seed is False and significant and info.get("regression_guard_triggered"):
        tag = FailureTag.BOARD_REGRESSION
    elif refuted:
        tag = FailureTag.UNCONFIRMED_NOISE
    elif not significant:
        tag = FailureTag.NO_SIGNIFICANT_GAIN
    node.failure_tag = tag.value if tag else None

    # A single board that got worse behind a positive weighted gain must stay visible.
    shown = ("regression_guard_triggered", "regressed_boards", "lost_metrics", "confirmation_error")
    return {
        "metrics": node.l2_metrics,
        "delta_gain": node.delta_gain,
        "significant_gain": significant,
        "significance_threshold": ctx.significance_delta,
        "failure_tag": node.failure_tag,
        **{key: info[key] for key in shown if info.get(key)},
        **{name: info[name] for name in SCORE_FIELDS if info.get(name) is not None},
    }


def _run_hpo(ctx: ToolContext, node: ExperimentNode, space: Optional[Mapping[str, Any]]) -> ToolResponse:
    """``mode='l2_hpo'``: search a few hyperparameters of ``node`` and add the best setting as a new experiment.

    Every refusal comes before the trial is charged.
    """
    if not ctx.allow_hpo or ctx.hpo_tuner is None:
        return fail(ctx, "HPO_DISABLED", "mode='l2_hpo' is not available in this episode. Use apply_patch and mode='l2'.")
    if node.exp_id != ctx.current_exp_id:
        return fail(
            ctx,
            "STALE_WORKSPACE",
            f"The workspace holds {ctx.current_exp_id}, not {node.exp_id}. "
            f"Run rollback_or_finish(mode='rollback', target_exp_id='{node.exp_id}') first.",
        )
    if node.hpo_done:
        return fail(
            ctx,
            "HPO_ALREADY_DONE",
            f"{node.exp_id} was already tuned; no trial was charged. Change the model with apply_patch, "
            "or roll back to a version that was not tuned yet.",
        )
    if node.parent_exp_id is not None and node.delta_gain is None:
        # Without its own score, the gain of the change and the gain of the tuning could not be told apart.
        return fail(ctx, "L2_REQUIRED_BEFORE_HPO", f"{node.exp_id} has no L2 score yet. Run verify_and_run(mode='l2') first.")
    remaining = ctx.max_trials - ctx.used_trials
    if remaining <= 0:
        return fail(
            ctx,
            "TRIAL_BUDGET_EXHAUSTED",
            f"Trial budget exhausted ({ctx.used_trials}/{ctx.max_trials}). Call rollback_or_finish(mode='finish').",
            failure_tag=FailureTag.BUDGET_EXHAUSTED,
        )
    if remaining < ctx.hpo_trial_cost:
        return fail(ctx, "HPO_BUDGET_TOO_SMALL", f"mode='l2_hpo' costs {ctx.hpo_trial_cost} trials; {remaining} remain.")
    if not space:
        return fail(ctx, "INVALID_HPO_SPACE", "mode='l2_hpo' needs hpo_space, e.g. {\"train.lr\": {\"low\": 5e-5, \"high\": 5e-4, \"log\": true}}.")
    try:
        plan = ctx.hpo_tuner.plan(ctx.workspace_root, node, space)
    except HpoSpaceError as exc:
        return fail(ctx, "INVALID_HPO_SPACE", str(exc))

    ctx.used_trials += ctx.hpo_trial_cost
    ctx.n_hpo_runs += 1
    node.hpo_done = True
    child = ExperimentNode(
        exp_id=ctx.next_exp_id(),
        parent_exp_id=node.exp_id,
        action_type=ActionType.FOLLOW_UP.value,
        hypothesis=f"HPO of {', '.join(sorted(space))} on {node.exp_id}.",
        l1_passed=True,  # the parent passed; the tuner repeats the check for settings that change the model
        trial_kind="hpo",
        hpo_done=True,
    )
    ctx.lineage[child.exp_id] = child
    ctx.current_exp_id = child.exp_id
    ctx.l1_retries_used = 0
    child.gain_to_beat = ctx.gain_to_beat(child.exp_id)
    ok_run, info = ctx.hpo_tuner.run(ctx.workspace_root, child, plan)
    ctx.verify_snapshots()
    _record_run_files(child, info)
    child.arch_summary = None  # of whichever setting was checked last
    if not ok_run:
        ctx.restore_snapshot(node.exp_id)
        ctx.current_exp_id = child.exp_id  # the same code as its parent
    ctx._snapshot_mutable_area(child.exp_id)
    child.changed_files = list(info.get("changed_files", []))
    child.hpo_trials_used = int(info.get("hpo_trials_used", 0))
    ctx.hpo_trials_total += child.hpo_trials_used
    trials = {"hpo_trials": info["hpo_trials"]} if info.get("hpo_trials") else {}
    names = {"exp_id": child.exp_id, "parent_exp_id": node.exp_id}
    if not ok_run:
        tag = _tag_of(info.get("failure_tag"), FailureTag.L1_NAN_BUDGET)
        child.failure_tag = tag.value
        msg = truncate_traceback(str(info.get("message", "The hyperparameter search failed.")))
        return fail(ctx, "L2_HPO_FAILED", msg, failure_tag=tag, extra={**names, **trials})

    child.hpo_best_params = dict(info.get("hpo_best_params", {}))
    child.diff_summary = ", ".join(f"{name}={value}" for name, value in child.hpo_best_params.items())
    child.hypothesis = f"HPO on {node.exp_id}: {child.diff_summary}."
    result = _record_l2(ctx, child, info)
    return ToolResponse(
        ok=True,
        result={
            **names,
            "mode": "l2_hpo",
            **result,
            "gain_over_parent": result["delta_gain"] - (node.delta_gain or 0.0),
            "hpo_best_params": child.hpo_best_params,
            "hpo_trials_used": child.hpo_trials_used,
            **trials,
        },
        trajectory_budget=ctx.budget(),
    )


def check_and_restore(
    ctx: ToolContext, verifier: Callable[[Path, ExperimentNode], Tuple[bool, Dict[str, Any]]], node: ExperimentNode
) -> Tuple[bool, Dict[str, Any]]:
    """Run a verifier on the current version, then put its files back.

    Model code can write into its own directory. What it leaves there would make L2 refuse the version, whose files
    then differ from its snapshot, or become part of the next version without appearing in any diff.

    Raises SnapshotIntegrityError if it changed a snapshot of any version: then its result is worth nothing.
    """
    outcome = verifier(ctx.workspace_root, node)
    ctx.verify_snapshots()
    retries = ctx.l1_retries_used
    ctx.restore_snapshot(node.exp_id)
    ctx.l1_retries_used = retries
    return outcome


def verify_and_run(
    ctx: ToolContext, *, mode: str, exp_id: Optional[str] = None, hpo_space: Optional[Mapping[str, Any]] = None
) -> ToolResponse:
    """Tool 4: Multi-fidelity sandbox verifier (L1 fast contract check / L2 proxy / L2 with HPO / L3 full)."""
    if mode not in ("l1", "l2", "l2_hpo", "l3"):
        return fail(ctx, "INVALID_MODE", f"mode must be 'l1', 'l2', 'l2_hpo' or 'l3', got '{mode}'.")
    if hpo_space is not None and mode != "l2_hpo":
        return fail(ctx, "INVALID_ARG", "hpo_space is only valid with mode='l2_hpo'.")

    target_id = (exp_id or ctx.current_exp_id).strip()
    if target_id not in ctx.lineage:
        return fail(ctx, "UNKNOWN_EXP_ID", f"Unknown exp_id '{target_id}'.")
    node = ctx.lineage[target_id]

    if mode == "l1":
        if target_id != ctx.current_exp_id:
            # The check runs on the files in the workspace, so its result would be recorded for the wrong code.
            return fail(
                ctx,
                "STALE_WORKSPACE",
                f"The workspace holds {ctx.current_exp_id}, not {target_id}. "
                f"Run rollback_or_finish(mode='rollback', target_exp_id='{target_id}') first.",
            )
        if ctx.l1_retries_used >= max(1, ctx.max_l1_retries):  # without retries there is still the first check
            node.failure_tag = FailureTag.BUDGET_EXHAUSTED.value
            return fail(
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
            return fail(ctx, "AST_SYNTAX_ERROR", ast_err, failure_tag=FailureTag.L1_SYNTAX_SHAPE)

        # 2) Pluggable M6 contract / forward-backward shape / NaN / param-budget verifier
        details: Dict[str, Any] = {"ast_ok": True}
        if ctx.l1_verifier is not None:
            passed, v_info = check_and_restore(ctx, ctx.l1_verifier, node)
            details.update(v_info or {})
            if not passed:
                node.l1_passed = False
                tag = _tag_of(details.get("failure_tag"), FailureTag.L1_SYNTAX_SHAPE)
                node.failure_tag = tag.value
                msg = truncate_traceback(str(details.get("message", "L1 contract verification failed.")))
                return fail(ctx, "L1_CONTRACT_FAILED", msg, failure_tag=tag, extra={"details": details})

        node.l1_passed = True
        node.failure_tag = None
        return ToolResponse(
            ok=True,
            result={"exp_id": target_id, "mode": "l1", "l1_passed": True, "details": details},
            trajectory_budget=ctx.budget(),
        )

    if mode in ("l2", "l2_hpo"):
        if not node.l1_passed:
            return fail(
                ctx,
                "L1_REQUIRED_BEFORE_L2",
                f"{target_id} has not passed L1 verification yet. Run verify_and_run(mode='l1') first.",
                failure_tag=FailureTag.L1_SYNTAX_SHAPE,
            )
        if mode == "l2_hpo":
            return _run_hpo(ctx, node, hpo_space)
        if ctx.used_trials >= ctx.max_trials:
            node.failure_tag = FailureTag.BUDGET_EXHAUSTED.value
            return fail(
                ctx,
                "TRIAL_BUDGET_EXHAUSTED",
                f"Trial budget exhausted ({ctx.used_trials}/{ctx.max_trials}). Call rollback_or_finish(mode='finish').",
                failure_tag=FailureTag.BUDGET_EXHAUSTED,
            )
        if node.delta_gain is not None:
            tunable = ctx.allow_hpo and ctx.hpo_tuner is not None and not node.hpo_done
            tuning = ", or verify_and_run(mode='l2_hpo', ...) to tune it" if tunable else ""
            return fail(
                ctx,
                "ALREADY_SCORED",
                f"{target_id} already has an L2 score (delta_gain {node.delta_gain:+.4f}); the same code would score the same. "
                f"No trial was charged. Use apply_patch to create a new version first{tuning}.",
            )
        if target_id != ctx.current_exp_id:
            # Training uses the files in the workspace, so the score would be recorded for the wrong code.
            return fail(
                ctx,
                "STALE_WORKSPACE",
                f"The workspace holds {ctx.current_exp_id}, not {target_id}. No trial was charged. "
                f"Run rollback_or_finish(mode='rollback', target_exp_id='{target_id}') first.",
            )
        if ctx.l2_verifier is None:
            return fail(ctx, "L2_VERIFIER_NOT_CONFIGURED", "No L2 proxy runner is attached to ToolContext.")

        ctx.used_trials += 1
        ctx.n_l2_runs += 1
        node.gain_to_beat = ctx.gain_to_beat(target_id)
        ok_run, l2_info = check_and_restore(ctx, ctx.l2_verifier, node)
        _record_run_files(node, l2_info)
        if not ok_run:
            msg = truncate_traceback(str(l2_info.get("message", "L2 proxy training failed.")))
            tag = _tag_of(l2_info.get("failure_tag"), FailureTag.L1_NAN_BUDGET)
            node.failure_tag = tag.value
            return fail(ctx, "L2_RUN_FAILED", msg, failure_tag=tag, extra={"details": l2_info})

        return ToolResponse(
            ok=True,
            result={"exp_id": target_id, "mode": "l2", **_record_l2(ctx, node, l2_info)},
            trajectory_budget=ctx.budget(),
        )

    # mode == "l3"
    if not ctx.allow_l3:
        return fail(
            ctx,
            "L3_DISABLED",
            "mode='l3' full evaluation is disabled in fast sandbox / RL rollout mode.",
        )
    if not node.l1_passed:
        return fail(
            ctx,
            "L1_REQUIRED_BEFORE_L3",
            f"{target_id} must pass L1 verification before L3 full evaluation.",
            failure_tag=FailureTag.L1_SYNTAX_SHAPE,
        )
    if ctx.l3_verifier is None:
        return fail(ctx, "L3_VERIFIER_NOT_CONFIGURED", "No L3 full evaluator is attached to ToolContext.")

    ok_run, l3_info = ctx.l3_verifier(ctx.workspace_root, node)
    if not ok_run:
        msg = truncate_traceback(str(l3_info.get("message", "L3 full evaluation failed.")))
        return fail(ctx, "L3_RUN_FAILED", msg, failure_tag=FailureTag.L1_NAN_BUDGET)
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
        return fail(ctx, "INVALID_MODE", f"mode must be 'rollback' or 'finish', got '{mode}'.")
    if not isinstance(summary, str) or len(summary.strip()) < 5:
        return fail(ctx, "INVALID_SUMMARY", "summary must be at least 5 characters.")

    if mode == "rollback":
        ok, msg = ctx.restore_snapshot(target_exp_id)
        if not ok:
            return fail(ctx, "ROLLBACK_FAILED", msg)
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
        return fail(ctx, "UNKNOWN_EXP_ID", f"Cannot finish with unknown target_exp_id '{target_exp_id}'.")
    node = ctx.lineage[target_exp_id]
    if node.parent_exp_id is not None and (not node.l1_passed or node.delta_gain is None):
        scored = [exp_id for exp_id, other in ctx.lineage.items() if other.parent_exp_id is None or other.delta_gain is not None]
        advice = "Run verify_and_run(mode='l1') and verify_and_run(mode='l2') on it first, or finish" if ctx.used_trials < ctx.max_trials else "Finish"
        return fail(ctx, "L2_REQUIRED_BEFORE_FINISH", f"{target_exp_id} has not passed both L1 and L2. {advice} with one of {scored}.")
    if ctx.used_trials == 0:
        return fail(ctx, "NO_TRIAL_YET", "No trial was run yet. Change the model with apply_patch, then complete at least one "
                                          "verify_and_run(mode='l1') and verify_and_run(mode='l2') before you finish.")
    if target_exp_id != ctx.current_exp_id:
        ok, msg = ctx.restore_snapshot(target_exp_id)
        if not ok:
            return fail(ctx, "FINISH_RESTORE_FAILED", msg)

    ctx.finished = True
    ctx.final_exp_id = target_exp_id
    ctx.final_summary = summary.strip()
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
