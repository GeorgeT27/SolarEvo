"""Implementation of SolarEvo's 5 controlled atomic tools and dispatcher.

Tools:
1. get_diagnosis(exp_id, section="summary")
2. read_code(path, start_line, end_line)
3. apply_patch(file_path, mode, action_type, hypothesis, replacement, target_block=None, target_region=None)
4. verify_and_run(mode, exp_id=None, hpo_space=None)
5. rollback_or_finish(mode, target_exp_id, summary)
"""

from __future__ import annotations

import ast
import difflib
import json
import os
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .code_outline import build_code_outline
from .context import CONFIG_FILE, SCORE_FIELDS, ExperimentNode, HpoSpaceError, ToolContext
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
MAX_LISTED_FILES = 40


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


def describe_files(files: Sequence[Tuple[str, int]]) -> List[str]:
    """One entry per file, for prompts and errors; long lists are cut."""
    shown = [f"{path} ({lines} lines)" for path, lines in files[:MAX_LISTED_FILES]]
    return shown + ([f"... and {len(files) - MAX_LISTED_FILES} more"] if len(files) > MAX_LISTED_FILES else [])


def _similar(wanted: str, files: Sequence[Tuple[str, int]]) -> List[str]:
    """Up to three files whose names resemble that of ``wanted``, the best first."""
    guess = PurePosixPath(wanted.lower())
    name, stem = guess.name, guess.stem
    yaml = (".yaml", ".yml")
    kind = yaml if guess.suffix in yaml else (guess.suffix,) if guess.suffix in (".py", ".md") else None

    def score(path: str) -> float:
        other = PurePosixPath(path)
        if kind and other.suffix not in kind:
            return 0.0
        if len(guess.parts) > 1 and PurePosixPath(path.lower()).parts[-2:] == guess.parts[-2:]:
            return 4.0
        if kind == yaml and stem.startswith("config") and path.endswith(f"/{CONFIG_FILE}"):
            return 3.0  # the one that training reads, whatever other config.yaml there is
        if other.name.lower() == name:
            return 2.0
        contained = len(stem) >= 4 and stem in other.stem.lower()
        return max(0.9 * contained, difflib.SequenceMatcher(None, stem, other.stem.lower()).ratio())

    ranked = sorted(((score(path), path) for path, _ in files), key=lambda item: -item[0])
    return [path for value, path in ranked if value >= 0.75][:3]


def _fail_path(ctx: ToolContext, code: str, message: str, path: str) -> ToolResponse:
    """A wrong path is answered with the right ones: there is no tool to list files."""
    cleaned = path.strip().replace("\\", "/")
    top = cleaned.split("/", 1)[0] + "/"
    readable = [prefix for prefix in ctx.read_allow_prefixes if prefix == top != "forecast_backbones/"]
    directory = readable[0] if code == "FILE_NOT_FOUND" and readable else ctx.model_dir
    files = ctx.list_files(directory) if directory else []
    extra: Dict[str, Any] = {"model_dir": ctx.model_dir} if ctx.model_dir else {}
    # An existing file was not mistyped, it is off limits. Nothing is said about files outside the workspace.
    target = os.path.realpath(ctx.workspace_root / cleaned)
    if not (target.startswith(f"{ctx.workspace_root}{os.sep}") and os.path.isfile(target)):
        if similar := _similar(cleaned, files):
            extra["did_you_mean"] = similar
    if files:
        extra["files"] = describe_files(files)
    return _fail(ctx, code, message, extra=extra)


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
        return _fail_path(ctx, "READ_FORBIDDEN", err_msg or "Invalid path.", path)
    if not resolved.exists() or not resolved.is_file():
        return _fail_path(ctx, "FILE_NOT_FOUND", f"File does not exist: {path}", path)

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
        return _fail_path(ctx, "WRITE_FORBIDDEN", err_msg or "Write denied.", file_path)

    exists = resolved.exists()
    if exists and not resolved.is_file():  # model code may have left a pipe there, and reading one never ends
        return _fail_path(ctx, "WRITE_FORBIDDEN", f"Not a regular file: {file_path}", file_path)
    old_text = resolved.read_text(encoding="utf-8") if exists else ""

    if mode == "replace_block":
        if not exists:
            return _fail_path(ctx, "FILE_NOT_FOUND", f"Cannot replace_block on missing file: {file_path}", file_path)
        if not target_block:
            return _fail(ctx, "MISSING_TARGET_BLOCK", "target_block is required when mode='replace_block'.")
        count = old_text.count(target_block)
        if count == 0:
            total_lines = len(old_text.splitlines())
            extra: Dict[str, Any] = {"total_lines": total_lines, "hint": "Use read_code on the relevant line range first."}
            rel = resolved.relative_to(ctx.workspace_root).as_posix()
            if outline := build_code_outline(ctx.workspace_root, [(rel, total_lines)]):
                extra["outline"] = outline
            return _fail(ctx, "TARGET_NOT_FOUND", "target_block not found verbatim in file.", extra=extra)
        if count > 1:
            return _fail(
                ctx,
                "TARGET_AMBIGUOUS",
                f"target_block matched {count} times; provide more surrounding lines for a unique match.",
            )
        new_text = old_text.replace(target_block, replacement, 1)
    else:
        new_text = replacement
    if exists and new_text == old_text:
        return _fail(
            ctx,
            "NO_OP_PATCH",
            f"The patch leaves {file_path} exactly as it is, so no new version was created. "
            "Change the code, or go on with verify_and_run for the current version.",
        )

    resolved.parent.mkdir(parents=True, exist_ok=True)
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
        return _fail(ctx, "HPO_DISABLED", "mode='l2_hpo' is not available in this episode. Use apply_patch and mode='l2'.")
    if node.exp_id != ctx.current_exp_id:
        return _fail(
            ctx,
            "STALE_WORKSPACE",
            f"The workspace holds {ctx.current_exp_id}, not {node.exp_id}. "
            f"Run rollback_or_finish(mode='rollback', target_exp_id='{node.exp_id}') first.",
        )
    if node.hpo_done:
        return _fail(
            ctx,
            "HPO_ALREADY_DONE",
            f"{node.exp_id} was already tuned; no trial was charged. Change the model with apply_patch, "
            "or roll back to a version that was not tuned yet.",
        )
    if node.parent_exp_id is not None and node.delta_gain is None:
        # Without its own score, the gain of the change and the gain of the tuning could not be told apart.
        return _fail(ctx, "L2_REQUIRED_BEFORE_HPO", f"{node.exp_id} has no L2 score yet. Run verify_and_run(mode='l2') first.")
    remaining = ctx.max_trials - ctx.used_trials
    if remaining <= 0:
        return _fail(
            ctx,
            "TRIAL_BUDGET_EXHAUSTED",
            f"Trial budget exhausted ({ctx.used_trials}/{ctx.max_trials}). Call rollback_or_finish(mode='finish').",
            failure_tag=FailureTag.BUDGET_EXHAUSTED,
        )
    if remaining < ctx.hpo_trial_cost:
        return _fail(ctx, "HPO_BUDGET_TOO_SMALL", f"mode='l2_hpo' costs {ctx.hpo_trial_cost} trials; {remaining} remain.")
    if not space:
        return _fail(ctx, "INVALID_HPO_SPACE", "mode='l2_hpo' needs hpo_space, e.g. {\"train.lr\": {\"low\": 5e-5, \"high\": 5e-4, \"log\": true}}.")
    try:
        plan = ctx.hpo_tuner.plan(ctx.workspace_root, node, space)
    except HpoSpaceError as exc:
        return _fail(ctx, "INVALID_HPO_SPACE", str(exc))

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
        return _fail(ctx, "L2_HPO_FAILED", msg, failure_tag=tag, extra={**names, **trials})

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


def _check_and_restore(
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
        return _fail(ctx, "INVALID_MODE", f"mode must be 'l1', 'l2', 'l2_hpo' or 'l3', got '{mode}'.")
    if hpo_space is not None and mode != "l2_hpo":
        return _fail(ctx, "INVALID_ARG", "hpo_space is only valid with mode='l2_hpo'.")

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
            passed, v_info = _check_and_restore(ctx, ctx.l1_verifier, node)
            details.update(v_info or {})
            if not passed:
                node.l1_passed = False
                tag = _tag_of(details.get("failure_tag"), FailureTag.L1_SYNTAX_SHAPE)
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

    if mode in ("l2", "l2_hpo"):
        if not node.l1_passed:
            return _fail(
                ctx,
                "L1_REQUIRED_BEFORE_L2",
                f"{target_id} has not passed L1 verification yet. Run verify_and_run(mode='l1') first.",
                failure_tag=FailureTag.L1_SYNTAX_SHAPE,
            )
        if mode == "l2_hpo":
            return _run_hpo(ctx, node, hpo_space)
        if ctx.used_trials >= ctx.max_trials:
            node.failure_tag = FailureTag.BUDGET_EXHAUSTED.value
            return _fail(
                ctx,
                "TRIAL_BUDGET_EXHAUSTED",
                f"Trial budget exhausted ({ctx.used_trials}/{ctx.max_trials}). Call rollback_or_finish(mode='finish').",
                failure_tag=FailureTag.BUDGET_EXHAUSTED,
            )
        if node.delta_gain is not None:
            tunable = ctx.allow_hpo and ctx.hpo_tuner is not None and not node.hpo_done
            tuning = ", or verify_and_run(mode='l2_hpo', ...) to tune it" if tunable else ""
            return _fail(
                ctx,
                "ALREADY_SCORED",
                f"{target_id} already has an L2 score (delta_gain {node.delta_gain:+.4f}); the same code would score the same. "
                f"No trial was charged. Use apply_patch to create a new version first{tuning}.",
            )
        if target_id != ctx.current_exp_id:
            # Training uses the files in the workspace, so the score would be recorded for the wrong code.
            return _fail(
                ctx,
                "STALE_WORKSPACE",
                f"The workspace holds {ctx.current_exp_id}, not {target_id}. No trial was charged. "
                f"Run rollback_or_finish(mode='rollback', target_exp_id='{target_id}') first.",
            )
        if ctx.l2_verifier is None:
            return _fail(ctx, "L2_VERIFIER_NOT_CONFIGURED", "No L2 proxy runner is attached to ToolContext.")

        ctx.used_trials += 1
        ctx.n_l2_runs += 1
        node.gain_to_beat = ctx.gain_to_beat(target_id)
        ok_run, l2_info = _check_and_restore(ctx, ctx.l2_verifier, node)
        if not ok_run:
            msg = truncate_traceback(str(l2_info.get("message", "L2 proxy training failed.")))
            tag = _tag_of(l2_info.get("failure_tag"), FailureTag.L1_NAN_BUDGET)
            node.failure_tag = tag.value
            return _fail(ctx, "L2_RUN_FAILED", msg, failure_tag=tag, extra={"details": l2_info})

        return ToolResponse(
            ok=True,
            result={"exp_id": target_id, "mode": "l2", **_record_l2(ctx, node, l2_info)},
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
    node = ctx.lineage[target_exp_id]
    if node.parent_exp_id is not None and (not node.l1_passed or node.delta_gain is None):
        scored = [exp_id for exp_id, other in ctx.lineage.items() if other.parent_exp_id is None or other.delta_gain is not None]
        advice = "Run verify_and_run(mode='l1') and verify_and_run(mode='l2') on it first, or finish" if ctx.used_trials < ctx.max_trials else "Finish"
        return _fail(ctx, "L2_REQUIRED_BEFORE_FINISH", f"{target_exp_id} has not passed both L1 and L2. {advice} with one of {scored}.")
    if ctx.used_trials == 0:
        return _fail(ctx, "NO_TRIAL_YET", "No trial was run yet. Change the model with apply_patch, then complete at least one "
                                          "verify_and_run(mode='l1') and verify_and_run(mode='l2') before you finish.")
    if target_exp_id != ctx.current_exp_id:
        ok, msg = ctx.restore_snapshot(target_exp_id)
        if not ok:
            return _fail(ctx, "FINISH_RESTORE_FAILED", msg)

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
