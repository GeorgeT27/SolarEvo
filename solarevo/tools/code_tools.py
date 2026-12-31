"""Tools that read, search and edit the files of the workspace."""

from __future__ import annotations

import difflib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .code_outline import build_code_outline
from .common import ToolSpec, clip_lines, fail, fail_path, function_schema
from .context import MAX_LISTED_BYTES, ExperimentNode, ToolContext
from .protocol import ActionType, FailureTag, Region, ToolResponse, truncate_traceback
from .text_search import PatternError, match_lines

MAX_READ_LINES = 120


def read_code(ctx: ToolContext, *, path: str, start_line: int, end_line: int) -> ToolResponse:
    """Tool 2: Read a bounded line slice (<=120 lines) from an allowlisted file."""
    if not isinstance(start_line, int) or not isinstance(end_line, int) or start_line < 1 or end_line < start_line:
        return fail(ctx, "INVALID_LINE_RANGE", "start_line and end_line must be positive integers with start_line <= end_line.")
    if (end_line - start_line + 1) > MAX_READ_LINES:
        return fail(
            ctx,
            "LINE_RANGE_TOO_LARGE",
            f"Requested {end_line - start_line + 1} lines; max allowed per call is {MAX_READ_LINES}.",
        )

    resolved, err_msg = ctx.resolve_safe_path(path, for_write=False)
    if err_msg or resolved is None:
        return fail_path(ctx, "READ_FORBIDDEN", err_msg or "Invalid path.", path)
    if not resolved.exists() or not resolved.is_file():
        return fail_path(ctx, "FILE_NOT_FOUND", f"File does not exist: {path}", path)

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
        return fail(
            ctx,
            "INVALID_ACTION_TYPE",
            f"action_type must be 'Follow-up' or 'Composition', got '{action_type}'.",
        )
    if not isinstance(hypothesis, str) or len(hypothesis.strip()) < 10:
        return fail(
            ctx,
            "MISSING_HYPOTHESIS",
            "hypothesis must be a concrete mechanism rationale (>= 10 characters).",
            failure_tag=FailureTag.HYPOTHESIS_MISMATCH,
        )
    if mode not in ("replace_block", "write_file"):
        return fail(ctx, "INVALID_MODE", f"mode must be 'replace_block' or 'write_file', got '{mode}'.")

    regions = [region.value for region in Region]
    if target_region is not None and target_region not in regions:
        return fail(ctx, "INVALID_TARGET_REGION", f"target_region must be one of {regions}, got '{target_region}'.")

    resolved, err_msg = ctx.resolve_safe_path(file_path, for_write=True)
    if err_msg or resolved is None:
        return fail_path(ctx, "WRITE_FORBIDDEN", err_msg or "Write denied.", file_path)

    exists = resolved.exists()
    if exists and not resolved.is_file():  # model code may have left a pipe there, and reading one never ends
        return fail_path(ctx, "WRITE_FORBIDDEN", f"Not a regular file: {file_path}", file_path)
    old_text = resolved.read_text(encoding="utf-8") if exists else ""

    if mode == "replace_block":
        if not exists:
            return fail_path(ctx, "FILE_NOT_FOUND", f"Cannot replace_block on missing file: {file_path}", file_path)
        if not target_block:
            return fail(ctx, "MISSING_TARGET_BLOCK", "target_block is required when mode='replace_block'.")
        count = old_text.count(target_block)
        if count == 0:
            total_lines = len(old_text.splitlines())
            extra: Dict[str, Any] = {"total_lines": total_lines, "hint": "Use read_code on the relevant line range first."}
            rel = resolved.relative_to(ctx.workspace_root).as_posix()
            if outline := build_code_outline(ctx.workspace_root, [(rel, total_lines)]):
                extra["outline"] = outline
            return fail(ctx, "TARGET_NOT_FOUND", "target_block not found verbatim in file.", extra=extra)
        if count > 1:
            return fail(
                ctx,
                "TARGET_AMBIGUOUS",
                f"target_block matched {count} times; provide more surrounding lines for a unique match.",
            )
        new_text = old_text.replace(target_block, replacement, 1)
    else:
        new_text = replacement
    if exists and new_text == old_text:
        return fail(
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


_MAX_HITS, _MAX_HITS_WITH_CONTEXT, _MAX_SEARCH_CHARS = 30, 10, 6000


def search_code(ctx: ToolContext, *, pattern: str, path: Optional[str] = None) -> ToolResponse:
    place = path if path is not None else ctx.model_dir or "forecast_backbones/"
    resolved, err_msg = _search_root(ctx, place)
    if err_msg or resolved is None:
        return fail_path(ctx, "READ_FORBIDDEN", err_msg or "Invalid path.", place)
    if not resolved.is_dir() and not resolved.is_file():
        return fail_path(ctx, "FILE_NOT_FOUND", f"No such file or directory: {place}", place)

    if resolved.is_dir():
        candidates = [name for name, _ in ctx.list_files(resolved.relative_to(ctx.workspace_root).as_posix() + "/")]
    else:
        candidates = [resolved.relative_to(ctx.workspace_root).as_posix()]
    lines: List[Tuple[str, int, str]] = []  # file, number, text
    for name in candidates:
        file, _ = ctx.resolve_safe_path(name, for_write=False)
        if file is not None and file.stat().st_size <= MAX_LISTED_BYTES:
            lines += [(name, i, text) for i, text in enumerate(file.read_text(encoding="utf-8", errors="replace").splitlines(), 1)]
    try:
        hits = match_lines(pattern, [text for _, _, text in lines])
    except PatternError as exc:
        return fail(ctx, "INVALID_PATTERN", str(exc))

    shown = {i: ":" for i in hits[:_MAX_HITS]}
    if len(hits) <= _MAX_HITS_WITH_CONTEXT:
        for i in hits:
            for near in (i - 1, i + 1):
                if 0 <= near < len(lines) and lines[near][0] == lines[i][0] and lines[near][2].strip():
                    shown.setdefault(near, "-")
    text = [f"{lines[i][0]}{mark}{lines[i][1]}{mark} {lines[i][2]}" for i, mark in sorted(shown.items())]
    result = {"path": place, "total_matches": len(hits), "content": "\n".join(clip_lines(text, len(text), _MAX_SEARCH_CHARS, 200))}
    return ToolResponse(ok=True, result=result, trajectory_budget=ctx.budget())


def _search_root(ctx: ToolContext, path: str) -> Tuple[Optional[Path], Optional[str]]:
    """As ``resolve_safe_path``, but a readable directory such as ``docs/`` can be named itself."""
    resolved, err_msg = ctx.resolve_safe_path(path, for_write=False)
    directory = path.strip().replace("\\", "/").rstrip("/") + "/"
    if resolved is None and directory in ctx.read_allow_prefixes and not (ctx.workspace_root / directory).is_symlink():
        return ctx.workspace_root / directory, None
    return resolved, err_msg


SEARCH_CODE = ToolSpec(
    "search_code",
    function_schema("search_code", "Find lines in the code by text or regular expression, any case.", {
        "pattern": {"type": "string"},
        "path": {"type": "string", "description": "File or directory: the model directory (default), interfaces/ or docs/."},
    }, ["pattern"]),
    search_code,
    prompt_hint="search_code finds the lines that mention a name, so that read_code can start at the right place.",
)
