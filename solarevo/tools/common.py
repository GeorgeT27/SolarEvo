"""What the tools share: error envelopes, the answer to a wrong path, and host paths that the model must not see."""

from __future__ import annotations

import difflib
import os
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .context import CONFIG_FILE, ToolContext
from .protocol import FailureTag, ToolResponse

MAX_LISTED_FILES = 40


def fail(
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


def fail_path(ctx: ToolContext, code: str, message: str, path: str) -> ToolResponse:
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
    return fail(ctx, code, message, extra=extra)


def hide_roots(value: Any, ctx: ToolContext) -> Any:
    return _hide_root(_hide_root(value, ctx.workspace_root), ctx.snapshots_root)


def _hide_root(value: Any, root: Path) -> Any:
    """Make host paths in messages relative to the workspace, which is also how the tools want them."""
    if isinstance(value, str):
        return value.replace(f"{root}{os.sep}", "").replace(str(root), ".")
    if isinstance(value, dict):
        return {key: _hide_root(item, root) for key, item in value.items()}
    return [_hide_root(item, root) for item in value] if isinstance(value, (list, tuple)) else value
