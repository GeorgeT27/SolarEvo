"""Tools that look at the experiments so far: their diagnosis, training log, architecture and code changes."""

from __future__ import annotations

import ast
import difflib
import logging
import re
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

from .common import ToolSpec, clip_lines, fail, function_schema, hide_roots
from .context import CONFIG_FILE, CORE_FILES, MAX_LISTED_BYTES, ExperimentNode, SnapshotIntegrityError, ToolContext
from .protocol import DIAGNOSIS_SECTIONS, ToolResponse, diagnosis_sections
from .run_tools import check_and_restore
from .text_search import PatternError, match_lines
from .train_log import curves, facts, messages, metric_rows, read_log, read_state

logger = logging.getLogger(__name__)

_EXP_ID = {"type": "string"}


def _answer(ctx: ToolContext, result: Dict[str, Any]) -> ToolResponse:
    return ToolResponse(ok=True, result=result, trajectory_budget=ctx.budget())


def _unknown(ctx: ToolContext, exp_id: Any) -> ToolResponse:
    return fail(ctx, "UNKNOWN_EXP_ID", f"Unknown exp_id '{exp_id}'. Available: {list(ctx.lineage)}")


# -- diagnosis -------------------------------------------------------------------------------------


def get_diagnosis(ctx: ToolContext, *, exp_id: str, section: str = "summary") -> ToolResponse:
    """Tool 1: Read one section of the compact mechanism diagnosis of an experiment."""
    if not isinstance(exp_id, str) or not exp_id.strip():
        return fail(ctx, "INVALID_ARG", "exp_id must be a non-empty string.")
    exp_id = exp_id.strip()
    if exp_id not in ctx.diagnoses:
        return fail(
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
        return fail(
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
    if section == "summary" and exp_id in ctx.lineage and (drilldowns := _drilldowns(ctx.lineage[exp_id])):
        result["available_drilldowns"] = drilldowns
    return _answer(ctx, result)


def _drilldowns(node: ExperimentNode) -> Dict[str, Any]:
    """What else is recorded about a version. Facts only: whether it is worth a look is up to the model."""
    found: Dict[str, Any] = {}
    lines, rows = read_log(node.train_log_path), read_state(node.trainer_state_path)
    if lines is not None or rows:
        found["train_log"] = facts(rows or metric_rows(lines or ()), lines)
    if node.arch_summary:
        found["arch_trace"] = True
    return found


# -- training log ----------------------------------------------------------------------------------

_LOG_MODES = ("metrics_curve", "warnings_errors", "grep", "head", "tail")
_LOG_LIMITS = {"metrics_curve": (20, 40), "warnings_errors": (10, 20), "grep": (40, 40), "head": (50, 50), "tail": (50, 50)}  # default, most
_LOG_CHARS = 8000
_DIRECTORIES = re.compile(r"(?<![\w./])/(?:[^\s/'\":,;()\[\]<>|]+/)+")


def inspect_train_log(ctx: ToolContext, *, exp_id: str, mode: str, pattern: Optional[str] = None, limit: Optional[int] = None) -> ToolResponse:
    node = ctx.lineage.get(exp_id.strip())
    if node is None:
        return _unknown(ctx, exp_id)
    if mode not in _LOG_MODES:
        return fail(ctx, "INVALID_MODE", f"mode must be one of {list(_LOG_MODES)}, got '{mode}'.")
    if mode == "grep" and not (pattern or "").strip():
        return fail(ctx, "MISSING_PATTERN", "mode='grep' needs a pattern.")
    default, most = _LOG_LIMITS[mode]
    limit = max(1, min(default if limit is None else limit, most))
    lines, rows = read_log(node.train_log_path), read_state(node.trainer_state_path) if mode == "metrics_curve" else []
    if lines is None and not rows:
        return fail(ctx, "NO_TRAIN_LOG", f"There is no training log of {node.exp_id}; only L2 runs write one.")

    lines = lines or []
    result: Dict[str, Any] = {"exp_id": node.exp_id, "mode": mode}
    if mode == "metrics_curve":
        rows = rows or metric_rows(lines)
        parts = curves(rows, limit)
        if not parts:
            return fail(ctx, "NO_METRICS", f"The training log of {node.exp_id} reports no loss, gradient norm or learning rate.")
        result["logged_rows"] = len(rows)
        result.update({"curve" if part == "train" else "eval_curve": columns for part, columns in parts.items()})
    elif mode == "warnings_errors":
        groups = messages(lines)
        kinds = [group["kind"] for group in groups]
        result.update(warnings_count=kinds.count("warning"), errors_count=kinds.count("error"))
        errors_first = sorted(groups, key=lambda group: group["kind"] != "error")[:limit]
        budget, result["groups"] = _LOG_CHARS, []
        for group in errors_first:
            shown = {**group, "text": _public(ctx, group["text"])[:300], "context": [_public(ctx, line)[:200] for line in group["context"]]}
            budget -= len(str(shown))
            if budget < 0:
                break
            result["groups"].append(shown)
    else:
        found = lines
        if mode == "grep":
            try:
                found = [f"{i + 1}: {lines[i]}" for i in match_lines(pattern or "", lines)]
            except PatternError as exc:
                return fail(ctx, "INVALID_PATTERN", str(exc))
            result["total_matches"] = len(found)
        else:
            result["total_lines"] = len(lines)
        public = [_public(ctx, line) for line in (found[-limit:][::-1] if mode == "tail" else found[:limit])]
        kept = clip_lines(public, limit, _LOG_CHARS)
        result["content"] = "\n".join(kept[::-1] if mode == "tail" else kept)
    return _answer(ctx, result)


def _public(ctx: ToolContext, line: str) -> str:
    """Paths of the workspace relative to it, other absolute ones without their directories, which describe this machine."""
    return _DIRECTORIES.sub("", hide_roots(line, ctx))


INSPECT_TRAIN_LOG = ToolSpec(
    "inspect_train_log",
    function_schema("inspect_train_log", "Read the training log of an experiment that had an L2 run.", {
        "exp_id": _EXP_ID,
        "mode": {"type": "string", "enum": list(_LOG_MODES),
                 "description": "'metrics_curve': loss, gradient norm and learning rate by step; 'warnings_errors': each once, with context; "
                                "'grep': lines matching pattern, also what the model code printed; 'head'/'tail': first or last lines."},
        "pattern": {"type": "string", "description": "For 'grep': text or regular expression, any case."},
        "limit": {"type": "integer", "minimum": 1, "description": "Most points, messages or lines."},
    }, ["exp_id", "mode"]),
    inspect_train_log,
    prompt_hint="inspect_train_log shows the training curve, warnings and printed lines of a trained experiment.",
)


# -- architecture ----------------------------------------------------------------------------------

_MAX_CONFIG_BYTES = 100_000


def inspect_model_arch(ctx: ToolContext, *, exp_id: str) -> ToolResponse:
    """No code of the model runs in this process: what ran was recorded by the L1 child process, the rest is read from the source."""
    node = ctx.lineage.get(exp_id.strip())
    if node is None:
        return _unknown(ctx, exp_id)
    if node.arch_summary is None and node.l1_passed and ctx.l1_verifier is not None:
        _trace(ctx, node)
    files = ctx.snapshot_files(node.exp_id)
    if files is None:
        return fail(ctx, "SNAPSHOT_MISSING", f"The code of {node.exp_id} is no longer stored.")
    sources = {_in_model_dir(path): place for path, (_, place) in files.items()}
    traced = _traced_sections(node.arch_summary or {})
    classes = _class_lines(sources, with_modules=not traced)
    sections = [("Config", traced.get("config") or _flat_config(_yaml_config(sources))), *((title, traced[title]) for title in ("Modules", "Forward") if title in traced),
                ("Classes", classes)]
    text = "\n".join(f"{title}:\n" + "\n".join(clip_lines(lines, 40, 480, 160)) for title, lines in sections if lines)
    result: Dict[str, Any] = {"exp_id": node.exp_id, "source": "traced" if traced else "static", "architecture": text}
    if not traced:
        result["note"] = "Read from the source without running it" + ("." if node.l1_passed else "; this version has not passed L1.")
    return _answer(ctx, result)


def _trace(ctx: ToolContext, node: ExperimentNode) -> None:
    """Let the L1 check record the architecture of a version that passed before, then go back to the current one."""
    current, retries = ctx.current_exp_id, ctx.l1_retries_used
    try:
        restored, _ = ctx.restore_snapshot(node.exp_id)
        if restored:
            check_and_restore(ctx, ctx.l1_verifier, node)  # type: ignore[arg-type]
    except SnapshotIntegrityError:
        raise
    except Exception as exc:  # e.g. no torch: the static view remains
        logger.warning("No architecture trace of %s: %s", node.exp_id, exc)
    finally:
        restored, message = ctx.restore_snapshot(current)
        ctx.l1_retries_used = retries
        if node.arch_summary is None:
            node.arch_summary = {}
    if not restored:
        raise RuntimeError(message)


def _in_model_dir(path: str) -> str:
    """``forecast_backbones/exp_m6/a/b.py`` -> ``a/b.py``"""
    return "/".join(path.split("/")[2:]) or path


def _word(value: Any, limit: int = 60) -> str:
    return " ".join(str(value).split())[:limit]


def _traced_sections(trace: Mapping[str, Any]) -> Dict[str, List[str]]:
    """The record of the child process as lines. Code of the model could have written it, so nothing about it is assumed."""
    def rows(name: str, length: int) -> Iterator[List[Any]]:
        values = trace.get(name)
        return (row for row in (values if isinstance(values, list) else [])[:200] if isinstance(row, list) and len(row) == length)

    total = trace.get("total_params")
    total = total if isinstance(total, int) and total > 0 else 0
    modules = [f"{'  ' * _word(name).count('.')}{_word(name)} {_word(kind)} {_count(params)} {100 * params / max(total, params, 1):.0f}%"
               for name, kind, params in rows("modules", 3) if isinstance(params, int) and params >= 0]
    flow = [f"{_word(name)} {_word(kind)} {_word(before)} -> {_word(after)}" + (f" (x{calls})" if isinstance(calls, int) and calls > 1 else "")
            for name, kind, before, after, calls in rows("flow", 5)]
    if not modules and not flow:
        return {}
    sections = {"config": _flat_config(trace.get("config"))}
    if modules:
        sections["Modules"] = [f"{_word(trace.get('model_class'))} {_count(total)} parameters", *modules]
    if flow:
        sections["Forward"] = flow
    return sections


def _count(number: int) -> str:
    return f"{number / 1e6:.2f}M" if number >= 1e6 else f"{number / 1e3:.1f}K" if number >= 1e3 else str(number)


def _yaml_config(sources: Mapping[str, Path]) -> Any:
    path = sources.get(CONFIG_FILE)
    try:
        import yaml
    except ImportError:
        return None
    try:
        if path is None or path.stat().st_size > _MAX_CONFIG_BYTES:
            return None
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError, MemoryError, yaml.YAMLError):
        return None


def _flat_config(config: Any) -> List[str]:
    """``model.d_model=64`` and so on, a few per line, the sections model and train first."""
    if not isinstance(config, dict):
        return []

    def simple(value: Any) -> bool:
        return value is None or isinstance(value, (str, int, float))

    items = []
    for key, value in sorted(list(config.items())[:200], key=lambda item: ("model", "train").index(item[0]) if item[0] in ("model", "train") else 2):
        inner = list(value.items())[:60] if isinstance(value, dict) else [(None, value)]
        for name, item in inner:
            if simple(item) or (isinstance(item, list) and len(item) <= 6 and all(map(simple, item))):
                items.append(f"{_word(key, 40)}{'' if name is None else '.' + _word(name, 40)}={_word(item, 40)}")
    return [", ".join(items[i : i + 5]) for i in range(0, len(items), 5)]


def _class_lines(sources: Mapping[str, Path], with_modules: bool) -> List[str]:
    """Where each class is; without a trace also what its constructor assembles."""
    lines = []
    for name in sorted((name for name in sources if name.endswith(".py")), key=lambda name: (name not in CORE_FILES, name.count("/"), name)):
        try:
            if sources[name].stat().st_size > MAX_LISTED_BYTES:
                continue
            tree = ast.parse(sources[name].read_text(encoding="utf-8"))
            for item in tree.body:
                if isinstance(item, ast.ClassDef):
                    parts = _assembled(item) if with_modules else []
                    lines.append(f"{item.name} {name}:L{item.lineno}-L{item.end_lineno}" + (f": {', '.join(parts[:12])}" if parts else ""))
        except (OSError, SyntaxError, ValueError, RecursionError, MemoryError):
            lines.append(f"{name}: cannot be parsed")
    return lines


def _assembled(definition: ast.ClassDef) -> List[str]:
    init = next((item for item in definition.body if isinstance(item, ast.FunctionDef) and item.name == "__init__"), None)
    return [
        f"{target.attr} = {_word(ast.unparse(item.value.func), 40)}"
        for item in (ast.walk(init) if init else ())
        if isinstance(item, ast.Assign) and isinstance(item.value, ast.Call) and isinstance(item.value.func, (ast.Name, ast.Attribute))
        for target in item.targets
        if isinstance(target, ast.Attribute)
    ]


INSPECT_MODEL_ARCH = ToolSpec(
    "inspect_model_arch",
    function_schema("inspect_model_arch", "Show how the model of an experiment is built: effective config, submodules with parameters, tensor "
                    "shapes through forward, and the source lines of its classes.", {"exp_id": _EXP_ID}, ["exp_id"]),
    inspect_model_arch,
    prompt_hint="inspect_model_arch shows the submodules, parameter counts and tensor shapes of an experiment without reading its files.",
)


# -- changes ---------------------------------------------------------------------------------------

_DIFF_LINES, _DIFF_CHARS, _FILE_DIFF_LINES, _FILE_DIFF_CHARS = 200, 8000, 120, 5000
_MAX_DIFFED_LINES = 5000  # difflib takes minutes for longer files


def get_exp_diff(ctx: ToolContext, *, base_exp_id: str, target_exp_id: str) -> ToolResponse:
    names = base_exp_id.strip(), target_exp_id.strip()
    versions = []
    for exp_id in names:
        if exp_id not in ctx.lineage:
            return _unknown(ctx, exp_id)
        files = ctx.snapshot_files(exp_id)
        if files is None:
            return fail(ctx, "SNAPSHOT_MISSING", f"The code of {exp_id} is no longer stored.")
        versions.append(files)
    before, after = versions

    shown: List[str] = []
    changed: List[Dict[str, Any]] = []
    chars = _DIFF_CHARS
    for path in sorted(before.keys() | after.keys()):
        if before.get(path, ("",))[0] == after.get(path, ("",))[0]:
            continue
        old, new = _lines(before.get(path)), _lines(after.get(path))
        entry: Dict[str, Any] = {"path": path}
        changed.append(entry)
        if old is None or new is None:
            entry["not_shown"] = "binary or too long"
            continue
        diff = list(difflib.unified_diff(old, new, f"{names[0]}/{path}", f"{names[1]}/{path}", lineterm="", n=2))
        entry["added"] = sum(line.startswith("+") for line in diff[2:])
        entry["removed"] = sum(line.startswith("-") for line in diff[2:])
        kept = clip_lines(diff, min(_FILE_DIFF_LINES, _DIFF_LINES - len(shown)), min(_FILE_DIFF_CHARS, chars))
        if len(kept) < len(diff):
            entry["truncated"] = True
        shown += kept
        chars -= sum(len(line) + 1 for line in kept)
    return _answer(ctx, {"base_exp_id": names[0], "target_exp_id": names[1], "files": changed[:40], "unified_diff": "\n".join(shown)})


def _lines(file: Optional[Tuple[str, Path]]) -> Optional[Sequence[str]]:
    """No lines for a file that does not exist; None for one that cannot be compared."""
    if file is None:
        return []
    try:
        if file[1].stat().st_size > MAX_LISTED_BYTES:
            return None
        lines = file[1].read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return None
    return lines if len(lines) <= _MAX_DIFFED_LINES else None


GET_EXP_DIFF = ToolSpec(
    "get_exp_diff",
    function_schema("get_exp_diff", "Compare the code of any two experiments of this episode.",
                    {"base_exp_id": _EXP_ID, "target_exp_id": _EXP_ID}, ["base_exp_id", "target_exp_id"]),
    get_exp_diff,
    prompt_hint="get_exp_diff shows the code changes between any two experiments, also across branches.",
)
