"""What a training run left behind: ``train.log`` and ``trainer_state.json``, reduced to what is worth reading.

Code of the model wrote these files, so they are read with limits and never through a link.
"""

from __future__ import annotations

import json
import math
import os
import re
import statistics
import stat
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

LOG_FILE, STATE_FILE = "train.log", "trainer_state.json"
MILESTONES = 8
_HEAD_BYTES, _TAIL_BYTES = 1_000_000, 3_000_000
_MAX_STATE_BYTES = 16_000_000
_MAX_LINE_CHARS = 2000

_ESCAPE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_PROGRESS = re.compile(
    r"(?:[^|\[\]{}]{0,60}: {0,4})? {0,4}\d{1,3}%\|[^|]{0,300}\|[^\[]{0,60}\[[^\]]{0,300}\]"  # 10%|# | 1/10 [00:01<00:09, 1.1it/s]
    r"|(?:[^|\[\]{}]{0,60}: {0,4})?\b\d+(?:it|ba| \w+)? \[\d+:\d\d[^\]]{0,100}\]")  # 3it [00:01, 2.9it/s]
_REPEATED = re.compile(r" \(x(\d+)\)$")

_NAMES = {"loss": "train_loss", "train_loss": "train_loss", "eval_loss": "eval_loss", "val_loss": "eval_loss", "valid_loss": "eval_loss",
          "grad_norm": "grad_norm", "learning_rate": "lr", "lr": "lr", "epoch": "epoch", "step": "step", "global_step": "step"}
_METRIC = re.compile(rf"\b({'|'.join(_NAMES)})\b['\"]?\s*[:=]\s*['\"]?([-+]?(?:\d+\.?\d*(?:[eE][-+]?\d+)?|\.\d+|nan|inf)\b)", re.IGNORECASE)
_TRAIN_COLUMNS = ("train_loss", "grad_norm", "lr")

_WARNING = re.compile(r"\b[A-Za-z]*Warning\b:|\bWARNING\b|\b[Ww]arning:")
_ERROR = re.compile(r"\b[A-Za-z_]*(?:Error|Exception)(?::|$)|\b(?:ERROR|CRITICAL|FATAL)\b")
_SOURCE_LINE = re.compile(r"\s*(?:warnings\.warn\(|raise )")  # the code line that Python prints below a warning or in a traceback
_VARIABLE = re.compile(r"0x[0-9a-fA-F]+|\d+")

Row = Dict[str, float]


# -- files -----------------------------------------------------------------------------------------


def locate_run_files(run_dir: Union[str, Path, None], log_path: Union[str, Path, None]) -> Dict[str, str]:
    """The log and the last trainer state of a run by file name, as paths without links that lie below ``run_dir``."""
    if not run_dir:
        return {}
    given = os.path.abspath(run_dir)
    root = os.path.join(os.path.realpath(os.path.dirname(given)), os.path.basename(given))
    found = {}
    if log_path:
        found[LOG_FILE] = os.path.normpath(os.path.join(root, os.path.relpath(os.path.abspath(log_path), given)))

    def step(path: str) -> int:
        number = os.path.basename(os.path.dirname(path)).rpartition("-")[2]
        return int(number) if number.isdecimal() else -1

    states = [os.path.join(parent, STATE_FILE) for parent, _, files in os.walk(os.path.join(root, "train")) if STATE_FILE in files]
    if states:
        found[STATE_FILE] = max(states, key=step)  # that of the last checkpoint holds the whole history
    return {name: path for name, path in found.items() if path.startswith(root + os.sep) and _open(path, probe=True) is not None}


def _open(path: str, probe: bool = False) -> Optional[int]:
    """A descriptor of a regular file (0 for a probe); None for anything else, like a pipe or a file behind a link."""
    if os.path.realpath(path) != path:
        return None
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except (OSError, ValueError):
        return None
    regular = stat.S_ISREG(os.fstat(descriptor).st_mode)
    if regular and not probe:
        return descriptor
    os.close(descriptor)
    return 0 if regular else None


def read_log(path: Optional[str]) -> Optional[List[str]]:
    """The cleaned lines of a log; of a huge one, its beginning and its end. None if there is no such file."""
    descriptor = _open(path) if path else None
    if descriptor is None:
        return None
    try:
        with os.fdopen(descriptor, "rb") as file:
            size = os.fstat(file.fileno()).st_size
            if size <= _HEAD_BYTES + _TAIL_BYTES:
                data = file.read(_HEAD_BYTES + _TAIL_BYTES)
            else:
                data = file.read(_HEAD_BYTES)
                file.seek(-_TAIL_BYTES, os.SEEK_END)
                data += f"\n... ({size - _HEAD_BYTES - _TAIL_BYTES} bytes left out) ...\n".encode() + file.read(_TAIL_BYTES)
    except OSError:
        return None
    return clean_lines(data.decode("utf-8", errors="replace"))


def read_state(path: Optional[str]) -> List[Row]:
    """The rows of a trainer state's ``log_history``; none if it is unusable."""
    descriptor = _open(path) if path else None
    if descriptor is None:
        return []
    try:
        with os.fdopen(descriptor, "rb") as file:
            data = file.read(_MAX_STATE_BYTES + 1)
        history = json.loads(data)["log_history"] if len(data) <= _MAX_STATE_BYTES else []
    except (OSError, ValueError, TypeError, KeyError, RecursionError):
        return []
    entries = [entry for entry in history if isinstance(entry, Mapping)] if isinstance(history, list) else []
    rows = []
    for entry in entries:
        if "loss" not in entry and "train_loss" in entry and len(entries) > 1:
            continue  # the mean over the whole run, which Hugging Face appends
        row = {_NAMES[key]: value for key, value in entry.items() if key in _NAMES and isinstance(value, (int, float)) and not isinstance(value, bool)}
        if _is_measured(row):
            rows.append(row)
    return rows


def portable(log_path: Optional[str], state_path: Optional[str]) -> Dict[str, str]:
    """What the functions above read of a run, as small files to store where the run directory will not last."""
    files = {}
    lines, rows = read_log(log_path), read_state(state_path)
    if lines is not None:
        text = "\n".join(lines)
        files[LOG_FILE] = text if len(text) <= 400_000 else f"{text[:100_000]}\n...\n{text[-300_000:]}"
    if rows:
        names = {"train_loss": "loss", "lr": "learning_rate"}
        files[STATE_FILE] = json.dumps({"log_history": [{names.get(name, name): value for name, value in row.items()} for row in rows]})
    return files


# -- content ---------------------------------------------------------------------------------------


def clean_lines(text: str) -> List[str]:
    """Without progress bars, terminal codes and empty lines; equal lines in a row become one with ``(xN)``."""
    lines: List[str] = []
    counts: List[int] = []
    for raw in re.split(r"[\r\n]+", text):
        line = _ESCAPE.sub("", raw[: 2 * _MAX_LINE_CHARS])
        if "[" in line:
            line = _PROGRESS.sub("", line)
        line = _CONTROL.sub("", line).rstrip()[:_MAX_LINE_CHARS]
        if not line:
            continue
        if lines and lines[-1] == line:
            counts[-1] += 1
        else:
            lines.append(line)
            counts.append(1)
    return [line if count == 1 else f"{line} (x{count})" for line, count in zip(lines, counts)]


def metric_rows(lines: Sequence[str]) -> List[Row]:
    """One row for each line that reports a loss, gradient norm or learning rate."""
    rows = []
    for line in lines:
        if "train_runtime" in line:  # its train_loss is the mean over the whole run
            continue
        row: Row = {_NAMES[name.lower()]: float(value) for name, value in _METRIC.findall(line)}
        if _is_measured(row):
            rows.append(row)
    return rows


def _is_measured(row: Row) -> bool:
    return "eval_loss" in row or any(name in row for name in _TRAIN_COLUMNS)


def messages(lines: Sequence[str], context: int = 2) -> List[Dict[str, Any]]:
    """Warnings and errors in order of appearance. Those that differ only in numbers are one, with their ``count``."""
    groups: Dict[str, Dict[str, Any]] = {}
    for i, line in enumerate(lines):
        kind = "error" if _ERROR.search(line) else "warning" if _WARNING.search(line) else None
        if kind is None or _SOURCE_LINE.match(line):
            continue
        repeated = _REPEATED.search(line)
        text = line[: repeated.start()] if repeated else line
        group = groups.setdefault(_VARIABLE.sub("#", text), {
            "kind": kind, "count": 0, "text": text.strip(),
            "context": [*lines[max(0, i - context) : i], *lines[i + 1 : i + 1 + context]]})
        group["count"] += int(repeated[1]) if repeated else 1
    return list(groups.values())


def grad_spikes(rows: Sequence[Row]) -> List[Row]:
    """Rows whose gradient norm is not finite, or more than five times the median."""
    finite = [row["grad_norm"] for row in rows if math.isfinite(row.get("grad_norm", math.nan))]
    limit = 5 * statistics.median(finite) if len(finite) >= 4 else math.inf
    return [row for row in rows if "grad_norm" in row and (not math.isfinite(row["grad_norm"]) or row["grad_norm"] > limit > 0)]


def curves(rows: Sequence[Row], limit: int = MILESTONES) -> Dict[str, Dict[str, List[Any]]]:
    """``train`` and ``eval`` as columns, at up to ``limit`` equidistant rows with the first and the last."""
    parts = {"train": [row for row in rows if any(name in row for name in _TRAIN_COLUMNS)], "eval": [row for row in rows if "eval_loss" in row]}
    names = {"train": _TRAIN_COLUMNS, "eval": ("eval_loss",)}
    return {part: _columns(found, names[part], limit) for part, found in parts.items() if found}


def _columns(rows: Sequence[Row], names: Sequence[str], limit: int) -> Dict[str, List[Any]]:
    count = min(limit, len(rows))
    chosen = [rows[round(i * (len(rows) - 1) / max(1, count - 1))] for i in range(count)]
    position = next((name for name in ("step", "epoch") if all(name in row for row in chosen)), None)
    shown = [*([position] if position else []), *(name for name in names if any(name in row for row in chosen))]
    return {name: [_number(row[name]) if name in row else "-" for row in chosen] for name in shown}


def _number(value: float) -> Union[int, float, str]:
    """JSON has neither NaN nor infinity, and more than four digits tell nothing here."""
    if not math.isfinite(value):
        return str(float(value))
    return int(value) if value == int(value) and abs(value) < 1e15 else float(f"{value:.4g}")


def facts(rows: Sequence[Row], lines: Optional[Sequence[str]]) -> Dict[str, int]:
    """How much there is to look at."""
    kinds = [item["kind"] for item in messages(lines or ())]
    return {"warnings": kinds.count("warning"), "errors": kinds.count("error"), "grad_spikes": len(grad_spikes(rows))}


def training_log_summary(run_dir: Union[str, Path, None], log_path: Union[str, Path, None]) -> Optional[Dict[str, Any]]:
    """The course of a training in a few numbers, for the diagnosis; None without a readable file."""
    files = locate_run_files(run_dir, log_path)
    lines = read_log(files.get(LOG_FILE))
    rows = read_state(files.get(STATE_FILE)) or metric_rows(lines or ())
    if lines is None and not rows:
        return None
    parts, counts = curves(rows), facts(rows, lines)
    summary: Dict[str, Any] = {}
    if "train" in parts:
        summary["milestones"] = parts["train"]
    if "eval" in parts:
        summary["eval_milestones"] = parts["eval"]
    if lines is not None:
        summary.update(warnings_count=counts["warnings"], errors_count=counts["errors"])
    if spikes := grad_spikes(rows):
        largest = sorted(spikes, key=lambda row: -row["grad_norm"] if math.isfinite(row["grad_norm"]) else -math.inf)[:3]
        summary["grad_spikes"] = {"count": len(spikes), "largest": [
            {name: _number(row[name]) for name in ("step", "epoch", "grad_norm") if name in row and not (name == "epoch" and "step" in row)}
            for row in largest]}
    return summary
