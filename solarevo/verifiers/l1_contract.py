"""L1 verifier: checks in seconds, on CPU, that a patched model honours the training contract.

`make_l1_verifier(spec)` returns an `L1VerifierFn` for `ToolContext(l1_verifier=...)`. What a model
receives and must return is described by a `ContractSpec`; the engine itself knows no model. To check
another model, derive a spec: `dataclasses.replace(PV_UNIFIED_PRESET, input_columns=..., ...)`.
"""

from __future__ import annotations

import ast
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple, Union

from solarevo.tools.context import CONFIG_FILE, ExperimentNode, L1VerifierFn
from solarevo.tools.protocol import FailureTag, truncate_traceback

_WORKER = Path(__file__).with_name("_l1_worker.py")

# Importing torch can take long on a cold or busy host. That is not the model's fault, so it has its
# own allowance and `timeout_s` starts when the child is about to import the model.
_STARTUP_TIMEOUT_S = 120.0

# After the verdict the child records the architecture (``ExperimentNode.arch_summary``). That is worth a short wait only.
_ARCH_TIMEOUT_S = 5.0
_MAX_ARCH_BYTES = 64_000

# The tools cut messages to the LAST 30 lines / 2400 characters. Headline and traceback are kept
# below that together, otherwise the actionable first line would be the part that gets lost.
_HEADLINE_CHARS = 700
_TRACE_LINES = 20
_TRACE_CHARS = 1500


class L1SetupError(RuntimeError):
    """The check could not run (missing torch, broken batch factory, ...).

    Raised rather than returned: a (False, ...) result would charge the model, and the policy being
    trained, for a defect of the installation.
    """


class _LocateError(ValueError):
    """No unique model directory belongs to the experiment."""


@dataclass(frozen=True)
class ColumnSpec:
    """One dummy tensor: uniform values in [low, high] with a symbolic shape.

    Shape entries are "B" (batch size, 2), "C" (context_length), "P" (prediction_length) or integers.
    """

    shape: Tuple[Union[str, int], ...]
    low: float = 0.0
    high: float = 1.0
    dtype: str = "float32"


@dataclass(frozen=True)
class ContractSpec:
    """Input/output contract and limits of a model family. Consists of plain data only."""

    context_length: int
    prediction_length: int
    input_columns: Mapping[str, ColumnSpec] = field(default_factory=dict)
    label_columns: Mapping[str, ColumnSpec] = field(default_factory=dict)
    entry_file: str = "transformer_models.py"
    """Relative to the model directory."""
    config_file: Optional[str] = CONFIG_FILE
    """Relative to the model directory; None constructs the model with the overrides only."""
    config_overrides: Mapping[str, Any] = field(default_factory=dict)
    """Dotted keys applied to the loaded config, e.g. to switch off a branch that needs a checkpoint."""
    class_name: Optional[str] = None
    """None selects the first nn.Module subclass defined in the entry file, as the upstream registry does."""
    dummy_batch_factory: Optional[str] = None
    """"module:function" or "/absolute/file.py:function", called as f(batch_size, context_length,
    prediction_length) -> (batch_dict, labels). Replaces the column definitions. It is a string
    because the function has to be imported in the child process."""
    max_params_m: float = 30.0
    max_step_seconds: float = 10.0
    """CPU time of one forward and backward pass."""
    timeout_s: float = 30.0

    def __post_init__(self) -> None:
        for name in ("context_length", "prediction_length", "max_params_m", "max_step_seconds", "timeout_s"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive.")
        for name in ("entry_file", "config_file"):
            value = getattr(self, name)
            if value is not None and (PurePosixPath(value).is_absolute() or ".." in PurePosixPath(value).parts):
                raise ValueError(f"{name} must be a path inside the model directory, got {value!r}.")
        for name, column in {**self.input_columns, **self.label_columns}.items():
            if any(size not in ("B", "C", "P") and not isinstance(size, int) for size in column.shape):
                raise ValueError(f"Column {name!r}: shape entries must be 'B', 'C', 'P' or integers, got {column.shape}.")
        overlap = set(self.input_columns) & set(self.label_columns)
        if overlap:
            raise ValueError(f"Label columns must not be model inputs: {sorted(overlap)}.")
        if self.dummy_batch_factory is not None:
            source, _, function = self.dummy_batch_factory.rpartition(":")
            if not source or not function or (source.endswith(".py") and not Path(source).is_absolute()):
                raise ValueError("dummy_batch_factory must be 'module:function' or '/absolute/file.py:function'.")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _unified_columns() -> Dict[str, ColumnSpec]:
    # Plausible magnitudes: power stays below capacity, otherwise capacity-normalised losses are untypical.
    return {
        "general_ghi": ColumnSpec(("B", "C"), 0.0, 1000.0),
        "general_temp": ColumnSpec(("B", "C"), -5.0, 35.0),
        "observe_power": ColumnSpec(("B", "C"), 0.0, 60.0),
        "general_ghi_predict": ColumnSpec(("B", "P"), 0.0, 1000.0),
        "general_temp_predict": ColumnSpec(("B", "P"), -5.0, 35.0),
        "tsfm_cov_predict": ColumnSpec(("B", "P"), 0.0, 60.0),
        "cap_power_on": ColumnSpec(("B",), 80.0, 120.0),
    }


PV_UNIFIED_PRESET = ContractSpec(
    context_length=672,
    prediction_length=192,
    input_columns=_unified_columns(),
    label_columns={"observe_power_future": ColumnSpec(("B", "P"), 0.0, 60.0)},
)
"""NextGenPVForecast's unified HPO contract (docs/HPO_MODEL_CONTRACT.md); M6 needs nothing else."""


def locate_model_dir(workspace: Path, node: ExperimentNode, spec: ContractSpec) -> str:
    """Name of the `forecast_backbones/exp_*` directory the experiment belongs to.

    Any changed file (YAML, helper, entry file) selects its directory. Paths are resolved because the
    workspace also exposes `exp_m6` under the alias `m6`. The baseline has no changed files and
    therefore stands for the only experiment directory of the workspace.
    """
    root = workspace.resolve() / "forecast_backbones"
    if node.changed_files:
        names = set()
        for changed in node.changed_files:
            path = (workspace / changed).resolve()
            parts = path.relative_to(root).parts if path.is_relative_to(root) else ()
            if len(parts) < 2 or not parts[0].startswith("exp_"):
                raise _LocateError(f"'{changed}' is not inside a model directory forecast_backbones/exp_*/.")
            names.add(parts[0])
    else:
        names = {path.name for path in root.glob("exp_*") if (path / spec.entry_file).is_file()}
    if len(names) != 1:
        raise _LocateError(f"Expected exactly one model directory forecast_backbones/exp_*/, found {sorted(names)}.")
    name = names.pop()
    if not (root / name / spec.entry_file).is_file():
        raise _LocateError(f"The model entry file forecast_backbones/{name}/{spec.entry_file} does not exist.")
    return name


def names_in_code(model_dir: Path) -> Set[str]:
    """Every name the model's Python files mention in any way that could read a config value.

    Generous on purpose: it only has to catch misspelt and forgotten settings.
    """
    names: Set[str] = set()
    for path in model_dir.rglob("*.py"):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (OSError, SyntaxError, ValueError, RecursionError, MemoryError):  # the last two: nested too deeply
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                names.update(node.value.split(".") if len(node.value) < 100 else ())
            elif isinstance(node, ast.Attribute):
                names.add(node.attr)
            elif isinstance(node, ast.arg):
                names.add(node.arg)
    return names


def dead_settings(model_dir: Path, node: ExperimentNode, config_file: str = CONFIG_FILE) -> List[str]:
    """The settings a patch changes, if it changes nothing but ``model`` settings that no code of the model reads."""
    import yaml

    # A long diff has lost its beginning, and with it the header; then nothing is claimed.
    body = node.diff_summary.partition("\n+++ ")[2].splitlines()[1:]
    changed = {line[1:].partition(":")[0].strip() for line in body if line[0] in "+-"}
    if not changed or [Path(name).parts[2:] for name in node.changed_files] != [Path(config_file).parts]:
        return []
    config = yaml.safe_load((model_dir / config_file).read_text(encoding="utf-8"))
    settings = config.get("model") if isinstance(config, dict) else None
    unread = set(settings) - names_in_code(model_dir) if isinstance(settings, dict) else set()
    return sorted(changed) if changed <= unread else []


_SECRET_NAME = re.compile(r"(?:^|_)(?:API_?KEY|KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIALS?)(?:_|$)", re.IGNORECASE)


def environment_without_secrets() -> Dict[str, str]:
    """For child processes that run model-written code, whose output reaches the trace. Judged by the names."""
    return {name: value for name, value in os.environ.items() if not _SECRET_NAME.search(name)}


def _child_environment() -> Dict[str, str]:
    return {
        **environment_without_secrets(),
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
    }


def _kill_group(process: "subprocess.Popen[bytes]") -> None:
    """Kill the child and everything it started, whether or not the child has already exited."""
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass  # the group is already empty
    process.wait()


def _run_worker(python: str, workspace: Path, exchange: Path, timeout_s: float) -> Tuple[Optional[int], bool]:
    """Run the child to completion. Returns (exit code or None after a timeout, model code started)."""
    process = subprocess.Popen(
        [python, str(_WORKER), str(exchange)],
        cwd=workspace,
        env=_child_environment(),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        deadline, started, judged = time.monotonic() + _STARTUP_TIMEOUT_S, False, False
        while process.poll() is None:
            if not judged and (exchange / "result.json").exists():
                deadline, judged = time.monotonic() + _ARCH_TIMEOUT_S, True
            if not started and not judged and (exchange / "stage").exists():
                deadline, started = time.monotonic() + timeout_s, True
            if time.monotonic() >= deadline:
                return (0, True) if judged and (exchange / "stage").exists() else (None, started)
            time.sleep(0.02)
        return process.returncode, started or (exchange / "stage").exists()
    finally:
        _kill_group(process)


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""


def _read_arch(path: Path) -> Dict[str, Any]:
    """What the child recorded, {} if nothing usable. Who shows it must not rely on its form."""
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > _MAX_ARCH_BYTES:
            return {}
        arch = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return {}
    return arch if isinstance(arch, dict) else {}


def _failure(tag: str, headline: str, *, trace: str = "", check: str = "", workspace: Path) -> Tuple[bool, Dict[str, Any]]:
    # Paths relative to the workspace are shorter and can be passed to read_code as they are.
    prefix = f"{workspace}{os.sep}"
    headline = " ".join(headline.replace(prefix, "").split())[:_HEADLINE_CHARS]
    trace = truncate_traceback(trace.replace(prefix, "").strip(), max_lines=_TRACE_LINES, max_chars=_TRACE_CHARS)
    details = {"failure_tag": FailureTag(tag).value, "message": f"{headline}\n{trace}".strip()}
    if check:
        details["failed_check"] = check
    return False, details


def make_l1_verifier(spec: ContractSpec = PV_UNIFIED_PRESET, *, python_executable: str = sys.executable) -> L1VerifierFn:
    """Build the verifier for `spec`.

    `python_executable` is the interpreter with torch; it may differ from the one running the agent.
    Raises `L1SetupError` when the check itself cannot run.
    """

    def verify(workspace_root: Path, node: ExperimentNode) -> Tuple[bool, Dict[str, Any]]:
        workspace = Path(workspace_root).resolve()
        try:
            model_dir = locate_model_dir(workspace, node, spec)
        except _LocateError as exc:
            return _failure(FailureTag.L1_SYNTAX_SHAPE.value, str(exc), check="locate", workspace=workspace)

        with tempfile.TemporaryDirectory(prefix="solarevo_l1_") as directory:
            exchange = Path(directory)
            request = {"workspace": str(workspace), "model_dir": model_dir, "spec": spec.to_dict()}
            (exchange / "request.json").write_text(json.dumps(request), encoding="utf-8")
            exit_code, started = _run_worker(python_executable, workspace, exchange, spec.timeout_s)
            stage = _read_text(exchange / "stage")
            stack = _read_text(exchange / "stack.txt")
            result_text = _read_text(exchange / "result.json")
            arch = _read_arch(exchange / "arch.json")

        if not started:
            cause = json.loads(result_text)["setup_error"] if result_text else f"exit code {exit_code}"
            raise L1SetupError(f"The L1 check could not start with {python_executable}: {cause}")
        if exit_code is None:
            return _failure(
                FailureTag.L1_NAN_BUDGET.value,
                f"Killed after {spec.timeout_s:g}s during '{stage}': infinite loop, deadlock or far too slow code.",
                trace=stack, check=stage, workspace=workspace)
        if not result_text:
            # SIGKILL that we did not send is, in practice, the kernel's out-of-memory killer.
            out_of_memory = exit_code == -signal.SIGKILL
            return _failure(
                (FailureTag.L1_NAN_BUDGET if out_of_memory else FailureTag.L1_SYNTAX_SHAPE).value,
                f"The process ended during '{stage}' with exit code {exit_code} before the checks were complete"
                + (" (probably out of memory)." if out_of_memory else "; model code must not exit or crash the interpreter."),
                trace=stack, check=stage, workspace=workspace)
        result = json.loads(result_text)
        if result["passed"] is True:
            details = result["details"]
            node.arch_summary = arch
            if spec.config_file and (dead := dead_settings(workspace / "forecast_backbones" / model_dir, node, spec.config_file)):
                details["warning"] = (f"This patch changes only {', '.join(dead)}, which no code of the model reads: L2 would spend a trial on "
                                      "training the same model again. Change the code, or a setting that it reads, first.")
            return True, details
        return _failure(result["failure_tag"], result["message"], trace=result.get("traceback", ""),
                        check=result["failed_check"], workspace=workspace)

    return verify
