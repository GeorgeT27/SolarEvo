"""L2 verifier: short proxy training on the frozen pipeline, scored on four boards against ``exp_0``.

The workspace must hold its own copies of ``pipelines``/``interfaces``, the mutable model directory
``forecast_backbones/exp_<base>`` and the relative symlink ``forecast_backbones/<base> -> exp_<base>``
(see ``workspace.py``).

Scoring rule, identical for the baseline and every experiment: the final checkpoint of one fixed-seed
run, scored once by the frozen ``evaluate_bundle``. A best-checkpoint rule would add selection bias
that grows with the number of checkpoints, which the model under test could influence.

Limit: model code and scoring share one process, so code that deliberately patches the evaluator in
memory is not detected. ``pre_run_check`` only covers files.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from solarevo.tools.context import ExperimentNode, L2VerifierFn
from solarevo.tools.protocol import FailureTag, truncate_traceback
from solarevo.verifiers.l1_contract import environment_without_secrets

logger = logging.getLogger(__name__)

# Same names as pipelines/evaluation_metrics.py::METRICS (the child process checks this).
METRICS = ("ods_ultra_short", "ods_short", "nanwang_ultra_short", "nanwang_short")
Metrics = Mapping[str, Optional[float]]
PathSpec = Union[str, Path, Sequence[Union[str, Path]]]

# Columns of the unified data contract that define the score. The pipeline would otherwise inherit
# them from the patched YAML, where e.g. a larger capacity column raises every accuracy.
DATA_COLUMNS: Mapping[str, Optional[str]] = {
    "timestamp_col": "timestamp_win",
    "station_col": "station",
    "target_col": "observe_power_future",
    "capacity_column": "cap_power_on",
    "timestamp_unit": None,
    "timezone": "Asia/Shanghai",
}

FAILURE_TAGS = {
    "code_error": FailureTag.L1_SYNTAX_SHAPE,
    "integrity": FailureTag.L1_SYNTAX_SHAPE,
    "diverged": FailureTag.L1_NAN_BUDGET,
    "oom": FailureTag.L1_NAN_BUDGET,
    "timeout": FailureTag.L1_NAN_BUDGET,
    "not_comparable": FailureTag.L1_NAN_BUDGET,
    "stale_workspace": FailureTag.FORMAT_ERR,
    "untrained_change": FailureTag.HYPOTHESIS_MISMATCH,
}

# A parent started by torchrun/veRL would otherwise make the child join its process group and hang.
DISTRIBUTED_ENV = ("WORLD_SIZE", "RANK", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "GROUP_RANK", "MASTER_ADDR", "MASTER_PORT")

EPSILON = 1e-6


class NotComparableError(ValueError):
    """No meaningful gain exists between an experiment and its baseline."""


@dataclass(frozen=True)
class L2ProxyConfig:
    """Settings of one proxy run.

    ``max_steps`` takes precedence over ``epochs`` when set. ``overrides`` is merged into the experiment
    config of the frozen pipeline (sections ``train``, ``model.overrides``, ``evaluation``, ...), over
    the model's YAML but under the settings this class owns. A template whose ``warmup_steps`` is not
    below ``max_steps`` is rejected by the pipeline; override it there.
    """

    train_dir: PathSpec
    valid_dir: PathSpec
    base_model: str = "m6"
    template: Optional[str] = None  # relative to the workspace; default: exp_<base>/config/configs.yaml
    epochs: float = 3.0
    max_steps: Optional[int] = None
    seed: int = 42
    device: str = "auto"
    timeout_s: float = 300.0
    cuda_visible_devices: Optional[str] = None  # None inherits the parent's value
    weights: Mapping[str, float] = field(default_factory=lambda: dict.fromkeys(METRICS, 0.25))
    regression_threshold: float = -0.01
    regression_policy: str = "flag"  # "flag" reports a regression; "cap" also limits delta_gain to <= 0
    data_columns: Mapping[str, Optional[str]] = field(default_factory=lambda: dict(DATA_COLUMNS))
    overrides: Mapping[str, Any] = field(default_factory=dict)
    output_root: Optional[Union[str, Path]] = None  # default: <workspace>/.solarevo_l2, deleted with it
    python: str = sys.executable

    def __post_init__(self) -> None:
        if not re.fullmatch(r"\w+", self.base_model):
            raise ValueError(f"Invalid base_model: {self.base_model!r}")
        values = list(self.weights.values())
        if set(self.weights) - set(METRICS) or any(not math.isfinite(v) or v < 0 for v in values) or sum(values) <= 0:
            raise ValueError(f"weights must be non-negative, not all zero, and keyed by {METRICS}")
        if self.regression_policy not in ("flag", "cap"):
            raise ValueError("regression_policy must be 'flag' or 'cap'")
        if self.regression_threshold > 0:
            raise ValueError("regression_threshold is a relative change and must be <= 0")
        if self.epochs <= 0 or self.timeout_s <= 0 or (self.max_steps is not None and self.max_steps <= 0):
            raise ValueError("epochs, max_steps and timeout_s must be positive")

    @property
    def template_path(self) -> str:
        return self.template or f"forecast_backbones/exp_{self.base_model}/config/configs.yaml"

    def score_settings(self) -> Dict[str, Any]:
        """JSON-able settings that influence the scores, for BaselineCache fingerprints.

        Contains data paths, not data contents; fingerprint the files separately.
        """
        return {
            "scoring_rule": "final_checkpoint/v1",
            "base_model": self.base_model,
            "template": self.template_path,
            "train_dir": _absolute(self.train_dir),
            "valid_dir": _absolute(self.valid_dir),
            "epochs": self.epochs,
            "max_steps": self.max_steps,
            "seed": self.seed,
            "device": self.device,
            "data_columns": dict(self.data_columns),
            "overrides": json.loads(json.dumps(self.overrides)),
        }


@dataclass
class L2RunResult:
    """Outcome of one proxy run. ``metrics`` keeps None for a board without enough data."""

    ok: bool
    run_dir: Path
    log_path: Path
    duration_s: float
    metrics: Dict[str, Optional[float]] = field(default_factory=dict)
    pred_parquet_path: Optional[Path] = None
    checkpoint_step: Optional[int] = None
    eligible_entities: Dict[str, int] = field(default_factory=dict)
    model_file: Optional[str] = None
    failure_kind: Optional[str] = None
    message: str = ""

    def raise_for_failure(self) -> "L2RunResult":
        """For baseline callers: a failed ``exp_0`` run must not pass as an empty baseline."""
        if not self.ok:
            raise RuntimeError(self.message)
        return self


def _absolute(paths: PathSpec) -> Union[str, List[str]]:
    # The pipeline resolves relative paths against the workspace, not the caller's directory.
    if isinstance(paths, (str, Path)):
        return str(Path(paths).expanduser().absolute())
    return [str(Path(path).expanduser().absolute()) for path in paths]


def _merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> Dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        nested = isinstance(value, Mapping) and isinstance(result.get(key), Mapping)
        result[key] = _merge(result[key], value) if nested else value
    return result


def _experiment(config: L2ProxyConfig, workspace: Path, output_root: Path) -> Dict[str, Any]:
    """Experiment config for ``execute_training``. Explicit values here beat the model's YAML template."""
    owned = {
        "mode": "train",
        "model": {"name": config.base_model, "template": str(workspace / config.template_path)},
        "runtime": {"device": config.device, "seed": config.seed, "seeds": None},
        "output": {"root": str(output_root)},
        "data": {
            **config.data_columns,
            "train_dir": _absolute(config.train_dir),
            "valid_dir": _absolute(config.valid_dir),
            "test_dir": None,
        },
        "train": {
            "epochs": config.epochs,
            "max_steps": config.max_steps or -1,
            # The trainer always saves its last step; intermediate checkpoints would only cost time.
            "save_strategy": "no",
            "eval_strategy": "no",
            "load_best_model_at_end": False,
            "early_stopping_patience": 0,
        },
        "search": {"strategy": "grid", "n_trials": 1, "space": {}, "pruning": None, "enqueue": None},
    }
    return _merge(config.overrides, owned)


def _child_env(config: L2ProxyConfig, output_root: Path, run_dir: Path) -> Dict[str, str]:
    env = {key: value for key, value in environment_without_secrets().items() if key not in DISTRIBUTED_ENV}
    # Model code run at L1 could have planted a forged __pycache__ entry for a frozen module, and a quick
    # patch can leave a stale one. An empty prefix makes Python ignore every __pycache__ in the workspace.
    bytecode = run_dir / "pycache"
    bytecode.mkdir()
    env.update(PYTHONPYCACHEPREFIX=str(bytecode), PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
    env.setdefault("PV_DATASET_CACHE_DIR", str(output_root / "dataset_cache"))
    if config.cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = config.cuda_visible_devices
    return env


def _run_process_group(argv: List[str], cwd: Path, env: Dict[str, str], log_path: Path, timeout_s: float) -> Optional[int]:
    """Run ``argv`` in its own session and return its exit code, or None on timeout.

    The whole group is killed in every case, before its leader is reaped: until then the group id
    cannot be reused, so the signal can only reach processes started by this run.
    """
    with log_path.open("wb") as log:
        process = subprocess.Popen(
            argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
    exited = False
    deadline = time.monotonic() + timeout_s
    try:
        while not exited and time.monotonic() < deadline:
            exited = os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None
            if not exited:
                time.sleep(0.05)
    finally:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
    return process.returncode if exited else None


def _log_tail(path: Path) -> str:
    with path.open("rb") as log:
        log.seek(max(0, path.stat().st_size - 16384))
        return log.read().decode("utf-8", errors="replace")


def _message(headline: str, detail: str) -> str:
    # Small enough to survive the tools' own tail truncation with its headline.
    return f"{headline}\n{truncate_traceback(detail, max_lines=25, max_chars=2000)}".strip()


def run_l2_proxy(workspace_root: Union[str, Path], config: L2ProxyConfig, exp_id: str) -> L2RunResult:
    """Train the workspace's current model code once and score it, in a new run directory."""
    workspace = Path(workspace_root).resolve()
    output_root = Path(config.output_root or workspace / ".solarevo_l2").resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix=re.sub(r"\W+", "_", exp_id) + "_", dir=output_root))
    log_path, request_path, result_path = run_dir / "train.log", run_dir / "request.json", run_dir / "result.json"
    request = {
        "workspace": str(workspace),
        "run_dir": str(run_dir),
        "result_path": str(result_path),
        "base_model": config.base_model,
        "metrics": METRICS,
        "experiment": _experiment(config, workspace, run_dir / "train"),
    }
    request_path.write_text(json.dumps(request, indent=2), encoding="utf-8")

    started = time.monotonic()
    argv = [config.python, str(Path(__file__).with_name("_l2_worker.py")), str(request_path)]
    env = _child_env(config, output_root, run_dir)
    returncode = _run_process_group(argv, workspace, env, log_path, config.timeout_s)
    result = L2RunResult(ok=False, run_dir=run_dir, log_path=log_path, duration_s=round(time.monotonic() - started, 2))

    if returncode is None:
        result.failure_kind = "timeout"
        headline = f"L2 proxy exceeded timeout_s={config.timeout_s:g}; its process group was killed."
        result.message = _message(headline, _log_tail(log_path))
    elif returncode != 0 or not result_path.is_file():
        # SIGKILL that this runner did not send is almost always the kernel's OOM killer.
        result.failure_kind = "oom" if returncode == -signal.SIGKILL else "code_error"
        headline = f"L2 proxy process died without a result (exit code {returncode})."
        result.message = _message(headline, _log_tail(log_path))
    else:
        outcome = json.loads(result_path.read_text(encoding="utf-8"))
        if outcome["ok"]:
            predictions = run_dir / "validation" / "predictions.parquet"
            result.ok = True
            result.metrics = outcome["metrics"]
            result.pred_parquet_path = predictions if predictions.is_file() else None
            result.checkpoint_step = outcome["checkpoint_step"]
            result.eligible_entities = outcome["eligible_entities"]
            result.model_file = outcome["model_file"]
        else:
            result.failure_kind = outcome["failure_kind"]
            result.message = _message(f"L2 proxy failed ({result.failure_kind}).", outcome["traceback"])
    return result


def _check_scores(name: str, metrics: Metrics) -> None:
    scores = {board: metrics.get(board) for board in METRICS}
    bad = {board: score for board, score in scores.items() if score is not None and not math.isfinite(score)}
    if bad:
        raise NotComparableError(f"The {name} has non-finite scores: {bad}")
    if all(score is None for score in scores.values()):
        raise NotComparableError(f"No board of the {name} has a score; check the validation split's coverage")


def compute_gain(metrics: Metrics, baseline: Metrics, config: L2ProxyConfig) -> Dict[str, Any]:
    """Weighted relative gain over the boards scored in both, plus the single-board regression guard.

    Raises NotComparableError rather than returning a gain that would mean nothing.
    """
    _check_scores("baseline", baseline)
    _check_scores("experiment", metrics)
    pairs = {board: (metrics.get(board), baseline.get(board)) for board in METRICS}
    gains = {
        board: (new - old) / max(abs(old), EPSILON)
        for board, (new, old) in pairs.items()
        if new is not None and old is not None
    }
    total_weight = sum(config.weights.get(board, 0.0) for board in gains)
    if total_weight <= 0:
        raise NotComparableError("No board with a positive weight has a score in both the baseline and the experiment")
    delta = sum(config.weights.get(board, 0.0) * gain for board, gain in gains.items()) / total_weight
    regressed = {board: gain for board, gain in gains.items() if gain < config.regression_threshold}
    lost = [board for board, (new, old) in pairs.items() if new is None and old is not None]
    triggered = bool(regressed or lost)
    report = {
        "delta_gain": delta,
        "regression_guard_triggered": triggered,
        "regressed_boards": regressed,
        "lost_metrics": lost,
        "missing_metrics": [board for board in METRICS if board not in gains],
        "board_gains": gains,
    }
    if triggered and config.regression_policy == "cap" and delta > 0:
        report.update(delta_gain=0.0, uncapped_delta_gain=delta)
    return report


def _untrained_changes(workspace: Path, node: ExperimentNode, base_model: str) -> List[str]:
    """Changed files that this proxy would not train.

    The write whitelist allows any ``exp_*`` directory, but only ``exp_<base>`` is trained. Resolving
    also accepts the alias ``forecast_backbones/<base>/``.
    """
    trained = workspace / "forecast_backbones" / f"exp_{base_model}"
    return [name for name in node.changed_files if not (workspace / name).resolve().is_relative_to(trained)]


def _snapshot_mismatch(workspace: Path, node: ExperimentNode, base_model: str) -> bool:
    """Whether the workspace holds other code than ``node``.

    ``verify_and_run(exp_id=...)`` accepts any experiment but does not restore its files.
    """
    if not node.snapshot_dir:
        return False

    def files(root: Path) -> Dict[str, bytes]:
        directory = root / "forecast_backbones" / f"exp_{base_model}"
        return {
            path.relative_to(directory).as_posix(): path.read_bytes()
            for path in directory.rglob("*")
            if path.is_file() and "__pycache__" not in path.parts
        }

    return files(workspace) != files(Path(node.snapshot_dir))


def make_l2_verifier(
    config: L2ProxyConfig,
    baseline: Union[Metrics, Callable[[], Metrics]],
    on_l2_complete: Optional[Callable[[ExperimentNode, Dict[str, Any]], None]] = None,
    pre_run_check: Optional[Callable[[Path], None]] = None,
) -> L2VerifierFn:
    """Build the verifier for ``ToolContext(l2_verifier=...)``.

    ``baseline`` may be a callable, called once, before the first training. If it raises, the exception
    propagates: a broken baseline is a setup fault and must not be recorded as a failed experiment.

    ``pre_run_check(workspace)`` raises if frozen files changed (``WorkspaceManager.verify_frozen``). It
    runs before and after training, so scores produced after training code edited the evaluator are
    discarded.

    ``on_l2_complete(node, details)`` runs after a successful comparison. If it raises, the training
    result stands; the error is logged and returned as ``callback_error``.
    """
    lock = threading.Lock()
    resolved: List[Metrics] = []

    def resolve_baseline() -> Metrics:
        with lock:
            if not resolved:
                resolved.append(baseline() if callable(baseline) else baseline)
            return resolved[0]

    def failure(kind: str, message: str, run: Optional[L2RunResult] = None) -> Tuple[bool, Dict[str, Any]]:
        details: Dict[str, Any] = {"message": message, "failure_tag": FAILURE_TAGS[kind].value, "failure_kind": kind}
        if run is not None:
            details.update(run_dir=str(run.run_dir), log_path=str(run.log_path), duration_s=run.duration_s)
        return False, details

    def integrity_problem(workspace: Path, when: str) -> Optional[str]:
        try:
            if pre_run_check is not None:
                pre_run_check(workspace)
        except Exception as exc:
            return _message(f"Workspace check failed {when} training; no score was accepted.", f"{type(exc).__name__}: {exc}")
        return None

    def verify(workspace_root: Path, node: ExperimentNode) -> Tuple[bool, Dict[str, Any]]:
        workspace = Path(workspace_root).resolve()
        if untrained := _untrained_changes(workspace, node, config.base_model):
            return failure("untrained_change", f"{node.exp_id} changed files that are not trained: {untrained}. "
                           f"Apply the patch under forecast_backbones/exp_{config.base_model}/ instead.")
        if _snapshot_mismatch(workspace, node, config.base_model):
            return failure("stale_workspace", f"The workspace does not hold the code of {node.exp_id}. "
                           f"Run rollback_or_finish(mode='rollback', target_exp_id='{node.exp_id}') first.")
        base = resolve_baseline()
        try:
            _check_scores("baseline", base)
        except NotComparableError as exc:
            return failure("not_comparable", str(exc))
        if problem := integrity_problem(workspace, "before"):
            return failure("integrity", problem)
        run = run_l2_proxy(workspace, config, node.exp_id)
        if problem := integrity_problem(workspace, "after"):
            return failure("integrity", problem, run)
        if not run.ok:
            return failure(run.failure_kind or "code_error", run.message, run)
        try:
            gain = compute_gain(run.metrics, base, config)
        except NotComparableError as exc:
            return failure("not_comparable", str(exc), run)

        details: Dict[str, Any] = {
            "metrics": run.metrics,
            **gain,
            "eligible_entities": run.eligible_entities,
            "checkpoint_step": run.checkpoint_step,
            "model_file": run.model_file,
            "run_dir": str(run.run_dir),
            "log_path": str(run.log_path),
            "duration_s": run.duration_s,
        }
        if run.pred_parquet_path is not None:
            details["pred_parquet_path"] = str(run.pred_parquet_path)
        if on_l2_complete is not None:
            try:
                on_l2_complete(node, details)
            except Exception as exc:
                logger.exception("on_l2_complete failed for %s", node.exp_id)
                details["callback_error"] = f"{type(exc).__name__}: {exc}"
        return True, details

    return verify
