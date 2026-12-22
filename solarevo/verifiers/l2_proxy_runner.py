"""L2 verifier: short proxy training on the frozen pipeline, scored on four boards against ``exp_0``.

The workspace must hold its own copies of ``pipelines``/``interfaces``, the mutable model directory
``forecast_backbones/exp_<base>`` and the relative symlink ``forecast_backbones/<base> -> exp_<base>``
(see ``workspace.py``).

Scoring rule, identical for the baseline and every experiment: the final checkpoint of one fixed-seed
run, scored once by the frozen ``evaluate_bundle``. A best-checkpoint rule would add selection bias
that grows with the number of checkpoints, which the model under test could influence.

With ``confirm_seeds > 1`` a gain that would make the experiment the new best is measured again with more
seeds, and the mean over all of them counts (``L2Evaluator.settle``).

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
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field, replace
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
    confirm_seeds: int = 1  # seeds in total: ``seed``, ``seed + 1``, ...; 1 switches confirmation off
    seed_baselines: Mapping[int, Metrics] = field(default_factory=dict)  # scores of exp_0 by seed, as far as known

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
        if self.confirm_seeds < 1:
            raise ValueError("confirm_seeds must be at least 1")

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


def model_files(root: Path, base_model: str) -> Dict[str, bytes]:
    """The mutable model directory of a workspace or snapshot, by path relative to ``root``."""
    directory = root / "forecast_backbones" / f"exp_{base_model}"
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in directory.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    }


def _snapshot_mismatch(workspace: Path, node: ExperimentNode, base_model: str) -> bool:
    """Whether the workspace holds other code than ``node``.

    ``verify_and_run(exp_id=...)`` accepts any experiment but does not restore its files.
    """
    return bool(node.snapshot_dir) and model_files(workspace, base_model) != model_files(Path(str(node.snapshot_dir)), base_model)


def mean_metrics(runs: Sequence[Metrics]) -> Dict[str, Optional[float]]:
    """Mean of each board; None where one of the runs has no score, which the regression guard then reports."""
    result: Dict[str, Optional[float]] = {}
    for board in METRICS:
        scores = [score for run in runs if (score := run.get(board)) is not None]
        result[board] = statistics.fmean(scores) if len(scores) == len(runs) else None
    return result


class L2Failure(Exception):
    """A run without an acceptable score. ``details`` is the second value of an L2VerifierFn."""

    def __init__(self, kind: str, message: str, run: Optional[L2RunResult] = None) -> None:
        super().__init__(message)
        self.kind = kind
        self.details: Dict[str, Any] = {"message": message, "failure_tag": FAILURE_TAGS[kind].value, "failure_kind": kind}
        if run is not None:
            self.details.update(run_dir=str(run.run_dir), log_path=str(run.log_path), duration_s=run.duration_s)


class L2Evaluator:
    """The one way a model version gets a score: for ``mode='l2'``, each trial of an HPO, and confirmation runs.

    See ``make_l2_verifier`` for the arguments.
    """

    def __init__(
        self,
        config: L2ProxyConfig,
        baseline: Union[Metrics, Callable[[], Metrics]],
        on_l2_complete: Optional[Callable[[ExperimentNode, Dict[str, Any]], None]] = None,
        pre_run_check: Optional[Callable[[Path], None]] = None,
    ) -> None:
        self.config = config
        self._baseline, self._on_complete, self._check = baseline, on_l2_complete, pre_run_check
        self._lock = threading.Lock()
        self._resolved: List[Metrics] = []

    def baseline(self) -> Metrics:
        with self._lock:
            if not self._resolved:
                self._resolved.append(self._baseline() if callable(self._baseline) else self._baseline)
            return self._resolved[0]

    def require_workspace_of(self, workspace: Path, node: ExperimentNode) -> None:
        """Raise L2Failure unless the workspace holds the code of ``node`` and training would use it."""
        base_model = self.config.base_model
        if untrained := _untrained_changes(workspace, node, base_model):
            raise L2Failure("untrained_change", f"{node.exp_id} changed files that are not trained: {untrained}. "
                            f"Apply the patch under forecast_backbones/exp_{base_model}/ instead.")
        if _snapshot_mismatch(workspace, node, base_model):
            raise L2Failure("stale_workspace", f"The workspace does not hold the code of {node.exp_id}. "
                            f"Run rollback_or_finish(mode='rollback', target_exp_id='{node.exp_id}') first.")

    def _verify_frozen(self, workspace: Path, when: str, run: Optional[L2RunResult] = None) -> None:
        try:
            if self._check is not None:
                self._check(workspace)
        except Exception as exc:
            text = _message(f"Workspace check failed {when} training; no score was accepted.", f"{type(exc).__name__}: {exc}")
            raise L2Failure("integrity", text, run) from exc

    def score(
        self, workspace: Path, exp_id: str, *, seed: Optional[int] = None, timeout_s: Optional[float] = None
    ) -> Tuple[L2RunResult, Dict[str, Any]]:
        """Train the workspace's code once and compare it with the baseline of the same seed. Raises L2Failure."""
        config = replace(self.config, seed=self.config.seed if seed is None else seed, timeout_s=timeout_s or self.config.timeout_s)
        try:
            _check_scores("baseline", self.baseline())
        except NotComparableError as exc:
            raise L2Failure("not_comparable", str(exc)) from exc
        self._verify_frozen(workspace, "before")
        run = run_l2_proxy(workspace, config, exp_id)
        self._verify_frozen(workspace, "after", run)
        if not run.ok:
            raise L2Failure(run.failure_kind or "code_error", run.message, run)
        try:
            return run, self._gain([config.seed], [run.metrics])
        except NotComparableError as exc:
            raise L2Failure("not_comparable", str(exc), run) from exc

    def _reference(self, seeds: Sequence[int]) -> Metrics:
        """exp_0 trained with the same seeds; the usual baseline if that was not measured."""
        known = self.config.seed_baselines
        return mean_metrics([known[seed] for seed in seeds]) if all(seed in known for seed in seeds) else self.baseline()

    def _gain(self, seeds: Sequence[int], runs: Sequence[Metrics]) -> Dict[str, Any]:
        return compute_gain(mean_metrics(runs), self._reference(seeds), self.config)

    def settle(self, workspace: Path, node: ExperimentNode, run: L2RunResult, gain: Dict[str, Any]) -> Dict[str, Any]:
        """Turn the first scored run of the workspace's code into the final result of ``node``.

        If the gain exceeds ``node.gain_to_beat`` without a regressed board, the remaining seeds are trained and
        the mean of all decides. ``confirmed_multi_seed`` is False for a gain that was not worth it, too: such a
        score comes from one seed and must not replace a confirmed one.
        """
        seeds, runs = [self.config.seed], [run.metrics]
        duration, problem = run.duration_s, ""
        threshold = node.gain_to_beat or 0.0

        def convincing() -> bool:
            return gain["delta_gain"] > threshold and not gain["regression_guard_triggered"]

        confirming = self.config.confirm_seeds > 1 and convincing()
        if confirming:
            for seed in range(self.config.seed + 1, self.config.seed + self.config.confirm_seeds):
                logger.info("%s: gain %+.4f with one seed, confirming with seed %d", node.exp_id, gain["delta_gain"], seed)
                try:
                    other, _ = self.score(workspace, node.exp_id, seed=seed)
                except L2Failure as exc:
                    if exc.kind == "integrity":
                        raise
                    problem = f"Seed {seed}: {str(exc).splitlines()[0]}"  # a model that trains only by luck is no improvement
                    break
                seeds.append(seed)
                runs.append(other.metrics)
                duration += other.duration_s
            gain = self._gain(seeds, runs)

        details: Dict[str, Any] = {
            "metrics": mean_metrics(runs),
            **gain,
            "eligible_entities": run.eligible_entities,
            "checkpoint_step": run.checkpoint_step,
            "model_file": run.model_file,
            "run_dir": str(run.run_dir),
            "log_path": str(run.log_path),
            "duration_s": round(duration, 2),
            **self._seed_statistics(seeds, runs),
        }
        if self.config.confirm_seeds > 1:
            details["confirmed_multi_seed"] = confirming and not problem and convincing()
        if problem:
            details["confirmation_error"] = problem
        if run.pred_parquet_path is not None:
            details["pred_parquet_path"] = str(run.pred_parquet_path)
        if self._on_complete is not None:
            try:
                self._on_complete(node, details)
            except Exception as exc:
                logger.exception("on_l2_complete failed for %s", node.exp_id)
                details["callback_error"] = f"{type(exc).__name__}: {exc}"
        return details

    def _seed_statistics(self, seeds: Sequence[int], runs: Sequence[Metrics]) -> Dict[str, Any]:
        reference = self._reference(seeds)  # one for all seeds, so that the mean of the gains is the gain of the mean
        gains = [compute_gain(metrics, reference, self.config) for metrics in runs]
        scores = [gain.get("uncapped_delta_gain", gain["delta_gain"]) for gain in gains]
        spread = {"seed_std": statistics.stdev(scores)} if len(scores) > 1 else {}
        return {"seed_scores": {str(seed): score for seed, score in zip(seeds, scores)}, "seed_mean": statistics.fmean(scores), **spread}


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
    evaluator = L2Evaluator(config, baseline, on_l2_complete, pre_run_check)

    def verify(workspace_root: Path, node: ExperimentNode) -> Tuple[bool, Dict[str, Any]]:
        workspace = Path(workspace_root).resolve()
        try:
            evaluator.require_workspace_of(workspace, node)
            run, gain = evaluator.score(workspace, node.exp_id)
            return True, evaluator.settle(workspace, node, run, gain)
        except L2Failure as exc:
            return False, exc.details

    return verify
