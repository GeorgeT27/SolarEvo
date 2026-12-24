"""Shared by the offline tools ``calibrate-l2`` and ``verify-l3``: train one variant of one model in a clean sandbox.

L2 and L3 differ only in their ``Budget``. Both go through ``WorkspaceManager`` and ``run_l2_proxy``, so data
columns, boards, the final-checkpoint rule and the checks of the frozen code are the same.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, TypeVar, Union

from solarevo.episode import ConfigError, _GpuPool
from solarevo.verifiers import l2_proxy_runner
from solarevo.verifiers.l2_proxy_runner import L2ProxyConfig, L2RunResult
from solarevo.verifiers.workspace import (
    DEFAULT_FROZEN_DIRS,
    FrozenIntegrityError,
    WorkspaceManager,
    _code_digest,
    _copy_tree,
    _data_identity,
    _remove_tree,
)

logger = logging.getLogger(__name__)

RunProxy = Callable[[Path, L2ProxyConfig, str], L2RunResult]
Job = TypeVar("Job")
Result = TypeVar("Result")

CONFIG_REL = "config/configs.yaml"
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}")
# Anything else in a budget, such as train.lr, would override the YAML of every candidate and undo its tuning.
SCHEDULE_KEYS = ("warmup_steps", "warmup_ratio", "pct_start")


class CandidateError(ValueError):
    """The code or settings of a variant cannot be used; nothing was trained."""


@dataclass(frozen=True)
class Budget:
    """Length of a training: exactly one of ``epochs`` and ``max_steps``, and a time limit."""

    name: str
    timeout_s: float
    epochs: Optional[float] = None
    max_steps: Optional[int] = None
    overrides: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, values: Any, where: str, default_name: Optional[str] = None) -> "Budget":
        if not isinstance(values, Mapping):
            raise ConfigError(f"{where} must be a mapping")
        if unknown := sorted(map(str, set(values) - set(cls.__dataclass_fields__))):
            raise ConfigError(f"{where}: unknown settings: {', '.join(unknown)}")
        name = values.get("name", default_name)
        if not isinstance(name, str) or not NAME.fullmatch(name):
            raise ConfigError(f"{where}: name must consist of letters, digits, '.', '_' and '-', got {name!r}")
        epochs: Any = values.get("epochs")
        max_steps: Any = values.get("max_steps")
        timeout_s: Any = values.get("timeout_s")
        if (epochs is None) == (max_steps is None):
            raise ConfigError(f"{where}: set exactly one of epochs and max_steps")
        for key, value in (("epochs", epochs), ("max_steps", max_steps), ("timeout_s", timeout_s)):
            if value is None and key != "timeout_s":
                continue
            if not _is_number(value) or value <= 0 or (key == "max_steps" and value != int(value)):
                raise ConfigError(f"{where}: {key} must be a positive number, got {value!r}")
        return cls(name, float(timeout_s), None if epochs is None else float(epochs),
                   None if max_steps is None else int(max_steps), _schedule(values.get("overrides"), where))

    def l2_config(self, **settings: Any) -> L2ProxyConfig:
        length: Dict[str, Any] = {"max_steps": self.max_steps} if self.epochs is None else {"epochs": self.epochs}
        return L2ProxyConfig(timeout_s=self.timeout_s, overrides=self.overrides, **length, **settings)

    def to_dict(self) -> Dict[str, Any]:
        values = {"name": self.name, "epochs": self.epochs, "max_steps": self.max_steps, "timeout_s": self.timeout_s,
                  "overrides": dict(self.overrides)}
        return {key: value for key, value in values.items() if value is not None}


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _schedule(overrides: Any, where: str) -> Dict[str, Any]:
    if not overrides:
        return {}
    train = overrides.get("train") if isinstance(overrides, Mapping) else None
    if not isinstance(train, Mapping) or set(overrides) != {"train"} or set(train) - set(SCHEDULE_KEYS):
        raise ConfigError(f"{where}: overrides may only set train.{{{', '.join(SCHEDULE_KEYS)}}}; "
                          "other settings would replace those of the candidates")
    if bad := [key for key, value in train.items() if not _is_number(value)]:
        raise ConfigError(f"{where}: overrides train.{bad[0]} must be a number, got {train[bad[0]]!r}")
    return {"train": dict(train)}


@dataclass(frozen=True)
class Variant:
    """The model code to train: that of the target repo, or of ``code_dir``, with ``config_overrides`` in its YAML."""

    exp_id: str = "exp_0"
    code_dir: Optional[Path] = None
    config_overrides: Mapping[str, Any] = field(default_factory=dict)

    def check(self, model_dir: Path, base_model: str) -> None:
        """Raise CandidateError if this cannot be applied to ``base_model``, whose original code is in ``model_dir``."""
        source = model_dir
        if self.code_dir is not None:
            check_code_dir(self.code_dir, base_model)
            source = self.code_dir
        if self.config_overrides:
            merge_config(_read_config(source / CONFIG_REL), self.config_overrides)

    def digest(self, model_dir: Path) -> List[Any]:
        return [_code_digest(self.code_dir or model_dir), json.loads(json.dumps(dict(self.config_overrides)))]

    def apply(self, target: Path, base_model: str) -> None:
        """Put the code into ``target``, the sandbox's ``exp_<base_model>``. Nothing outside it is written."""
        if self.code_dir is not None:
            check_code_dir(self.code_dir, base_model)
            _remove_tree(target)
            _copy_tree(self.code_dir, target, self.code_dir.resolve())
        if self.config_overrides:
            import yaml

            path = target / CONFIG_REL
            merged = merge_config(_read_config(path), self.config_overrides)
            path.write_text(yaml.safe_dump(merged, allow_unicode=True, sort_keys=False), encoding="utf-8")


def check_code_dir(code_dir: Path, base_model: str) -> None:
    """Accept only a self-contained ``exp_<base_model>`` directory."""
    expected = f"exp_{base_model}"
    if code_dir.name != expected or ".." in code_dir.parts:
        raise CandidateError(f"{code_dir} must be a directory named {expected}, without '..' in its path")
    if code_dir.is_symlink() or not code_dir.is_dir():
        raise CandidateError(f"{code_dir} is not a directory")
    for path in code_dir.rglob("*"):
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise CandidateError(f"{path} is a link or special file; only regular files are allowed")
    if not (code_dir / CONFIG_REL).is_file():
        raise CandidateError(f"{code_dir} has no {CONFIG_REL}")


def _read_config(path: Path) -> Dict[str, Any]:
    import yaml

    try:
        content = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise CandidateError(f"Cannot read {path}: {exc}") from exc
    if not isinstance(content, dict):
        raise CandidateError(f"{path} is not a mapping")
    return content


def merge_config(config: Mapping[str, Any], overrides: Mapping[str, Any], prefix: str = "") -> Dict[str, Any]:
    """Replace existing settings. An unknown name is an error: a typo would otherwise train the unchanged model."""
    result = dict(config)
    for key, value in overrides.items():
        name = f"{prefix}{key}"
        if key not in result:
            raise CandidateError(f"config_overrides: the model's {CONFIG_REL} has no setting '{name}'")
        old = result[key]
        if isinstance(old, Mapping) != isinstance(value, Mapping) and old is not None:
            raise CandidateError(f"config_overrides: '{name}' must {'' if isinstance(old, Mapping) else 'not '}be a mapping")
        if _is_number(old) and isinstance(value, str):
            raise CandidateError(f"config_overrides: '{name}' must be a number, got the text {value!r} (YAML needs 1.0e-4, not 1e-4)")
        result[key] = merge_config(old, value, f"{name}.") if isinstance(old, Mapping) else value
    return result


@dataclass(frozen=True)
class Outcome:
    """Result of one training. Failures of the model are values; faults of the installation are raised."""

    ok: bool
    metrics: Dict[str, Optional[float]] = field(default_factory=dict)
    duration_s: float = 0.0
    failure_kind: Optional[str] = None
    message: str = ""


def train_variant(manager: WorkspaceManager, config: L2ProxyConfig, variant: Variant, run_proxy: Optional[RunProxy] = None) -> Outcome:
    """Train and score ``variant`` once in its own workspace, which is deleted afterwards."""
    run_proxy = run_proxy or l2_proxy_runner.run_l2_proxy
    with manager.session() as workspace:
        try:
            variant.apply(workspace / manager.mutable_rel, manager.base_model)
            manager.verify_frozen(workspace)
            run = run_proxy(workspace, config, variant.exp_id)
            manager.verify_frozen(workspace)
        except (CandidateError, FrozenIntegrityError) as exc:
            return Outcome(False, failure_kind="integrity", message=str(exc))
        if not run.ok:
            return Outcome(False, duration_s=run.duration_s, failure_kind=run.failure_kind or "code_error", message=run.message)
        return Outcome(True, dict(run.metrics), run.duration_s)


def scoring_code(target_repo: Path, frozen_dirs: Sequence[str]) -> List[Path]:
    """The frozen directories that can influence a score."""
    names = [name for name in frozen_dirs if name not in DEFAULT_FROZEN_DIRS or name in ("pipelines", "interfaces")]
    return [target_repo / name for name in names]


def digest(*parts: Any) -> str:
    text = json.dumps(parts, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def setup_digest(target_repo: Path, frozen_dirs: Sequence[str], data_dirs: Sequence[Union[str, Path]]) -> str:
    """Identity of the frozen code and of the data files (path, size, mtime)."""
    return digest([_code_digest(path) for path in scoring_code(target_repo, frozen_dirs)], [_data_identity([path], False) for path in data_dirs])


def run_jobs(jobs: Sequence[Job], work: Callable[[Job, Optional[str]], Result], *, workers: int, gpus: Sequence[str]) -> List[Result]:
    """Call ``work(job, gpu)`` for every job, in ``workers`` threads, and return the results in order.

    The first exception cancels the jobs that have not started. With one worker an interrupt also kills the
    running training; with more, those that run are finished first.
    """
    pool = _GpuPool(gpus)

    def leased(job: Job) -> Result:
        with pool.lease() as gpu:
            return work(job, gpu)

    if workers <= 1:
        return [leased(job) for job in jobs]
    executor = ThreadPoolExecutor(workers, thread_name_prefix="offline")
    try:
        futures = [executor.submit(leased, job) for job in jobs]
        pending = set(futures)
        while pending:
            # The timeout lets this thread notice a signal that the system delivered to another one.
            done, pending = wait(pending, timeout=0.5, return_when=FIRST_EXCEPTION)
            for future in done:
                future.result()
        return [future.result() for future in futures]
    except BaseException:
        logger.warning("Stopping: running trainings finish first")
        raise
    finally:
        executor.shutdown(wait=True, cancel_futures=True)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    """All complete records; a line cut off by a crash is skipped."""
    if not path.is_file():
        return []
    records = []
    for number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        try:
            record = json.loads(line) if line.strip() else None
        except ValueError:
            logger.warning("%s, line %d is damaged and was ignored", path, number)
            continue
        if isinstance(record, dict):
            records.append(record)
    return records
