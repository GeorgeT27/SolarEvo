"""``solarevo verify-l3``: train the best experiment of each traced episode in full and judge its L2 gain.

For ONE base model. Verdicts are appended to a JSONL file that ``solarevo export-sft --l3-verdicts`` reads:

* ``confirmed``: the gain is beyond the noise under L2 and L3, and no board regressed under L3;
* ``proxy_overfit``: beyond the noise under L2 only, or a board regressed under L3;
* ``neutral``: no gain under L2, or ``exp_0`` was the best; not trained;
* ``failed``: the L3 training crashed, timed out or did not pass an integrity check.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from solarevo.autoresearch.noise import estimate_noise
from solarevo.episode import ConfigError
from solarevo.runtime.sft_export import read_verdicts
from solarevo.runtime.trace_logger import TraceLogger
from solarevo.verifiers.l2_proxy_runner import L2ProxyConfig, Metrics, NotComparableError, compute_gain, mean_metrics
from solarevo.verifiers.offline_runs import (
    Budget,
    CandidateError,
    RunProxy,
    Variant,
    check_code_dir,
    digest,
    read_jsonl,
    run_jobs,
    scoring_code,
    setup_digest,
    train_variant,
)
from solarevo.verifiers.workspace import DEFAULT_FROZEN_DIRS, BaselineCache, WorkspaceManager, _code_digest

logger = logging.getLogger(__name__)

BASELINE = "exp_0"
_EPISODE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")  # what WorkspaceManager.create accepts


@dataclass(frozen=True)
class DataSource:
    """Where the data of an episode or station is. ``episode_id`` is None if the manifest does not name one."""

    station_id: str
    train_dir: str
    valid_dir: str
    episode_id: Optional[str] = None


@dataclass(frozen=True)
class L3FilterConfig:
    trace: Path
    base_model: str
    target_repo: Path
    artifacts_root: Path  # the runs_root of the episodes
    out: Path
    budget: Budget
    sources: Tuple[DataSource, ...]
    skip_other_stations: bool = False  # for a single source given by hand; a gap in a manifest is an error
    noise_delta: float = 0.002
    noise_seeds: int = 3
    confirm_seeds: int = 1
    seed: int = 42
    device: str = "auto"
    frozen_dirs: Tuple[str, ...] = DEFAULT_FROZEN_DIRS
    cache_dir: Optional[Path] = None  # default: l3_baseline_cache next to ``out``
    strict_base_model: bool = False
    workers: int = 1
    gpus: Tuple[str, ...] = ()

    @property
    def model_dir(self) -> Path:
        return self.target_repo / "forecast_backbones" / self.base_model

    @property
    def baseline_seeds(self) -> int:
        return max(self.noise_seeds, self.confirm_seeds)

    def manager(self) -> WorkspaceManager:
        return WorkspaceManager(self.target_repo, self.out.parent / "l3_workspaces", self.base_model, frozen_dirs=self.frozen_dirs)

    def l3_config(self, source: DataSource, seed: Optional[int] = None, gpu: Optional[str] = None) -> L2ProxyConfig:
        return self.budget.l2_config(train_dir=source.train_dir, valid_dir=source.valid_dir, base_model=self.base_model,
                                     seed=self.seed if seed is None else seed, device=self.device, cuda_visible_devices=gpu)

    def validate(self) -> None:
        if not self.trace.is_file():
            raise ConfigError(f"No such trace file: {self.trace}")
        if self.out.exists() and self.out.samefile(self.trace):
            raise ConfigError("The output would overwrite the trace")
        if not self.artifacts_root.is_dir():
            raise ConfigError(f"artifacts_root is not a directory: {self.artifacts_root}")
        for name in ("noise_seeds", "confirm_seeds", "workers"):
            if getattr(self, name) < 1:
                raise ConfigError(f"{name} must be at least 1")
        if self.noise_delta < 0:
            raise ConfigError("noise_delta must not be negative")
        if not self.sources:
            raise ConfigError(f"No data directories are known for {self.base_model}")
        for source in self.sources:
            for path in (source.train_dir, source.valid_dir):
                if not Path(path).exists():
                    raise ConfigError(f"The data of station {source.station_id} does not exist: {path}")
        try:
            self.manager()
            self.l3_config(self.sources[0])
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc


@dataclass(frozen=True)
class Baseline:
    """Scores of exp_0 under L3 by seed, and how much its gain moves with the seed."""

    fingerprint: str
    by_seed: Mapping[int, Metrics]
    noise: float


@dataclass(frozen=True)
class _Episode:
    episode_id: str
    record: Mapping[str, Any]
    source: DataSource
    l2_gain: Optional[float]
    l2_threshold: float
    code_dir: Path

    @property
    def best_exp_id(self) -> str:
        return str(self.record.get("best_exp_id", BASELINE))

    @property
    def l2_significant(self) -> bool:
        return self.best_exp_id != BASELINE and self.l2_gain is not None and self.l2_gain > self.l2_threshold


def judge(l2_significant: bool, l3: Optional[Mapping[str, Any]], delta: float) -> str:
    """The verdict from the L3 result, a ``compute_gain`` report or None for a failed training."""
    if not l2_significant:
        return "neutral"
    if l3 is None:
        return "failed"
    return "confirmed" if l3["delta_gain"] > delta and not l3["regression_guard_triggered"] else "proxy_overfit"


def is_borderline(l3: Mapping[str, Any], delta: float, noise: float, regression_threshold: float) -> bool:
    """Whether seed noise alone could change the verdict."""
    return abs(l3["delta_gain"] - delta) <= noise or any(abs(gain - regression_threshold) <= noise for gain in l3["board_gains"].values())


def verify_l3(config: L3FilterConfig, *, run_proxy: Optional[RunProxy] = None,
              on_verdict: Callable[[Dict[str, Any]], None] = lambda record: None) -> Dict[str, Any]:
    """Judge the episodes without a current verdict and return totals. ``on_verdict`` may be called from any worker."""
    config.validate()
    skipped: Counter[str] = Counter()
    episodes = _select(config, skipped)
    manager = config.manager()
    cache = BaselineCache(config.cache_dir or config.out.parent / "l3_baseline_cache")
    log = TraceLogger(config.out)
    known = read_verdicts(config.out) if config.out.is_file() else {}
    verdicts: Counter[str] = Counter()

    setups = {source: setup_digest(config.target_repo, config.frozen_dirs, [source.train_dir, source.valid_dir])
              for source in {_data(episode.source) for episode in episodes}}
    model_digest = _code_digest(config.model_dir)
    settings = [config.budget.to_dict(), config.seed, config.device, config.noise_delta, config.noise_seeds, config.confirm_seeds]

    pending: List[Tuple[_Episode, str]] = []
    for episode in episodes:
        code = None
        if episode.l2_significant:
            if not episode.code_dir.is_dir():
                logger.warning("%s: %s does not exist; was the episode run with keep_mutable?", episode.episode_id, episode.code_dir)
                skipped["missing_artifact"] += 1
                continue
            code = _code_digest(episode.code_dir)
        fingerprint = digest(setups[_data(episode.source)], model_digest, settings, code, episode.best_exp_id, episode.l2_gain, episode.l2_threshold)
        last = known.get(episode.episode_id, {})
        if last.get("fingerprint") == fingerprint and last.get("verdict") != "failed":
            skipped["already_verified"] += 1
            verdicts[last["verdict"]] += 1
        else:
            pending.append((episode, fingerprint))

    def finish(episode: _Episode, fingerprint: str, verdict: str, **details: Any) -> None:
        record = {"episode_id": episode.episode_id, "base_model": config.base_model, "station_id": episode.source.station_id,
                  "best_exp_id": episode.best_exp_id, "verdict": verdict, "l2_delta_gain": episode.l2_gain,
                  "l2_threshold": episode.l2_threshold, **details, "fingerprint": fingerprint}
        record = {key: value for key, value in record.items() if value is not None}
        log.write(record)
        verdicts[verdict] += 1
        on_verdict(record)

    to_train = []
    for episode, fingerprint in pending:
        if episode.l2_significant:
            to_train.append((episode, fingerprint))
        else:
            finish(episode, fingerprint, "neutral")

    # One baseline per station and split, all of them before the first candidate.
    baselines: Dict[Tuple[DataSource, str], Baseline] = {}

    def prepare(key: Tuple[DataSource, str], gpu: Optional[str]) -> None:
        try:
            baselines[key] = _baseline(config, manager, cache, *key, gpu, run_proxy)
        except (_BaselineFailed, NotComparableError) as exc:
            logger.error("Station %s: exp_0 has no L3 score, its episodes are left out: %s", key[0].station_id, exc)

    needed = list(dict.fromkeys(_baseline_key(episode) for episode, _ in to_train))
    run_jobs(needed, prepare, workers=config.workers, gpus=config.gpus)

    def work(job: Tuple[_Episode, str], gpu: Optional[str]) -> None:
        episode, fingerprint = job
        details = _train(config, manager, episode, baselines[_baseline_key(episode)], gpu, run_proxy)
        logger.info("%s: %s", episode.episode_id, details["verdict"])
        finish(episode, fingerprint, **details)

    ready = [job for job in to_train if _baseline_key(job[0]) in baselines]
    skipped["baseline_failed"] += len(to_train) - len(ready)
    run_jobs(ready, work, workers=config.workers, gpus=config.gpus)
    return {"base_model": config.base_model, "episodes": len(episodes), "verdicts": dict(sorted(verdicts.items())),
            "skipped": {reason: count for reason, count in sorted(skipped.items()) if count}, "verdicts_path": str(config.out)}


def _data(source: DataSource) -> DataSource:
    return replace(source, episode_id=None)


def _baseline_key(episode: _Episode) -> Tuple[DataSource, str]:
    return _data(episode.source), str(episode.record.get("split_group", ""))


# -- selection -------------------------------------------------------------------------------------


def _select(config: L3FilterConfig, skipped: "Counter[str]") -> List[_Episode]:
    """The episodes of this base model with their data, the last record of each. Raises ConfigError before any training."""
    records: Dict[str, Dict[str, Any]] = {}
    for record in read_jsonl(config.trace):
        episode_id = record.get("episode_id")
        if not isinstance(episode_id, str) or not _EPISODE_ID.fullmatch(episode_id):
            raise ConfigError(f"{config.trace} has a record with an unusable episode_id: {episode_id!r}")
        if episode_id in records:
            logger.warning("%s is in the trace twice; the last record counts", episode_id)
        records[episode_id] = record

    selected = []
    for episode_id, record in records.items():
        artifacts = config.artifacts_root / episode_id / "artifacts"
        base_model = record.get("base_model") or _model_of(artifacts, config.base_model)
        if base_model is None:
            logger.warning("%s: neither the trace nor %s tells its base model", episode_id, artifacts)
            skipped["missing_artifact"] += 1
            continue
        if base_model != config.base_model:
            if config.strict_base_model:
                raise ConfigError(f"{episode_id} is an episode of {base_model}, not of {config.base_model}")
            skipped["other_base_model"] += 1
            continue
        source = _source(config, episode_id, str(record.get("station_id")))
        if source is None:
            skipped["other_station"] += 1
            continue
        best = record.get("best_exp_id")
        gains = [segment["delta_gain"] for segment in record.get("segments", ()) if segment.get("exp_id") == best and "delta_gain" in segment]
        threshold = max(config.noise_delta, record.get("significance_delta") or 0.0)
        selected.append(_Episode(episode_id, record, source, gains[-1] if gains else None, threshold, artifacts / f"exp_{config.base_model}"))
    return selected


def _model_of(artifacts: Path, wanted: str) -> Optional[str]:
    """For traces without ``base_model``: the model whose code the episode left behind."""
    names = sorted(path.name.removeprefix("exp_") for path in artifacts.glob("exp_*") if path.is_dir())
    return wanted if wanted in names else names[0] if names else None


def _source(config: L3FilterConfig, episode_id: str, station_id: str) -> Optional[DataSource]:
    named = [source for source in config.sources if source.episode_id == episode_id]
    found = {replace(_data(source), station_id=station_id) for source in named or config.sources if named or source.station_id == station_id}
    if len(found) == 1:
        return found.pop()
    if found:
        raise ConfigError(f"{episode_id}: the manifest has different data for station {station_id}; give its episodes an episode_id")
    if config.skip_other_stations:
        return None
    raise ConfigError(f"{episode_id}: the manifest has no data for this episode or its station {station_id}")


# -- training --------------------------------------------------------------------------------------


class _BaselineFailed(RuntimeError):
    pass


def _baseline(config: L3FilterConfig, manager: WorkspaceManager, cache: BaselineCache, source: DataSource, split: str,
              gpu: Optional[str], run_proxy: Optional[RunProxy]) -> Baseline:
    """exp_0 under L3 with every seed, from the cache or from new trainings."""
    l3 = config.l3_config(source)
    seeds = range(config.seed, config.seed + config.baseline_seeds)

    def compute() -> Tuple[Mapping[str, Any], ...]:
        logger.info("Station %s: training exp_0 under L3 with %d seed(s)", source.station_id, len(seeds))
        runs: Dict[int, Metrics] = {}
        for seed in seeds:
            outcome = train_variant(manager, config.l3_config(source, seed, gpu), Variant(), run_proxy)
            if not outcome.ok:
                raise _BaselineFailed(f"seed {seed}, {outcome.failure_kind}: {outcome.message}")
            runs[seed] = outcome.metrics
        noise = estimate_noise([(metrics, {}) for metrics in runs.values()], l3).gain
        return runs[config.seed], {}, {"noise": noise, "seed_metrics": {str(seed): metrics for seed, metrics in runs.items()}}

    fingerprint = cache.fingerprint(
        station_id=source.station_id,
        split=split,
        data_files={"train": [source.train_dir], "valid": [source.valid_dir]},
        proxy_config={**l3.score_settings(), "level": "l3", "seeds": len(seeds)},
        model_dir=config.model_dir,
        extra_code_dirs=scoring_code(config.target_repo, config.frozen_dirs),
    )
    entry = cache.get_or_compute(fingerprint, compute)
    return Baseline(fingerprint, {int(seed): metrics for seed, metrics in entry.extras["seed_metrics"].items()}, entry.extras["noise"])


def _train(config: L3FilterConfig, manager: WorkspaceManager, episode: _Episode, baseline: Baseline, gpu: Optional[str],
           run_proxy: Optional[RunProxy]) -> Dict[str, Any]:
    """Train the best experiment under L3; again with more seeds if noise could change the verdict."""
    try:
        check_code_dir(episode.code_dir, config.base_model)
    except CandidateError as exc:
        return {"verdict": "failed", "failure_kind": "integrity", "message": str(exc)}
    variant = Variant(episode.best_exp_id, episode.code_dir)
    delta = max(config.noise_delta, baseline.noise)
    runs: Dict[int, Metrics] = {}
    duration = 0.0

    def train(seed: int) -> Optional[Dict[str, Any]]:
        nonlocal duration
        outcome = train_variant(manager, config.l3_config(episode.source, seed, gpu), variant, run_proxy)
        duration += outcome.duration_s
        if not outcome.ok:
            return {"verdict": "failed", "failure_kind": outcome.failure_kind, "message": f"Seed {seed}: {outcome.message}"}
        runs[seed] = outcome.metrics
        return None

    def gain() -> Dict[str, Any]:
        l3 = config.l3_config(episode.source)
        return compute_gain(mean_metrics(list(runs.values())), mean_metrics([baseline.by_seed[seed] for seed in runs]), l3)

    try:
        failure = train(config.seed)
        if failure is None:
            result = gain()
            if config.confirm_seeds > 1 and is_borderline(result, delta, baseline.noise, config.l3_config(episode.source).regression_threshold):
                for seed in range(config.seed + 1, config.seed + config.confirm_seeds):
                    if failure := train(seed):
                        break
                else:
                    result = gain()
    except NotComparableError as exc:
        failure = {"verdict": "failed", "failure_kind": "not_comparable", "message": str(exc)}
    common = {"l3_threshold": delta, "l3_noise": baseline.noise, "l3_seed_metrics": {str(seed): metrics for seed, metrics in runs.items()},
              "l3_duration_s": round(duration, 2)}
    if failure is not None:
        return {**failure, **common}
    return {
        "verdict": judge(episode.l2_significant, result, delta),
        "l3_delta_gain": result["delta_gain"],
        "l3_regression_guard_triggered": result["regression_guard_triggered"],
        "l3_regressed_boards": result["regressed_boards"],
        "l3_lost_metrics": result["lost_metrics"],
        "l3_board_gains": result["board_gains"],
        **common,
    }
