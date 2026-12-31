"""Assemble and run episodes: workspace, baseline, verifiers, diagnosis, environment, trace.

This is the programmatic side of ``solarevo run`` and ``solarevo batch``. Everything that needs a GPU, a
network or a trained model is reached through ``Components``, so tests replace those parts only.
"""

from __future__ import annotations

import dataclasses
import hashlib
import logging
import re
import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, get_args, get_type_hints

from solarevo.autoresearch.noise import estimate_noise
from solarevo.autoresearch.policy_prompts import DUAL_TRACK_PROMPT, OPEN_PROMPT
from solarevo.autoresearch.research_context import ContextModules, HintSource, ResearchContext
from solarevo.autoresearch.roi_ledger import Noise
from solarevo.paper_rag import OUTCOME_MODES, CardError, MethodCard, is_paper_kb, load_cards, load_hint_source
from solarevo.paper_rag.pasa import PaperLibrary
from solarevo.runtime import SolarEvoEnv, TraceLogger
from solarevo.runtime.llm_client import OpenAIChatClient
from solarevo.runtime.prompts import SYSTEM_PROMPT, with_tool_hints
from solarevo.runtime.runner import OpenAIRunner
from solarevo.tools import ToolContext, reward_telemetry
from solarevo.tools.context import HpoTuner, L1VerifierFn, L2VerifierFn, SnapshotIntegrityError
from solarevo.tools.experience import ExperienceError, ExperienceStore
from solarevo.tools.registry import prompt_hints
from solarevo.tools.train_log import LOG_FILE, STATE_FILE, locate_run_files, portable, training_log_summary
from solarevo.verifiers.l1_contract import make_l1_verifier
from solarevo.verifiers.l2_hpo_runner import L2HpoTuner
from solarevo.verifiers.l2_proxy_runner import L2ProxyConfig, L2RunResult, make_l2_verifier, run_l2_proxy
from solarevo.verifiers.workspace import BaselineCache, BaselineEntry, WorkspaceManager

logger = logging.getLogger(__name__)

POLICIES = {"dual_track": DUAL_TRACK_PROMPT, "base": SYSTEM_PROMPT, "open": OPEN_PROMPT}
_PAPER_TOOLS = {"search_papers", "read_paper_detail"}


class ConfigError(ValueError):
    """The request itself is wrong; nothing was started."""


class EpisodeCancelled(RuntimeError):
    """The batch was interrupted, so this episode stopped before its next LLM call."""


@dataclass(frozen=True)
class EpisodeConfig:
    """Settings of one episode; the keys of an episode YAML file. Relative paths start at the current directory.

    There is deliberately no field for the API key, only for the name of the variable that holds it.
    """

    target_repo: str = ""
    train_dir: str = ""
    valid_dir: str = ""
    model: str = ""
    base_model: str = "m6"
    station_id: str = "all"
    split_group: str = "held_in"
    episode_id: Optional[str] = None

    base_url: Optional[str] = None
    api_key_env: str = "OPENAI_API_KEY"
    reasoning_field: Optional[str] = "reasoning_content"
    request_params: Dict[str, Any] = field(default_factory=dict)  # temperature, max_tokens, ...

    max_trials: int = 5
    max_l1_retries: int = 3
    max_turns: int = 60

    policy: str = "dual_track"  # "base": plain prompt without ledger and attribution, for comparison; "open": facts without advice
    enabled_tools: Tuple[str, ...] = ()  # optional tools to offer, see solarevo.tools.registry.OPTIONAL_TOOLS
    experience_kb: Optional[str] = None  # directory for search_experience, see solarevo.tools.experience; None: built-in priors
    experience_domain: str = "pv"
    include_error_ceiling: Optional[bool] = None  # blocks of the prompts, see ContextModules; None: as the policy has it
    include_region_prior: Optional[bool] = None
    include_roi_ledger: Optional[bool] = None
    include_sibling_contrast: Optional[bool] = None
    include_hpo_ledger: Optional[bool] = None
    passive_hints: Optional[bool] = None
    include_code_outline: bool = True  # classes and functions of the model code with their lines, in each prompt
    compact_tool_history: bool = False  # shorten old tool results in the requests; for inference with a small context only
    paper_kb: Optional[str] = None  # directory of paper cards, or an offline PaSa knowledge base (with papers.sqlite)
    paper_outcomes: str = "read"  # off | read | write paper_outcomes.jsonl of a PaSa knowledge base; off outside held_in
    enable_sensitivity_probe: bool = False
    noise_seeds: int = 3  # trainings of exp_0 with different seeds, once per baseline, to measure the noise
    significance_delta: Optional[float] = None  # None: from noise_seeds

    epochs: float = 3.0
    max_steps: Optional[int] = None  # of L2 training; takes precedence over epochs
    seed: int = 42
    device: str = "auto"
    l2_timeout_s: float = 300.0
    l2_overrides: Dict[str, Any] = field(default_factory=dict)  # L2ProxyConfig.overrides
    cuda_visible_devices: Optional[str] = None

    confirm_seeds: int = 3  # a new best is trained with this many seeds and judged by the mean; 1: single seed
    allow_hpo: bool = True  # verify_and_run(mode='l2_hpo')
    hpo_n_trials: int = 5  # trainings per search
    hpo_trial_cost: int = 1  # of max_trials
    hpo_timeout_s: float = 1800.0  # per search; l2_timeout_s still limits each training

    runs_root: str = "runs"
    trace_out: Optional[str] = None  # default: <runs_root>/trace.jsonl
    cache_dir: Optional[str] = None  # default: <runs_root>/baseline_cache
    keep_mutable: bool = False

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any], required: Sequence[str] = ("target_repo", "train_dir", "valid_dir", "model")) -> "EpisodeConfig":
        """Check names and types. A key set to null takes its default, or None where None has a meaning."""
        hints = get_type_hints(cls)
        unknown = sorted(str(name) for name in values if name not in hints)
        if "api_key" in unknown:
            raise ConfigError("api_key must not be in a configuration; put it in an environment variable and name it in api_key_env")
        if unknown:
            raise ConfigError(f"Unknown settings: {', '.join(unknown)}")
        checked = {}
        for name, value in values.items():
            optional = type(None) in get_args(hints[name])
            if value is None and not optional:
                continue
            checked[name] = None if value is None else _cast(name, hints[name], value)
        config = cls(**checked)
        missing = [name for name in required if not getattr(config, name)]
        if missing:
            raise ConfigError(f"Missing settings: {', '.join(missing)}")
        if (config.reasoning_field or "").lower() == "none":
            config = dataclasses.replace(config, reasoning_field=None)
        return config

    def validate(self) -> None:
        """Check paths and limits, so that a mistake is reported before hours of work."""
        for name in ("target_repo", "train_dir", "valid_dir"):
            if not Path(getattr(self, name)).exists():
                raise ConfigError(f"{name} does not exist: {getattr(self, name)}")
        for name in ("max_trials", "max_turns", "noise_seeds", "confirm_seeds", "hpo_n_trials", "hpo_trial_cost"):
            if getattr(self, name) < 1:
                raise ConfigError(f"{name} must be at least 1")
        if self.max_l1_retries < 0:
            raise ConfigError("max_l1_retries must not be negative")
        if not self.hpo_timeout_s > 0:
            raise ConfigError("hpo_timeout_s must be positive")
        if self.policy not in POLICIES:
            raise ConfigError(f"policy must be one of {', '.join(POLICIES)}")
        if self.significance_delta is not None and self.significance_delta < 0:
            raise ConfigError("significance_delta must not be negative")
        if self.paper_outcomes not in OUTCOME_MODES:
            raise ConfigError(f"paper_outcomes must be one of {', '.join(OUTCOME_MODES)}")
        try:
            prompt_hints(self.enabled_tools)
        except ValueError as exc:
            raise ConfigError(f"enabled_tools: {exc}") from exc
        if _PAPER_TOOLS & set(self.enabled_tools) and not self.paper_kb:
            raise ConfigError("enabled_tools: the paper tools need a paper_kb")
        with self.libraries():
            pass
        source = self.hint_source()
        if callable(getattr(source, "close", None)):
            source.close()  # type: ignore[union-attr]
        try:
            self.workspace_manager()
            self.l2_config()
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc

    @property
    def trace_path(self) -> Path:
        return Path(self.trace_out or Path(self.runs_root, "trace.jsonl"))

    def paper_cards(self) -> List[MethodCard]:
        """The cards of a card library; none for a PaSa knowledge base, see ``hint_source``."""
        try:
            return load_cards(self.paper_kb) if self.paper_kb and not is_paper_kb(self.paper_kb) else []
        except CardError as exc:
            raise ConfigError(f"paper_kb: {exc}") from exc

    def hint_source(self, episode_id: str = "") -> Optional[HintSource]:
        """``PaSaHints`` or ``PaperHints`` for ``paper_kb``, whichever it holds; None without one."""
        if not self.paper_kb:
            return None
        try:
            return load_hint_source(self.paper_kb, outcomes=self.paper_outcomes, episode_id=episode_id or self.episode_id or "",
                                    split_group=self.split_group)
        except CardError as exc:
            raise ConfigError(f"paper_kb: {exc}") from exc

    @property
    def system_prompt(self) -> str:
        return with_tool_hints(POLICIES[self.policy], prompt_hints(self.enabled_tools))

    @property
    def context_modules(self) -> ContextModules:
        given = {name: value for name in ContextModules.__dataclass_fields__ if (value := getattr(self, name)) is not None}
        return dataclasses.replace(ContextModules.for_policy(self.policy), **given)

    @contextmanager
    def libraries(self) -> Iterator[Dict[str, Any]]:
        """What the optional tools search, as attributes for a ToolContext."""
        try:
            experience = ExperienceStore(self.experience_kb, self.experience_domain)
        except ExperienceError as exc:
            raise ConfigError(f"experience_kb: {exc}") from exc
        try:
            papers = PaperLibrary(self.paper_kb) if self.paper_kb and _PAPER_TOOLS & set(self.enabled_tools) else None
        except CardError as exc:
            raise ConfigError(f"paper_kb: {exc}") from exc
        try:
            yield {"experience": experience, "papers": papers}
        finally:
            if papers is not None:
                papers.close()

    def policy_record(self) -> Dict[str, Any]:
        """For the trace: the policy, and the blocks of the prompts where they are not those of the policy."""
        modules = self.context_modules
        changed = {} if modules == ContextModules.for_policy(self.policy) else {"context_modules": vars(modules).copy()}
        return {"policy": self.policy, "prompt_version": "sha256:" + hashlib.sha256(self.system_prompt.encode("utf-8")).hexdigest()[:16], **changed}

    def workspace_manager(self) -> WorkspaceManager:
        return WorkspaceManager(self.target_repo, self.runs_root, self.base_model, keep_mutable=self.keep_mutable)

    def l2_config(self) -> L2ProxyConfig:
        return L2ProxyConfig(
            train_dir=self.train_dir,
            valid_dir=self.valid_dir,
            base_model=self.base_model,
            epochs=self.epochs,
            max_steps=self.max_steps,
            seed=self.seed,
            device=self.device,
            timeout_s=self.l2_timeout_s,
            cuda_visible_devices=self.cuda_visible_devices,
            overrides=self.l2_overrides,
            confirm_seeds=self.confirm_seeds,
        )


_PATHS = {"target_repo", "train_dir", "valid_dir", "runs_root", "trace_out", "cache_dir", "paper_kb", "experience_kb"}


def _cast(name: str, hint: Any, value: Any) -> Any:
    kinds = [kind for kind in (get_args(hint) if type(None) in get_args(hint) else (hint,)) if kind is not type(None)]
    kind = kinds[0]
    if getattr(kind, "__origin__", None) is tuple:
        items = [item.strip() for item in value.split(",") if item.strip()] if isinstance(value, str) else value
        if not isinstance(items, (list, tuple)) or not all(isinstance(item, str) for item in items):
            raise ConfigError(f"{name} must be a list of names, got {value!r}")
        return tuple(items)
    if kind is bool or getattr(kind, "__origin__", None) is dict:
        expected = bool if kind is bool else Mapping
        if not isinstance(value, expected):
            raise ConfigError(f"{name} must be {'true or false' if kind is bool else 'a mapping'}, got {value!r}")
        return value
    if isinstance(value, (Mapping, list, bool)):
        raise ConfigError(f"{name} must be a single value, got {value!r}")
    if name in _PATHS:
        return str(Path(str(value)).expanduser().absolute())
    try:
        converted = kind(value)
    except (ValueError, OverflowError):  # int(inf)
        converted = None
    if converted is None or (kind is int and isinstance(value, float) and converted != value):
        raise ConfigError(f"{name} must be of type {kind.__name__}, got {value!r}")
    return converted


def _make_client(config: EpisodeConfig, api_key: Optional[str]) -> OpenAIChatClient:
    return OpenAIChatClient(
        config.model, base_url=config.base_url, api_key=api_key, reasoning_field=config.reasoning_field, **config.request_params
    )


def _run_baseline(workspace: Path, config: L2ProxyConfig) -> L2RunResult:
    return run_l2_proxy(workspace, config, "exp_0")


def _run_probe(workspace: Path, run: L2RunResult, config: L2ProxyConfig) -> Dict[str, Any]:
    from solarevo.diagnose.sensitivity_probe import run_sensitivity_probe

    return run_sensitivity_probe(workspace, run, config)


def _make_hpo_tuner(config: EpisodeConfig, l2_config: L2ProxyConfig, baseline: Mapping[str, Any], **parts: Any) -> HpoTuner:
    return L2HpoTuner(l2_config, baseline, n_trials=config.hpo_n_trials, total_timeout_s=config.hpo_timeout_s, **parts)


def _probe_python() -> Dict[str, Any]:
    from solarevo.check_env import probe_python

    return probe_python()


@dataclass(frozen=True)
class Components:
    """The parts of an episode that touch the network, run model code or train.

    ``make_client`` returns an object with ``model`` and ``complete(messages, tools)``;
    ``make_l2_verifier`` is called as ``f(l2_config, metrics, on_l2_complete=..., pre_run_check=...)``,
    ``make_hpo_tuner`` as ``f(config, l2_config, metrics, l1_verifier=..., on_l2_complete=..., pre_run_check=...)``.
    """

    make_client: Callable[[EpisodeConfig, Optional[str]], Any] = _make_client
    make_l1_verifier: Callable[[], L1VerifierFn] = make_l1_verifier
    run_baseline: Callable[[Path, L2ProxyConfig], L2RunResult] = _run_baseline
    make_l2_verifier: Callable[..., L2VerifierFn] = make_l2_verifier
    run_probe: Callable[[Path, L2RunResult, L2ProxyConfig], Dict[str, Any]] = _run_probe
    probe_python: Callable[[], Dict[str, Any]] = _probe_python
    make_hpo_tuner: Callable[..., HpoTuner] = _make_hpo_tuner


class _CancellableClient:
    """Raises before the next request once ``stop`` is set, which ends the episode the usual way."""

    def __init__(self, client: Any, stop: threading.Event) -> None:
        self._client, self._stop = client, stop
        self.model = client.model

    def complete(self, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]]) -> Dict[str, Any]:
        if self._stop.is_set():
            raise EpisodeCancelled("The batch was interrupted")
        return self._client.complete(messages, tools)


def run_episode(
    config: EpisodeConfig,
    components: Components = Components(),
    *,
    api_key: Optional[str] = None,
    stop: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """Run one episode and return its summary.

    The trace is written and the workspace removed in every case, also when this raises. The API key is
    only handed to the client; the caller must keep it out of ``os.environ``, which child processes that
    run model-written code inherit (see ``solarevo.cli``).
    """
    stop = stop or threading.Event()
    client = _CancellableClient(components.make_client(config, api_key), stop)
    trace = TraceLogger(config.trace_path, secrets=[api_key] if api_key else [])
    manager = config.workspace_manager()
    l2_config = config.l2_config()
    diagnosis = _diagnosis_module()

    with config.libraries() as libraries, manager.session(config.episode_id) as workspace:
        episode_id = workspace.parent.name
        if stop.is_set():
            raise EpisodeCancelled("The batch was interrupted")
        baseline, cached = _baseline(config, l2_config, components, workspace, manager.mutable_rel, diagnosis)
        logger.info("%s: baseline %s, starting the episode", episode_id, "from cache" if cached else "computed")

        noise = Noise(**baseline.extras["noise"])
        by_seed = {int(seed): metrics for seed, metrics in baseline.extras.get("seed_metrics", {}).items()}
        l2_config = dataclasses.replace(l2_config, seed_baselines=by_seed)
        l1_verifier = components.make_l1_verifier()
        ctx = ToolContext(
            workspace,
            model_dir=manager.mutable_rel,
            snapshots_root=manager.snapshots_root(workspace),
            diagnoses={"exp_0": baseline.diagnosis} if baseline.diagnosis else {},
            max_trials=config.max_trials,
            max_l1_retries=config.max_l1_retries,
            significance_delta=noise.gain,
            l1_verifier=l1_verifier,
            allow_hpo=config.allow_hpo,
            hpo_trial_cost=config.hpo_trial_cost,
        )
        ctx.papers, ctx.experience = libraries["papers"], libraries["experience"]
        ctx.store_run_files("exp_0", baseline.extras.get("run_files", {}))
        callback = diagnosis.make_l2_diagnosis_callback(ctx, covariates=config.valid_dir) if diagnosis else None
        ctx.l2_verifier = components.make_l2_verifier(
            l2_config, baseline.metrics, on_l2_complete=callback, pre_run_check=manager.verify_frozen
        )
        if config.allow_hpo:
            ctx.hpo_tuner = components.make_hpo_tuner(
                config, l2_config, baseline.metrics, l1_verifier=l1_verifier, on_l2_complete=callback, pre_run_check=manager.verify_frozen
            )
        metadata = {
            "episode_id": episode_id,
            "base_model": config.base_model,
            "station_id": config.station_id,
            "split_group": config.split_group,
            **config.policy_record(),
            "significance_delta": round(noise.gain, 4),
        }
        hints = config.hint_source(episode_id) if config.context_modules.passive_hints else None
        context = ResearchContext(noise=noise, probe=baseline.extras.get("probe"), hints=hints, modules=config.context_modules)
        env = SolarEvoEnv(ctx, metadata=metadata, system_prompt=config.system_prompt, max_steps=config.max_turns, context_provider=context,
                          include_code_outline=config.include_code_outline, enabled_tools=config.enabled_tools)
        try:
            record = OpenAIRunner(env, client, trace, compact_tool_history=config.compact_tool_history).run()
            _settle_hints(context, ctx, env, episode_id)
        finally:
            if callable(getattr(hints, "close", None)):
                hints.close()  # type: ignore[union-attr]
            if config.keep_mutable:
                # An episode that ends on its budget leaves the last experiment in place, not the best one.
                try:
                    restored, message = ctx.restore_snapshot(env.episode_record()["best_exp_id"])
                except SnapshotIntegrityError as exc:  # must not hide why the episode ended
                    restored, message = False, str(exc)
                if not restored:
                    logger.warning("%s: the kept model code is not the best experiment: %s", episode_id, message)

    nodes = [node for node in ctx.lineage.values() if node.parent_exp_id is not None and node.trial_kind != "hpo"]
    best = ctx.lineage[record["best_exp_id"]]
    summary = {
        "episode_id": episode_id,
        "best_exp_id": best.exp_id,
        "delta_gain": 0.0 if best.parent_exp_id is None else best.delta_gain,
        "termination_reason": record["termination_reason"],
        "trials_used": ctx.used_trials,
        # Every patch is a new experiment, so these count single L1 attempts.
        "l1_checked": sum(node.l1_passed or node.failure_tag is not None for node in nodes),
        "l1_passed": sum(node.l1_passed for node in nodes),
        "significance_delta": round(noise.gain, 4),
        "confirmed_multi_seed": best.confirmed_multi_seed,
        **reward_telemetry(ctx),
        "baseline_cached": cached,
        "trace_path": str(config.trace_path),
    }
    if config.keep_mutable:
        summary["artifact_path"] = str(workspace.parent / "artifacts" / Path(manager.mutable_rel).name)
    return {key: value for key, value in summary.items() if value is not None}


def _settle_hints(context: ResearchContext, ctx: ToolContext, env: SolarEvoEnv, episode_id: str) -> None:
    """Record what each shown paper was worth; a failure here must not cost the finished episode."""
    try:
        written = context.settle(ctx, env.segments)
    except Exception:  # noqa: BLE001
        logger.exception("%s: the paper outcomes were not recorded", episode_id)
        return
    if written:
        logger.info("%s: recorded %d paper outcomes", episode_id, written)


def _diagnosis_module() -> Optional[ModuleType]:
    """The diagnosis kernel, or None where numpy/pandas are missing: episodes then run without diagnoses."""
    try:
        from solarevo.diagnose import pv_diagnose
    except ImportError as exc:
        logger.warning("Running without diagnoses: %s", exc)
        return None
    return pv_diagnose


def _baseline(
    config: EpisodeConfig,
    l2_config: L2ProxyConfig,
    components: Components,
    workspace: Path,
    model_rel: str,
    diagnosis: Optional[ModuleType],
) -> Tuple[BaselineEntry, bool]:
    """Scores, diagnosis, noise and probe of exp_0, from the cache or from new proxy runs. The flag tells which."""
    computed = False
    seeds = config.noise_seeds if config.significance_delta is None else 1

    def diagnose(run: L2RunResult) -> Dict[str, Any]:
        if diagnosis is None or run.pred_parquet_path is None:
            return {}
        return diagnosis.build_diagnosis(run.pred_parquet_path, metrics=run.metrics, covariates=config.valid_dir)

    def compute() -> Tuple[Mapping[str, Any], ...]:
        nonlocal computed
        computed = True
        logger.info("%s: no cached baseline, training exp_0 with %d seed(s)", workspace.parent.name, seeds)
        run = components.run_baseline(workspace, l2_config).raise_for_failure()
        bundle = diagnose(run)
        if bundle and (log := training_log_summary(run.run_dir, run.log_path)):
            bundle["summary"]["training_log_summary"] = log
        extras: Dict[str, Any] = {}
        found = locate_run_files(run.run_dir, run.log_path)
        if files := portable(found.get(LOG_FILE), found.get(STATE_FILE)):  # paths of this workspace mean nothing to a later episode
            extras["run_files"] = {name: text.replace(f"{workspace}/", "") for name, text in files.items()}
        if config.enable_sensitivity_probe:
            try:
                extras["probe"] = components.run_probe(workspace, run, l2_config)
            except Exception as exc:  # optional information
                logger.warning("%s: no sensitivity probe: %s", workspace.parent.name, exc)
        runs = [(run.metrics, bundle.get("summary", {}))]
        for offset in range(1, seeds):
            other = components.run_baseline(workspace, dataclasses.replace(l2_config, seed=l2_config.seed + offset)).raise_for_failure()
            runs.append((other.metrics, diagnose(other).get("summary", {})))
        if seeds > 1:  # confirmed experiments are compared with exp_0 trained with the same seeds
            extras["seed_metrics"] = {str(l2_config.seed + offset): metrics for offset, (metrics, _) in enumerate(runs)}
        extras["noise"] = estimate_noise(runs, l2_config).to_dict()
        return run.metrics, bundle, extras

    cache = BaselineCache(config.cache_dir or Path(config.runs_root, "baseline_cache"))
    code = [workspace / "pipelines", workspace / "interfaces"]
    if diagnosis is not None:
        code.append(Path(diagnosis.__file__).parent)  # a changed diagnosis must not be served from the cache
    code.append(Path(estimate_noise.__code__.co_filename).parent)
    fingerprint = cache.fingerprint(
        station_id=config.station_id,
        split=config.split_group,
        data_files={"train": [config.train_dir], "valid": [config.valid_dir]},
        proxy_config={**l2_config.score_settings(), "noise_seeds": seeds, "probe": config.enable_sensitivity_probe},
        model_dir=workspace / model_rel,
        extra_code_dirs=code,
    )
    entry = cache.get_or_compute(fingerprint, compute)
    if config.enable_sensitivity_probe and not computed and "probe" not in entry.extras:
        logger.warning("%s: the cached baseline has no sensitivity probe, because it failed back then; delete %s to try again",
                       workspace.parent.name, cache.cache_dir / f"{fingerprint}.json")
    if config.significance_delta is not None:
        noise = {**entry.extras["noise"], "gain": config.significance_delta}
        entry = dataclasses.replace(entry, extras={**entry.extras, "noise": noise})
    return entry, not computed


# -- batch -----------------------------------------------------------------------------------------


class _GpuPool:
    """Hands out the least busy GPU, in turn among equally busy ones."""

    def __init__(self, gpus: Sequence[str]) -> None:
        self._load = dict.fromkeys(gpus, 0)
        self._lock = threading.Lock()

    @contextmanager
    def lease(self) -> Iterator[Optional[str]]:
        if not self._load:
            yield None
            return
        with self._lock:
            gpu = min(self._load, key=self._load.__getitem__)
            self._load[gpu] = self._load.pop(gpu) + 1  # to the end, so that ties go round
        try:
            yield gpu
        finally:
            with self._lock:
                self._load[gpu] -= 1


def run_batch(
    configs: Sequence[EpisodeConfig],
    components: Components = Components(),
    *,
    workers: int = 1,
    gpus: Sequence[str] = (),
    api_keys: Mapping[str, str] = {},
    on_result: Callable[[Dict[str, Any]], None] = lambda result: None,
) -> Dict[str, Any]:
    """Run episodes in ``workers`` threads and return totals. A failed episode does not stop the others.

    Threads suffice: training and model code run in child processes, the rest mostly waits for the LLM.
    ``on_result`` gets each summary, or ``{"error": ...}``, in this thread as episodes finish. If this
    thread is interrupted, running episodes stop at their next LLM call, log their trace and clean up.
    """
    pool, stop = _GpuPool(gpus), threading.Event()
    results: List[Dict[str, Any]] = []

    def work(config: EpisodeConfig) -> Dict[str, Any]:
        with pool.lease() as gpu:
            if gpu is not None:
                config = dataclasses.replace(config, cuda_visible_devices=gpu)
            try:
                return run_episode(config, components, api_key=api_keys.get(config.api_key_env), stop=stop)
            except Exception as exc:
                logger.debug("Episode failed", exc_info=True)
                failed = {"episode_id": config.episode_id, "station_id": config.station_id, "error": f"{type(exc).__name__}: {exc}"}
                return {key: value for key, value in failed.items() if value is not None}

    executor = ThreadPoolExecutor(workers, thread_name_prefix="episode")
    try:
        pending = {executor.submit(work, config) for config in configs}
        while pending:
            # The timeout lets this thread notice a signal that the system delivered to another one.
            done, pending = wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)
            for future in done:
                results.append(future.result())
                on_result(results[-1])
    except BaseException:
        stop.set()
        logger.warning("Stopping: running episodes finish their current step, then log and clean up")
        raise
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
    return _totals(configs, results)


def _totals(configs: Sequence[EpisodeConfig], results: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    finished = [result for result in results if "error" not in result]
    checked = sum(result["l1_checked"] for result in finished)
    gains = [result["delta_gain"] for result in finished if "delta_gain" in result]
    totals = {
        "episodes": len(results),
        "succeeded": len(finished),
        "failed": len(results) - len(finished),
        "l1_pass_rate": round(sum(result["l1_passed"] for result in finished) / checked, 4) if checked else None,
        "mean_delta_gain": round(sum(gains) / len(gains), 6) if gains else None,
        "trace_paths": sorted({str(config.trace_path) for config in configs}),
    }
    return {key: value for key, value in totals.items() if value is not None}


def parse_gpus(text: str) -> List[str]:
    gpus = [part.strip() for part in text.split(",") if part.strip()]
    if not gpus or not all(re.fullmatch(r"[\w-]+", gpu) for gpu in gpus):  # indices or GPU-/MIG- identifiers
        raise ConfigError(f"--gpus must be a comma-separated list such as 0,1, got {text!r}")
    return gpus
