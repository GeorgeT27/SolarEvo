"""``solarevo calibrate-l2``: which short L2 budget ranks variants of ONE model like the full L3 training does?

Every candidate and the unchanged ``exp_0`` are trained with every budget. Gains are relative to ``exp_0``
under the same budget. Results are appended to ``<out>/<base_model>/runs.jsonl`` as they arrive, so an
interrupted calibration continues where it stopped.
"""

from __future__ import annotations

import json
import logging
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from solarevo.episode import ConfigError, parse_gpus
from solarevo.runtime.trace_logger import TraceLogger
from solarevo.tools.context import ExperimentNode, L1VerifierFn
from solarevo.verifiers.l1_contract import make_l1_verifier
from solarevo.verifiers.l2_proxy_runner import L2ProxyConfig, NotComparableError, compute_gain
from solarevo.verifiers.offline_runs import (
    NAME,
    Budget,
    CandidateError,
    Outcome,
    RunProxy,
    Variant,
    _is_number,
    digest,
    read_jsonl,
    run_jobs,
    setup_digest,
    train_variant,
)
from solarevo.verifiers.workspace import DEFAULT_FROZEN_DIRS, WorkspaceManager

logger = logging.getLogger(__name__)

BASELINE = "exp_0"


class CalibrationError(RuntimeError):
    """No report is possible, because exp_0 has no L3 score."""


# -- statistics ------------------------------------------------------------------------------------


def average_ranks(values: Sequence[float]) -> List[float]:
    """Ranks from 1; equal values share the mean of their ranks."""
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start
        while end + 1 < len(order) and values[order[end + 1]] == values[order[start]]:
            end += 1
        for position in range(start, end + 1):
            ranks[order[position]] = (start + end) / 2 + 1
        start = end + 1
    return ranks


def spearman_rho(first: Sequence[float], second: Sequence[float]) -> Optional[float]:
    """Pearson correlation of the average ranks; None if one side has fewer than two distinct values."""
    a, b = average_ranks(first), average_ranks(second)
    if len(set(a)) < 2 or len(set(b)) < 2:
        return None
    mean = (len(a) + 1) / 2
    covariance = sum((x - mean) * (y - mean) for x, y in zip(a, b))
    return covariance / math.sqrt(sum((x - mean) ** 2 for x in a) * sum((y - mean) ** 2 for y in b))


def pairwise_agreement(l2: Sequence[float], l3: Sequence[float], noise_delta: float) -> Tuple[Optional[float], int]:
    """Share of the pairs with ``|L3(i) - L3(j)| > noise_delta`` that L2 puts in the same order, and their number.

    Each pair counts once. A tie in L2 is a disagreement: L2 did not see a difference that is there.
    """
    pairs = [(l2[i] - l2[j], l3[i] - l3[j]) for i in range(len(l3)) for j in range(i) if abs(l3[i] - l3[j]) > noise_delta]
    return (sum(x * y > 0 for x, y in pairs) / len(pairs) if pairs else None), len(pairs)


def _top(values: Sequence[float], k: int) -> List[int]:
    return sorted(range(len(values)), key=lambda index: -values[index])[:k]  # stable: ties keep their order


def top_k_recall(l2: Sequence[float], l3: Sequence[float], k: int = 3) -> Optional[float]:
    best = set(_top(l3, k))
    return len(best & set(_top(l2, k))) / len(best) if best else None


def top1_regret(l2: Sequence[float], l3: Sequence[float]) -> Optional[float]:
    """How much L3 gain is lost by taking the winner of L2."""
    return max(l3) - l3[_top(l2, 1)[0]] if l3 else None


# -- configuration ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Candidate:
    variant: Variant
    tier: Optional[str] = None

    @property
    def id(self) -> str:
        return self.variant.exp_id


_REQUIRED = ("target_repo", "base_model", "train_dir", "valid_dir", "station_id", "l2_budgets", "l3_budget")


@dataclass(frozen=True)
class CalibrationConfig:
    """The keys of a calibration YAML file. Relative paths start at the current directory."""

    target_repo: Path
    base_model: str
    train_dir: Path
    valid_dir: Path
    station_id: str
    l2_budgets: Tuple[Budget, ...]
    l3_budget: Budget
    candidates: Tuple[Candidate, ...] = ()  # none: only measure how the scores of exp_0 grow with the budget
    frozen_dirs: Tuple[str, ...] = DEFAULT_FROZEN_DIRS
    device: str = "auto"
    seed: int = 42
    noise_delta: float = 0.002
    run_l1_preflight: bool = True
    top_k: int = 3
    min_spearman: float = 0.75
    min_pairwise: float = 0.85
    min_candidates: int = 6  # with a score under both budgets, exp_0 included
    min_comparable_pairs: int = 10
    out: Path = Path("runs/calibration")
    workers: int = 1
    gpus: Tuple[str, ...] = ()

    @classmethod
    def from_mapping(cls, values: Any) -> "CalibrationConfig":
        if not isinstance(values, Mapping):
            raise ConfigError("The calibration settings must be a mapping")
        if unknown := sorted(map(str, set(values) - set(cls.__dataclass_fields__))):
            raise ConfigError(f"Unknown settings: {', '.join(unknown)}")
        if missing := [name for name in _REQUIRED if values.get(name) in (None, "", [])]:
            raise ConfigError(f"Missing settings: {', '.join(missing)}")
        checked: Dict[str, Any] = {name: value for name, value in values.items() if value is not None}
        for name in ("target_repo", "train_dir", "valid_dir", "out"):
            if name in checked:
                checked[name] = Path(str(checked[name])).expanduser().absolute()
        for name in ("base_model", "station_id", "device"):
            if name in checked:
                checked[name] = str(checked[name])
        for name, low in (("seed", 0), ("top_k", 1), ("min_candidates", 2), ("min_comparable_pairs", 1), ("workers", 1)):
            if name in checked and (type(checked[name]) is not int or checked[name] < low):
                raise ConfigError(f"{name} must be an integer of at least {low}, got {checked[name]!r}")
        for name in ("noise_delta", "min_spearman", "min_pairwise"):
            if name in checked and (not _is_number(checked[name]) or checked[name] < 0):
                raise ConfigError(f"{name} must be a non-negative number, got {checked[name]!r}")
        if not isinstance(checked.get("run_l1_preflight", True), bool):
            raise ConfigError("run_l1_preflight must be true or false")
        for name in ("l2_budgets", "candidates", "frozen_dirs"):
            if not isinstance(checked.get(name, []), (list, tuple)):
                raise ConfigError(f"{name} must be a list")
        if "frozen_dirs" in checked:
            checked["frozen_dirs"] = tuple(map(str, checked["frozen_dirs"]))
        if "gpus" in checked:
            gpus = checked["gpus"]
            checked["gpus"] = tuple(parse_gpus(",".join(map(str, gpus)) if isinstance(gpus, (list, tuple)) else str(gpus)))
        checked["l2_budgets"] = tuple(Budget.from_mapping(item, f"l2_budgets[{index}]") for index, item in enumerate(checked["l2_budgets"]))
        checked["l3_budget"] = Budget.from_mapping(checked["l3_budget"], "l3_budget", "l3")
        checked["candidates"] = tuple(_candidate(item, f"candidates[{index}]") for index, item in enumerate(checked.get("candidates", ())))
        config = cls(**checked)
        _require_unique("budget name", [budget.name for budget in config.budgets])
        _require_unique("candidate id", [BASELINE, *(candidate.id for candidate in config.candidates)])
        return config

    @property
    def budgets(self) -> Tuple[Budget, ...]:
        return (*self.l2_budgets, self.l3_budget)

    @property
    def model_dir(self) -> Path:
        return self.target_repo / "forecast_backbones" / self.base_model

    @property
    def result_dir(self) -> Path:
        return self.out / self.base_model

    def manager(self) -> WorkspaceManager:
        return WorkspaceManager(self.target_repo, self.result_dir / "workspaces", self.base_model, frozen_dirs=self.frozen_dirs)

    def l2_config(self, budget: Budget, gpu: Optional[str] = None) -> L2ProxyConfig:
        return budget.l2_config(train_dir=str(self.train_dir), valid_dir=str(self.valid_dir), base_model=self.base_model,
                                seed=self.seed, device=self.device, cuda_visible_devices=gpu)

    def validate(self) -> None:
        """Check paths and every candidate, so that a mistake is reported before hours of training."""
        for name in ("target_repo", "train_dir", "valid_dir"):
            if not getattr(self, name).exists():
                raise ConfigError(f"{name} does not exist: {getattr(self, name)}")
        try:
            self.manager()
            for budget in self.budgets:
                self.l2_config(budget)
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc
        for candidate in self.candidates:
            try:
                candidate.variant.check(self.model_dir, self.base_model)
            except CandidateError as exc:
                raise ConfigError(f"Candidate {candidate.id}: {exc}") from exc


def _require_unique(what: str, names: Sequence[str]) -> None:
    if repeated := sorted({name for name in names if names.count(name) > 1}):
        raise ConfigError(f"The {what} is reserved or used twice: {', '.join(repeated)}")


def _candidate(values: Any, where: str) -> Candidate:
    if not isinstance(values, Mapping):
        raise ConfigError(f"{where} must be a mapping")
    if unknown := sorted(map(str, set(values) - {"id", "tier", "code_dir", "config_overrides"})):
        raise ConfigError(f"{where}: unknown settings: {', '.join(unknown)}")
    name, code_dir, overrides = values.get("id"), values.get("code_dir"), values.get("config_overrides") or {}
    if not isinstance(name, str) or not NAME.fullmatch(name):
        raise ConfigError(f"{where}: id must consist of letters, digits, '.', '_' and '-', got {name!r}")
    if not isinstance(overrides, Mapping):
        raise ConfigError(f"{where}: config_overrides must be a mapping")
    if not code_dir and not overrides:
        raise ConfigError(f"{where}: set code_dir, config_overrides or both; {BASELINE} is included automatically")
    path = Path(str(code_dir)).expanduser().absolute() if code_dir else None
    tier = values.get("tier")
    return Candidate(Variant(name, path, dict(overrides)), None if tier is None else str(tier))


# -- execution -------------------------------------------------------------------------------------


def calibrate(config: CalibrationConfig, *, run_proxy: Optional[RunProxy] = None, l1_verifier: Optional[L1VerifierFn] = None) -> Dict[str, Any]:
    """Run what is missing in ``runs.jsonl``, write ``report.json`` and return the report."""
    config.validate()
    manager = config.manager()
    log = TraceLogger(config.result_dir / "runs.jsonl")
    setup = setup_digest(config.target_repo, config.frozen_dirs, [config.train_dir, config.valid_dir])
    candidates = (Candidate(Variant(BASELINE)), *config.candidates)
    keys = {
        (candidate.id, budget.name): digest(setup, candidate.variant.digest(config.model_dir), config.l2_config(budget).score_settings())
        for candidate in candidates
        for budget in config.budgets
    }
    done: Dict[Tuple[str, str], Outcome] = {}
    for record in read_jsonl(log.path):
        key = (record.get("candidate_id"), record.get("budget_name"))
        if record.get("ok") is True and key in keys and record.get("fingerprint") == keys[key]:
            done[key] = Outcome(True, record["metrics"], record["duration_s"])
    if done:
        logger.info("%s: %d of %d runs are already recorded", config.base_model, len(done), len(keys))

    def finish(candidate: Candidate, budget: Budget, outcome: Outcome) -> None:
        key = (candidate.id, budget.name)
        log.write({"base_model": config.base_model, "candidate_id": candidate.id, "budget_name": budget.name, "seed": config.seed,
                   "fingerprint": keys[key], "ok": outcome.ok, "metrics": outcome.metrics, "duration_s": outcome.duration_s,
                   "failure_kind": outcome.failure_kind, "message": outcome.message or None})
        done[key] = outcome
        logger.info("%s, %s: %s", candidate.id, budget.name, f"{outcome.duration_s:g} s" if outcome.ok else f"failed ({outcome.failure_kind})")

    def missing(candidate: Candidate) -> List[Budget]:
        return [budget for budget in config.budgets if (candidate.id, budget.name) not in done]

    if config.run_l1_preflight:
        verifier = l1_verifier or make_l1_verifier()

        def preflight(candidate: Candidate, gpu: Optional[str]) -> None:
            passed, message = _preflight(manager, candidate.variant, verifier)
            if not passed:
                for budget in missing(candidate):
                    finish(candidate, budget, Outcome(False, failure_kind="l1", message=message))

        run_jobs([c for c in config.candidates if missing(c)], preflight, workers=config.workers, gpus=())

    # exp_0 first, longest budget first: without its L3 score everything else would be wasted.
    baseline, others = candidates[0], candidates[1:]

    def train(job: Tuple[Candidate, Budget], gpu: Optional[str]) -> None:
        candidate, budget = job
        finish(candidate, budget, train_variant(manager, config.l2_config(budget, gpu), candidate.variant, run_proxy))

    run_jobs([(baseline, budget) for budget in reversed(missing(baseline))], train, workers=config.workers, gpus=config.gpus)
    reference = done[BASELINE, config.l3_budget.name]
    if not reference.ok:
        raise CalibrationError(f"{BASELINE} failed under the L3 budget ({reference.failure_kind}): {reference.message}")
    run_jobs([(candidate, budget) for candidate in others for budget in missing(candidate)], train, workers=config.workers, gpus=config.gpus)

    report = build_report(config, done)
    path = config.result_dir / "report.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)
    return report


def _preflight(manager: WorkspaceManager, variant: Variant, verifier: L1VerifierFn) -> Tuple[bool, str]:
    with manager.session() as workspace:
        variant.apply(workspace / manager.mutable_rel, manager.base_model)
        node = ExperimentNode(exp_id=variant.exp_id, parent_exp_id=BASELINE, action_type="calibration", hypothesis="")
        passed, details = verifier(workspace, node)
        return passed, "" if passed else str(details.get("message", "L1 failed"))


# -- report ----------------------------------------------------------------------------------------


def build_report(config: CalibrationConfig, outcomes: Mapping[Tuple[str, str], Outcome]) -> Dict[str, Any]:
    """Compare every L2 budget with L3 and recommend the fastest faithful one."""
    ids = [BASELINE, *(candidate.id for candidate in config.candidates)]
    tiers = {candidate.id: candidate.tier for candidate in config.candidates if candidate.tier}
    results = {name: {budget.name: _result(config, budget, outcomes, name) for budget in config.budgets} for name in ids}
    l3 = config.l3_budget.name

    budgets = []
    for budget in config.l2_budgets:
        common = [name for name in ids if all("delta_gain" in results[name][key] for key in (budget.name, l3))]
        l2_gains, l3_gains = ([results[name][key]["delta_gain"] for name in common] for key in (budget.name, l3))
        agreement, pairs = pairwise_agreement(l2_gains, l3_gains, config.noise_delta)
        seconds = [statistics.fmean(results[name][key]["duration_s"] for name in common) if common else None for key in (budget.name, l3)]
        entry: Dict[str, Any] = {
            **budget.to_dict(),
            "common_candidates": len(common),
            "spearman_rho": spearman_rho(l2_gains, l3_gains),
            "pairwise_agreement_outside_noise": agreement,
            "comparable_pairs": pairs,
            "top_k": config.top_k,
            "top_k_recall": top_k_recall(l2_gains, l3_gains, config.top_k),
            "top1_regret": top1_regret(l2_gains, l3_gains),
            "mean_duration_s": seconds[0],
            "speedup_vs_l3": seconds[1] / seconds[0] if seconds[0] and seconds[1] else None,
        }
        entry["rejected_because"] = _objections(config, entry)
        failure = outcomes[BASELINE, budget.name]
        if not failure.ok:  # the budget itself does not work, so say that instead of listing its undefined statistics
            cause = (failure.message.splitlines() or [""])[-1]
            entry["rejected_because"] = [f"{BASELINE} failed under this budget ({failure.failure_kind}): {cause}"]
        budgets.append(entry)

    faithful = [entry for entry in budgets if not entry["rejected_because"]]
    chosen = min(faithful, key=lambda entry: entry["mean_duration_s"], default=None)
    warnings = []
    if chosen and set(config.frozen_dirs) != set(DEFAULT_FROZEN_DIRS):
        warnings.append("This calibration used its own frozen_dirs, which `solarevo run` cannot set; episodes with this model may not start")
    return {
        "base_model": config.base_model,
        "station_id": config.station_id,
        "seed": config.seed,
        "noise_delta": config.noise_delta,
        "thresholds": {name: getattr(config, name) for name in ("min_spearman", "min_pairwise", "min_candidates", "min_comparable_pairs")},
        "l3_budget": config.l3_budget.to_dict(),
        "l2_budgets": budgets,
        "candidates": [{"id": name, **({"tier": tiers[name]} if name in tiers else {}), "results": results[name]} for name in ids],
        "recommended_budget": chosen["name"] if chosen else None,
        "diagnosis": [] if chosen else _advice(config, budgets),
        "warnings": warnings,
        "suggested_episode_snippet": _snippet(config, chosen["name"]) if chosen else None,
    }


def _result(config: CalibrationConfig, budget: Budget, outcomes: Mapping[Tuple[str, str], Outcome], name: str) -> Dict[str, Any]:
    outcome, baseline = outcomes[name, budget.name], outcomes[BASELINE, budget.name]
    if not outcome.ok:
        return {"failure_kind": outcome.failure_kind, "message": outcome.message}
    result: Dict[str, Any] = {"metrics": outcome.metrics, "duration_s": outcome.duration_s}
    if not baseline.ok:
        return {**result, "failure_kind": "not_comparable", "message": f"{BASELINE} failed under this budget"}
    try:
        return {**result, **compute_gain(outcome.metrics, baseline.metrics, config.l2_config(budget))}
    except NotComparableError as exc:
        return {**result, "failure_kind": "not_comparable", "message": str(exc)}


def _objections(config: CalibrationConfig, entry: Mapping[str, Any]) -> List[str]:
    found = []
    for name, limit in (("common_candidates", config.min_candidates), ("comparable_pairs", config.min_comparable_pairs),
                        ("spearman_rho", config.min_spearman), ("pairwise_agreement_outside_noise", config.min_pairwise)):
        value = entry[name]
        if value is None or value < limit:
            found.append(f"{name} {'is undefined' if value is None else f'{value:.4g}'}, at least {limit:g} needed")
    return found


def _advice(config: CalibrationConfig, budgets: Sequence[Mapping[str, Any]]) -> List[str]:
    if not config.candidates:
        return ["There are no candidates: only the scores of exp_0 were measured. Add 10 to 15 good, neutral and bad variants to compare rankings."]
    advice = []
    if broken := [entry["name"] for entry in budgets if any(reason.startswith(BASELINE) for reason in entry["rejected_because"])]:
        advice.append(f"{BASELINE} itself failed under {', '.join(broken)}: check timeout_s, the length and the schedule overrides of these budgets.")
        budgets = [entry for entry in budgets if entry["name"] not in broken]
    if any(entry["common_candidates"] < config.min_candidates or entry["comparable_pairs"] < config.min_comparable_pairs for entry in budgets):
        advice.append("Too little evidence for some budgets: add candidates with clearly different L3 gains, and check the failed runs.")
    if any(entry["common_candidates"] >= config.min_candidates and entry["comparable_pairs"] >= config.min_comparable_pairs for entry in budgets):
        advice += ["L2 ranks differently from L3: add a budget with more epochs or steps.",
                   "Adapt the schedule to the short training: train.warmup_steps or warmup_ratio, or train.pct_start for a OneCycle schedule (m6).",
                   "Or keep the time constant and train longer on a stratified subset of the data."]
    return advice


def _snippet(config: CalibrationConfig, name: str) -> str:
    """Settings for configs/episode_<base_model>_*.yaml."""
    import yaml

    budget = next(budget for budget in config.l2_budgets if budget.name == name)
    # max_steps takes precedence over epochs, so a value left in the file must be reset.
    length = {"max_steps": budget.max_steps} if budget.epochs is None else {"epochs": budget.epochs, "max_steps": None}
    overrides = json.loads(json.dumps(budget.overrides))
    return yaml.safe_dump({"base_model": config.base_model, **length, "l2_timeout_s": budget.timeout_s, "l2_overrides": overrides}, sort_keys=False)


def summary(config: CalibrationConfig, report: Mapping[str, Any]) -> Dict[str, Any]:
    """The report without the results of single runs."""
    return {**{key: value for key, value in report.items() if key != "candidates"},
            "failed_runs": sum("failure_kind" in result for candidate in report["candidates"] for result in candidate["results"].values()),
            "report_path": str(config.result_dir / "report.json")}


def with_overrides(values: Any, **given: Any) -> Any:
    """File settings with the command line options that were given."""
    return {**values, **{key: value for key, value in given.items() if value is not None}} if isinstance(values, Mapping) else values
