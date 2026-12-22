"""``mode='l2_hpo'``: a few proxy trainings around one version of the model, then the usual confirmation.

Each trial goes through ``L2Evaluator``, so isolation, integrity checks and scoring are those of a normal L2
run. Sampling uses Optuna's TPE if it is installed, and otherwise evenly spread points; both are
deterministic for a given seed and need no network.
"""

from __future__ import annotations

import itertools
import logging
import math
import random
import time
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Tuple, Union

from solarevo.tools.context import ExperimentNode, L1VerifierFn

from .hpo_space import Choices, HpoPlan, Scalar, make_plan
from .l2_proxy_runner import L2Evaluator, L2Failure, L2ProxyConfig, L2RunResult, Metrics, model_files

logger = logging.getLogger(__name__)

Params = Dict[str, Scalar]
_STARTUP_TRIALS = 2  # Optuna's default of 10 would make a search of 4 to 6 trials purely random


class Sampler(Protocol):
    def ask(self) -> Params: ...

    def tell(self, params: Params, value: Optional[float]) -> None:
        """Report the result of the last ``ask``; None for a failed trial."""


class SpreadSampler:
    """Evenly spread points: every dimension is cut into ``n`` parts, and each part is used once (Latin hypercube)."""

    def __init__(self, plan: HpoPlan, n: int, seed: int) -> None:
        rng = random.Random(seed)
        columns = {}
        for name, dimension in plan.dimensions.items():
            cells = rng.sample(range(n), n)
            if isinstance(dimension, Choices):
                columns[name] = [dimension.values[cell % len(dimension.values)] for cell in cells]
            else:
                columns[name] = [dimension.at((cell + rng.random()) / n) for cell in cells]
        self._points = iter([{name: column[i] for name, column in columns.items()} for i in range(n)])
        self._fallback = lambda: {
            name: rng.choice(dimension.values) if isinstance(dimension, Choices) else dimension.at(rng.random())
            for name, dimension in plan.dimensions.items()
        }

    def ask(self) -> Params:
        return next(self._points, None) or self._fallback()

    def tell(self, params: Params, value: Optional[float]) -> None:
        pass


class TpeSampler:
    """Optuna's TPE. The score of the present setting, which is known already, is its first observation."""

    def __init__(self, plan: HpoPlan, seed: int, known: Optional[float]) -> None:
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        self._optuna, self._plan = optuna, plan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
            sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=_STARTUP_TRIALS, multivariate=True)
        self._study = optuna.create_study(direction="maximize", sampler=sampler)
        self._distributions = {name: self._distribution(dimension) for name, dimension in plan.dimensions.items()}
        if known is not None and set(plan.current) == set(plan.dimensions):
            try:
                present = optuna.trial.create_trial(params=dict(plan.current), distributions=self._distributions, value=known)
                self._study.add_trial(present)
            except ValueError:
                pass  # the present setting lies outside the space
        self._trial: Any = None

    def _distribution(self, dimension: Any) -> Any:
        distributions = self._optuna.distributions
        if isinstance(dimension, Choices):
            return distributions.CategoricalDistribution(dimension.values)
        kind = distributions.IntDistribution if dimension.integer else distributions.FloatDistribution
        return kind(dimension.low, dimension.high, log=dimension.log)

    def ask(self) -> Params:
        self._trial = self._study.ask(self._distributions)
        return {
            name: value if isinstance(dimension := self._plan.dimensions[name], Choices) else dimension.clean(value)
            for name, value in self._trial.params.items()
        }

    def tell(self, params: Params, value: Optional[float]) -> None:
        if value is None:
            self._study.tell(self._trial, state=self._optuna.trial.TrialState.FAIL)
        else:
            self._study.tell(self._trial, value)


class GridSampler:
    """All combinations of a space so small that nothing has to be chosen."""

    def __init__(self, points: List[Params]) -> None:
        self._points = iter(points)

    def ask(self) -> Params:
        return next(self._points)

    def tell(self, params: Params, value: Optional[float]) -> None:
        pass


def make_sampler(plan: HpoPlan, n_trials: int, seed: int, known: Optional[float] = None) -> Tuple[Sampler, int]:
    """The sampler and the number of trials that make sense for ``plan``."""
    axes = [dimension.values for dimension in plan.dimensions.values() if isinstance(dimension, Choices)]
    if len(axes) == len(plan.dimensions) and math.prod(map(len, axes)) <= n_trials + 1:
        points = [dict(zip(plan.dimensions, values)) for values in itertools.product(*axes)]
        points = [point for point in points if point != plan.current][:n_trials]
        return GridSampler(points), len(points)
    try:
        return TpeSampler(plan, seed, known), n_trials
    except ImportError:
        logger.info("optuna is not installed; the HPO tries evenly spread settings instead of TPE")
        return SpreadSampler(plan, n_trials, seed), n_trials


class L2HpoTuner:
    """A ``tools.context.HpoTuner``.

    Args:
        config, baseline, on_l2_complete, pre_run_check: As for ``make_l2_verifier``.
        l1_verifier: Repeats the L1 check for every setting that changes the model, before it is trained.
        n_trials: Trainings per search, not counting the confirmation of the winner.
        total_timeout_s: Limit of the search as a whole; ``config.timeout_s`` still limits each training.
    """

    def __init__(
        self,
        config: L2ProxyConfig,
        baseline: Union[Metrics, Callable[[], Metrics]],
        *,
        l1_verifier: Optional[L1VerifierFn] = None,
        n_trials: int = 5,
        total_timeout_s: float = 1800.0,
        on_l2_complete: Optional[Callable[[ExperimentNode, Dict[str, Any]], None]] = None,
        pre_run_check: Optional[Callable[[Path], None]] = None,
    ) -> None:
        if n_trials < 1 or total_timeout_s <= 0:
            raise ValueError("n_trials and total_timeout_s must be positive")
        self._evaluator = L2Evaluator(config, baseline, on_l2_complete, pre_run_check)
        self._l1, self._n_trials, self._total_timeout_s = l1_verifier, n_trials, total_timeout_s

    def plan(self, workspace_root: Path, node: ExperimentNode, space: Mapping[str, Any]) -> Tuple[HpoPlan, Optional[float]]:
        plan = make_plan(Path(workspace_root).resolve(), self._evaluator.config, space)
        first_seed = str(self._evaluator.config.seed)
        known = (node.seed_scores or {}).get(first_seed, node.delta_gain) if node.parent_exp_id else 0.0
        return plan, known

    def run(self, workspace_root: Path, node: ExperimentNode, plan: Tuple[HpoPlan, Optional[float]]) -> Tuple[bool, Dict[str, Any]]:
        workspace = Path(workspace_root).resolve()
        space, known = plan
        path = workspace / space.config_rel
        original = path.read_text(encoding="utf-8")
        search = _Search(self._evaluator, self._l1, workspace, node, space, original)
        sampler, n_trials = make_sampler(space, self._n_trials, self._evaluator.config.seed, known)
        deadline = time.monotonic() + self._total_timeout_s
        winner: Optional[_Scored] = None
        try:
            for _ in range(n_trials):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    logger.warning("%s: the HPO stopped at its total time limit", node.exp_id)
                    break
                params = search.next_params(sampler)
                if params is None:
                    break
                sampler.tell(params, search.try_params(params, remaining))
            winner = search.best()
            path.write_text(space.render(original, winner.params) if winner else original, encoding="utf-8")
            if winner is None:
                return False, {**search.report(), **search.last_failure}
            details = self._evaluator.settle(workspace, node, winner.run, winner.gain)
            search.require_unchanged_code()
        except L2Failure as exc:  # the integrity of the workspace; no score of this search can be trusted
            path.write_text(original, encoding="utf-8")
            return False, {**search.report(), **exc.details}
        except BaseException:
            path.write_text(original, encoding="utf-8")
            raise
        return True, {**details, **search.report(), "changed_files": [space.config_rel], "hpo_best_params": winner.params}


class _Scored:
    def __init__(self, params: Params, run: L2RunResult, gain: Dict[str, Any]) -> None:
        self.params, self.run, self.gain = params, run, gain

    @property
    def rank(self) -> Tuple[bool, float]:
        return not self.gain["regression_guard_triggered"], self.gain["delta_gain"]


class _Search:
    """The trials of one search."""

    def __init__(
        self, evaluator: L2Evaluator, l1: Optional[L1VerifierFn], workspace: Path, node: ExperimentNode, plan: HpoPlan, original: str
    ) -> None:
        self._evaluator, self._l1, self._workspace, self._node, self._plan = evaluator, l1, workspace, node, plan
        self._original = original
        self._expected = model_files(workspace, evaluator.config.base_model)
        self._scored: List[_Scored] = []
        self._records: List[Dict[str, Any]] = []
        self._seen = [dict(plan.current)]
        self.last_failure: Dict[str, Any] = {"message": "The time limit of the HPO was reached before its first trial."}

    def require_unchanged_code(self) -> None:
        """Apart from the config, every trial must train the same files."""
        found = model_files(self._workspace, self._evaluator.config.base_model)
        if {**found, self._plan.config_rel: b""} != {**self._expected, self._plan.config_rel: b""} or self._plan.config_rel not in found:
            raise L2Failure("integrity", "Model code changed the files of its own directory while it ran; no score was accepted.")

    def next_params(self, sampler: Sampler, attempts: int = 20) -> Optional[Params]:
        """A setting that was not tried yet; None if the sampler finds no more."""
        for _ in range(attempts):
            params = sampler.ask()
            if params not in self._seen:
                self._seen.append(params)
                return params
            sampler.tell(params, None)
        return None

    def try_params(self, params: Params, remaining_s: float) -> Optional[float]:
        """Train one setting and return its gain; None if it failed."""
        config = self._evaluator.config
        (self._workspace / self._plan.config_rel).write_text(self._plan.render(self._original, params), encoding="utf-8")
        try:
            if self._l1 is not None and self._plan.changes_model:
                passed, info = self._l1(self._workspace, self._node)
                if not passed:
                    self._failed(params, "l1", {key: info[key] for key in ("message", "failure_tag") if key in info})
                    return None
            run, gain = self._evaluator.score(self._workspace, self._node.exp_id, timeout_s=min(config.timeout_s, remaining_s))
        except L2Failure as exc:
            if exc.kind == "integrity":
                raise
            self._failed(params, exc.kind, exc.details)
            return None
        finally:
            self.require_unchanged_code()
        self._scored.append(_Scored(params, run, gain))
        self._records.append({"params": params, "delta_gain": round(gain["delta_gain"], 6)})
        return gain["delta_gain"]

    def _failed(self, params: Params, kind: str, details: Dict[str, Any]) -> None:
        self._records.append({"params": params, "failed": kind})
        self.last_failure = {**details, "message": f"No trial of the HPO got a score. The last one:\n{details.get('message', kind)}"}

    def best(self) -> Optional[_Scored]:
        return max(self._scored, key=lambda scored: scored.rank, default=None)

    def report(self) -> Dict[str, Any]:
        return {"hpo_trials_used": len(self._records), "hpo_trials": self._records}
