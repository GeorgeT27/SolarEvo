"""Two-layer diagnosis of PV forecasts: the numbers a text-only agent reads instead of plots.

``build_diagnosis`` turns ``predictions.parquet`` into one JSON-able bundle ``{section: content}``:

- ``summary`` (layer 1) is what ``get_diagnosis`` returns by default and what the first prompt shows.
- ``hourly``, ``stations``, ``worst_cases`` and ``compare`` (layer 2) are read on demand.

Conventions:
- Errors are ``forecast - truth`` in percent of station capacity; a positive bias is an over-forecast.
- A window's element i targets ``timestamp_win + (i + 1) * step_minutes`` on the local clock.
- Regimes, horizons and the error tail use daytime targets (06:00-20:00) only. Nights are trivially right
  and would hide differences; they appear in ``diurnal_profile``, ``hourly`` and ``residual_dynamics``.
- A value that cannot be computed is left out. No section contains null or NaN.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple, Union

import numpy as np

from solarevo.tools.context import ExperimentNode, ToolContext
from solarevo.tools.protocol import diagnosis_sections

from ._windows import Table, Windows, load_windows

logger = logging.getLogger(__name__)

Bundle = Dict[str, Any]
TrainerState = Union[Mapping[str, Any], str, Path]

BOARDS = ("ods_ultra_short", "ods_short", "nanwang_ultra_short", "nanwang_short")
DAY_HOURS = range(6, 20)
PERIODS = {
    "night_20_06": (20, 21, 22, 23, 0, 1, 2, 3, 4, 5),
    "sunrise_06_09": (6, 7, 8),
    "noon_10_14": (10, 11, 12, 13),
    "sunset_15_19": (15, 16, 17, 18),
}
HORIZONS = (("ultra_short", 4), ("d1", 24), ("d2", 48), ("beyond", math.inf))  # name, end in hours
ACF_LAGS = (1, 4, 16, 96)
NOT_AVAILABLE = "n/a"  # keeps table columns aligned without null
NEGLIGIBLE = 1e-6  # of capacity: below this an error is rounding noise and ratios of it mean nothing


@dataclass(frozen=True)
class DiagnosisConfig:
    """Defaults fit 15-minute data; a prediction length is never assumed.

    Args:
        ramp_threshold: Change per 15 minutes, as a fraction of capacity, that counts as a cloud ramp. The
            steepest clear-sky change is about 0.065.
        ramp_halo_steps: Steps on either side of a ramp that also belong to the cloudy regime, so that the
            error of a late forecast is counted there.
        max_lag_steps: Largest forecast delay searched for.
        max_windows: Larger tables are reduced to this many windows, which keeps one diagnosis under a second.
            Neighbouring windows overlap almost entirely, so little is lost. The choice depends only on the
            number of windows: experiments scored on the same data are compared on the same windows.
        min_ramp_share: Below this share of daytime steps an irradiance forecast is too smooth to split
            regimes, and the measured power is used instead.
    """

    step_minutes: int = 15
    timezone: str = "Asia/Shanghai"
    ramp_threshold: float = 0.08
    ramp_halo_steps: int = 2
    max_lag_steps: int = 8
    min_ramp_share: float = 0.01
    max_windows: Optional[int] = 4000
    ghi_column: str = "general_ghi_predict"
    prompt_columns: Tuple[str, ...] = ("tsfm_cov_predict", "tsfm_predict")
    top_k_stations: int = 3
    top_k_cases: int = 3
    case_steps: int = 8

    @property
    def ramp_per_step(self) -> float:
        return self.ramp_threshold * self.step_minutes / 15


@dataclass
class _Errors:
    """Arrays shared by all sections. ``error`` is 0 where ``valid`` is False."""

    data: Windows
    valid: np.ndarray
    day: np.ndarray  # valid daytime steps
    error: np.ndarray
    squared: np.ndarray
    ramp: np.ndarray  # daytime steps in the cloudy regime
    clear: np.ndarray  # daytime steps in the clear, stable regime
    regime_source: str


def build_diagnosis(
    predictions: Table,
    *,
    exp_id: str = "exp_0",
    metrics: Optional[Mapping[str, Optional[float]]] = None,
    baseline_metrics: Optional[Mapping[str, Optional[float]]] = None,
    covariates: Optional[Table] = None,
    trainer_state: Optional[TrainerState] = None,
    references: Optional[Mapping[str, Bundle]] = None,
    config: DiagnosisConfig = DiagnosisConfig(),
) -> Bundle:
    """Compute the diagnosis bundle of one experiment.

    Args:
        predictions: Frame or parquet path with ``station``, ``timestamp_win``, ``cap``,
            ``observe_power_future`` and ``observe_power_predict``; covariate columns are used if present.
        metrics: Scores of the four boards; a board that is None is left out.
        baseline_metrics: Scores of ``exp_0``, only needed when ``references`` has no diagnosis of it.
        covariates: Frame, parquet file or directory with the irradiance and/or prompt forecast, joined on
            station and issue time.
        trainer_state: Content or path of a Hugging Face ``trainer_state.json``.
        references: Bundles to compare with, by experiment id. Flat dictionaries are skipped.

    Raises:
        ValueError: The table lacks a standard column or has nothing to evaluate.
    """
    data = load_windows(
        predictions,
        covariates,
        step_minutes=config.step_minutes,
        timezone=config.timezone,
        ghi_column=config.ghi_column,
        prompt_columns=config.prompt_columns,
        max_windows=config.max_windows,
    )
    errors = _prepare(data, config)
    summaries = {name: summary for name, bundle in (references or {}).items() if (summary := _summary(bundle))}
    baseline = summaries.get("exp_0", {}).get("scores") or baseline_metrics or {}

    summary = {
        "meta": {
            "exp_id": exp_id,
            "n_stations": len(data.stations),
            "n_windows": data.total_windows,
            "sampled_windows": len(data.station) if len(data.station) < data.total_windows else None,
            "pred_len": data.pred.shape[1],
            "regime_source": errors.regime_source,
            "dropped_stations": data.dropped_stations or None,
            "missing_truth_ratio": _round(np.isnan(data.true).mean(), 4) or None,
        },
        "scores": _scores(metrics or {}, baseline),
        "regime_breakdown": _regimes(errors, config),
        "prompt_baseline": _prompt_baseline(errors),
        "diurnal_profile": None,
        "horizon_decay": _horizons(errors, config),
        "tail_and_physics": _tail(errors),
        "residual_dynamics": _residual_dynamics(errors),
        "training_dynamics": _training_dynamics(trainer_state),
    }
    summary["diurnal_profile"], hourly = _time_of_day(errors)
    summary = _compact(summary)
    bundle = {
        "summary": summary,
        "hourly": hourly,
        "stations": _stations(errors, config),
        "worst_cases": _worst_cases(errors, config),
        "compare": _compare(summary, summaries),
    }
    return _compact(bundle)


def make_l2_diagnosis_callback(
    ctx: ToolContext,
    *,
    covariates: Optional[Table] = None,
    baseline_metrics: Optional[Mapping[str, Optional[float]]] = None,
    config: DiagnosisConfig = DiagnosisConfig(),
) -> Callable[[ExperimentNode, Dict[str, Any]], None]:
    """Build the ``on_l2_complete`` hook that fills ``ctx.diagnoses[exp_id]`` after every L2 run.

    The context needs the verifier and the hook needs the context, so attach the verifier last::

        ctx = ToolContext(workspace, diagnoses={"exp_0": baseline_bundle})
        ctx.l2_verifier = make_l2_verifier(config, metrics, on_l2_complete=make_l2_diagnosis_callback(ctx))

    ``compare`` uses ``exp_0`` and the nearest ancestor that has a diagnosis: the direct parent is often
    an intermediate patch that never reached L2.
    """

    def on_l2_complete(node: ExperimentNode, details: Dict[str, Any]) -> None:
        path = details.get("pred_parquet_path")
        if not path:
            logger.warning("%s produced no prediction table, so it has no diagnosis", node.exp_id)
            return
        ancestor = node.parent_exp_id
        while ancestor is not None and not _summary(ctx.diagnoses.get(ancestor)):
            ancestor = ctx.lineage[ancestor].parent_exp_id
        names = dict.fromkeys(name for name in (ancestor, "exp_0") if name in ctx.diagnoses and name != node.exp_id)
        ctx.diagnoses[node.exp_id] = build_diagnosis(
            path,
            exp_id=node.exp_id,
            metrics=details.get("metrics"),
            baseline_metrics=baseline_metrics,
            covariates=covariates,
            trainer_state=_find_trainer_state(details.get("run_dir")),
            references={name: ctx.diagnoses[name] for name in names},
            config=config,
        )
        seeds = {name: details[name] for name in ("seed_scores", "seed_mean", "seed_std", "confirmed_multi_seed") if name in details}
        if "confirmed_multi_seed" in seeds:  # the scores are the mean of these runs, everything else is from the first
            for name in ("seed_mean", "seed_std"):
                if name in seeds:
                    seeds[name] = round(seeds[name], 4)
            seeds["seed_scores"] = {seed: round(score, 4) for seed, score in seeds["seed_scores"].items()}
            ctx.diagnoses[node.exp_id]["summary"]["multi_seed"] = seeds

    return on_l2_complete


# -- shared arrays and helpers ---------------------------------------------------------------------


def _prepare(data: Windows, config: DiagnosisConfig) -> _Errors:
    valid = np.isfinite(data.true) & np.isfinite(data.pred)
    daytime = (data.hour >= DAY_HOURS.start) & (data.hour < DAY_HOURS.stop)
    error = np.where(valid, data.pred - data.true, 0.0)
    day = valid & daytime

    source, level = "ghi", _usable_irradiance(data, day, config)
    if level is None:
        source, level = "power_ramp", data.true
    ramp = _ramp_zone(level, config)
    known = day & np.isfinite(level)  # a step without irradiance belongs to no regime
    return _Errors(data, valid, day, error, error**2, known & ramp, known & ~ramp, source)


def _ramp_zone(values: np.ndarray, config: DiagnosisConfig) -> np.ndarray:
    """Steps next to a change above the threshold. ``values`` are fractions of a rated value."""
    jumps = np.abs(np.diff(values, axis=1)) >= config.ramp_per_step  # jump j is between steps j and j + 1
    zone = np.zeros(values.shape, dtype=bool)
    steps = values.shape[1]
    for offset in range(-config.ramp_halo_steps, config.ramp_halo_steps + 2):
        first, last = max(0, offset), min(steps, steps - 1 + offset)
        if first < last:
            zone[:, first:last] |= jumps[:, first - offset : last - offset]
    return zone


def _usable_irradiance(data: Windows, day: np.ndarray, config: DiagnosisConfig) -> Optional[np.ndarray]:
    """Irradiance as a fraction of each station's peak; None if absent, full of gaps, or without any clouds."""
    if data.ghi is None or not day.any():
        return None
    level = np.full_like(data.ghi, np.nan)
    for station in range(len(data.stations)):
        rows = _station_rows(data, station)
        values = data.ghi[rows][np.isfinite(data.ghi[rows])]
        peak = np.quantile(values, 0.999) if values.size else 0.0
        if peak > 0:
            level[rows] = data.ghi[rows] / peak
    if np.isnan(level[day]).mean() > 0.1 or _ramp_zone(level, config)[day].mean() < config.min_ramp_share:
        return None
    return level


def _round(value: Any, digits: int) -> Optional[float]:
    """A plain float, or None if it is not finite."""
    value = float(value)
    return round(value, digits) + 0.0 if math.isfinite(value) else None  # + 0.0 turns -0.0 into 0.0


def _percent(value: Any) -> Optional[float]:
    return _round(100 * float(value), 2)


def _ratio(numerator: float, denominator: float) -> Optional[float]:
    return _round(numerator / denominator, 2) if denominator > NEGLIGIBLE else None


def _error_pair(count: float, total: float, total_squared: float) -> Optional[Dict[str, Any]]:
    if not count:
        return None
    return {"nrmse_pct": _percent(math.sqrt(total_squared / count)), "bias_pct": _percent(total / count)}


def _masked_pair(errors: _Errors, mask: np.ndarray) -> Optional[Dict[str, Any]]:
    return _error_pair(mask.sum(), errors.error[mask].sum(), errors.squared[mask].sum())


def _compact(value: Any) -> Any:
    """Drop None and empty containers at every level."""
    if isinstance(value, Mapping):
        items = {key: _compact(item) for key, item in value.items()}
        return {key: item for key, item in items.items() if item is not None and item != {} and item != []}
    return value


def _summary(bundle: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    """The summary of a two-layer bundle; None for a flat dictionary, whose keys mean something else."""
    if not isinstance(bundle, Mapping):
        return None
    sections = diagnosis_sections(bundle)
    return sections["summary"] if sections is bundle else None


# -- layer 1 ---------------------------------------------------------------------------------------


def _scores(metrics: Mapping[str, Optional[float]], baseline: Mapping[str, Any]) -> Dict[str, Any]:
    def known(source: Mapping[str, Any]) -> Dict[str, float]:
        return {board: source[board] for board in BOARDS if source.get(board) is not None}

    now, before = known(metrics), known(baseline)
    scores: Dict[str, Any] = {board: _round(score, 2) for board, score in now.items()}
    scores["delta_vs_exp_0"] = {board: _round(now[board] - before[board], 2) for board in now if board in before}
    return scores


def _regimes(errors: _Errors, config: DiagnosisConfig) -> Dict[str, Any]:
    day_count = errors.day.sum()
    result: Dict[str, Any] = {"overall": _masked_pair(errors, errors.day)}
    for name, mask in (("clear_sky", errors.clear), ("cloudy_ramp", errors.ramp)):
        if mask.any():
            result[name] = {
                **_masked_pair(errors, mask),
                "ratio": _round(mask.sum() / day_count, 2),
                "mse_share_pct": _mse_shares(errors.data.true[mask], errors.data.pred[mask]),
                "rescale_share_pct": _rescale_share(errors.data.true[mask], errors.data.pred[mask]),
            }
    if "cloudy_ramp" in result:
        result["cloudy_ramp"].update(_ramp_timing(errors, config))
        if "clear_sky" in result:
            rmse = [math.sqrt(errors.squared[mask].mean()) for mask in (errors.ramp, errors.clear)]
            result["ramp_to_clear_ratio"] = _ratio(*rmse)
    return result


def _mse_shares(true: np.ndarray, pred: np.ndarray) -> Optional[Dict[str, Any]]:
    """MSE = (mean difference)^2 + (std difference)^2 + 2 * std * std * (1 - correlation).

    In words: a constant offset, too flat or too lively a curve, and the wrong timing.
    """
    bias = (pred.mean() - true.mean()) ** 2
    amplitude = (pred.std() - true.std()) ** 2
    covariance = ((pred - pred.mean()) * (true - true.mean())).mean()
    phase = max(0.0, 2 * (pred.std() * true.std() - covariance))
    mse = bias + amplitude + phase
    if mse <= NEGLIGIBLE**2:
        return None
    return {name: round(100 * part / mse) for name, part in (("bias2", bias), ("amplitude", amplitude), ("phase", phase))}


def _rescale_share(true: np.ndarray, pred: np.ndarray) -> Optional[int]:
    """Share of the MSE that stretching the curve around its mean would remove; negative if it must shrink.

    Unlike the amplitude share this is 0 for the best possible forecast, which is flatter than the truth
    because it cannot contain what nobody can know.
    """
    mse = ((pred - true) ** 2).mean()
    if mse <= NEGLIGIBLE**2 or pred.std() <= NEGLIGIBLE:
        return None
    missing = ((pred - pred.mean()) * (true - true.mean())).mean() / pred.std() - pred.std()
    return round(100 * math.copysign(missing**2, missing) / mse)


def _ramp_timing(errors: _Errors, config: DiagnosisConfig) -> Dict[str, Any]:
    """How late the forecast follows measured ramps, and how often it moves the same way at the same step."""
    true_change = np.diff(errors.data.true, axis=1)
    pred_change = np.diff(errors.data.pred, axis=1)
    rows, steps = np.nonzero((np.abs(true_change) >= config.ramp_per_step) & errors.day[:, 1:])
    if not len(rows):
        return {}
    change = true_change[rows, steps]

    def response(lag: int) -> Tuple[np.ndarray, np.ndarray]:
        inside = (steps + lag >= 0) & (steps + lag < pred_change.shape[1])
        moved = np.full(len(rows), np.nan)
        moved[inside] = pred_change[rows[inside], steps[inside] + lag]
        return moved, np.isfinite(moved)

    def similarity(lag: int) -> float:
        moved, known = response(lag)
        norm = math.sqrt((moved[known] ** 2).sum() * (change[known] ** 2).sum())
        # Few ramps have a partner at a long lag in a short window; those would win by chance.
        return float((moved[known] * change[known]).sum() / norm) if known.mean() >= 0.5 and norm > 0 else 0.0

    # Shortest first: among equally good lags the smallest is the answer.
    lags = sorted(range(-config.max_lag_steps, config.max_lag_steps + 1), key=abs)
    scores = [similarity(lag) for lag in lags]
    best = int(np.argmax(scores))
    moved, known = response(0)
    lag = lags[best] if scores[best] >= 0.2 else None
    return {
        "ramp_lag_steps": lag,
        "shift_share_pct": _shift_share(errors, lag) if lag else None,
        "ramp_dir_acc": _round((np.sign(moved[known]) == np.sign(change[known])).mean(), 2) if known.any() else None,
    }


def _shift_share(errors: _Errors, lag: int) -> int:
    """Share of the MSE around ramps that moving the forecast by ``lag`` steps removes; negative if it adds."""
    steps = np.arange(errors.data.pred.shape[1]) + lag
    inside = (steps >= 0) & (steps < len(steps))
    shifted = np.full(errors.data.pred.shape, np.nan)
    shifted[:, inside] = errors.data.pred[:, steps[inside]]
    known = errors.ramp & np.isfinite(shifted)
    before = errors.squared[known].sum()
    return round(100 * (1 - ((shifted - errors.data.true)[known] ** 2).sum() / before)) if before > 0 else 0


def _prompt_baseline(errors: _Errors) -> Optional[Dict[str, Any]]:
    """The hint forecast the model receives, scored on the same daytime steps."""
    prompt = errors.data.prompt
    if prompt is None:
        return None
    known = errors.day & np.isfinite(prompt)
    if not known.any():
        return None
    level, hint_level = np.abs(errors.data.true[known]).mean(), np.abs(prompt[known]).mean()
    if not level / 20 <= hint_level <= level * 20:
        logger.warning("The prompt forecast is %.3g of capacity where the truth is %.3g; ignoring it as a different unit",
                       hint_level, level)
        return None
    hint_squared = np.where(known, prompt - errors.data.true, 0.0) ** 2

    def skill(mask: np.ndarray) -> Optional[float]:
        mask = mask & known
        reference = hint_squared[mask].sum()
        return _round(100 * (1 - math.sqrt(errors.squared[mask].sum() / reference)), 1) if reference > 0 else None

    counted = known.any(axis=1)
    model_sum, hint_sum = np.where(known, errors.squared, 0.0).sum(axis=1), hint_squared.sum(axis=1)
    return {
        "nrmse_pct": _percent(math.sqrt(hint_squared[known].mean())),
        "clear_sky_skill_pct": skill(errors.clear),
        "cloudy_ramp_skill_pct": skill(errors.ramp),
        "window_win_rate": _round((model_sum < hint_sum)[counted].mean(), 3),
    }


def _time_of_day(errors: _Errors) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """The four periods of the summary and the hourly section, from the same hourly sums."""
    hours = errors.data.hour[errors.valid]

    def by_hour(values: Optional[np.ndarray] = None) -> np.ndarray:
        return np.bincount(hours, None if values is None else values[errors.valid], minlength=24)

    count, total, squared, true = by_hour(), by_hour(errors.error), by_hour(errors.squared), by_hour(errors.data.true)
    periods: Dict[str, Any] = {"columns": "[nrmse_pct, bias_pct]"}
    for name, members in PERIODS.items():
        pair = _error_pair(*(part[list(members)].sum() for part in (count, total, squared)))
        periods[name] = list(pair.values()) if pair else None
    present = [hour for hour in range(24) if count[hour]]
    hourly = {
        "hour": present,
        "nrmse_pct": [_round(100 * math.sqrt(squared[hour] / count[hour]), 1) for hour in present],
        "bias_pct": [_round(100 * total[hour] / count[hour], 1) for hour in present],
        "true_mean_pct": [round(100 * true[hour] / count[hour]) for hour in present],
    }
    return periods, hourly


def _horizons(errors: _Errors, config: DiagnosisConfig) -> Dict[str, Any]:
    steps = errors.day.shape[1]
    shown: Dict[str, Any] = {}
    rmse: Dict[str, float] = {}
    start = 0
    for name, hours in HORIZONS:
        stop = int(min(steps, hours * 60 // config.step_minutes))
        if stop > start:
            mask = errors.day[:, start:stop]
            if mask.any():
                rmse[name] = math.sqrt(errors.squared[:, start:stop][mask].mean())
                shown[f"{name}_{start + 1}_{stop}"] = _percent(rmse[name])
            start = stop
    result: Dict[str, Any] = {"nrmse_pct": shown}
    for name in ("d1", "d2"):
        if name in rmse and "ultra_short" in rmse:
            result[f"{name}_to_ultra_ratio"] = _ratio(rmse[name], rmse["ultra_short"])
    return result


def _tail(errors: _Errors) -> Dict[str, Any]:
    data = errors.data
    absolute = np.sort(np.abs(errors.error[errors.day]))
    finite = np.isfinite(data.pred)
    predicted = data.pred[finite]
    result: Dict[str, Any] = {}
    if absolute.size:
        result["abs_err_pct"] = {f"p{q}": _percent(np.quantile(absolute, q / 100)) for q in (50, 90, 99)}
        if absolute[-1] > NEGLIGIBLE:
            largest = absolute[-math.ceil(0.05 * absolute.size) :]
            result["top_5pct_mse_share"] = _round((largest**2).sum() / (absolute**2).sum(), 3)
    result.update(
        negative_pred_ratio=_round((predicted < -NEGLIGIBLE).mean(), 4),
        over_cap_ratio=_round((predicted > 1 + NEGLIGIBLE).mean(), 4),
        nonfinite_pred_ratio=_round(1 - finite.mean(), 4) or None,
        high_power_peak_bias_pct=_peak_bias(errors),
    )
    return result


def _peak_bias(errors: _Errors) -> Optional[float]:
    """Bias where each station produces its highest 10 % of daytime power; negative means clipped peaks.

    Relative to the station, because many stations never come near their rated capacity.
    """
    total = count = 0
    for station in range(len(errors.data.stations)):
        rows = _station_rows(errors.data, station)
        mask = errors.day[rows]
        true = errors.data.true[rows][mask]
        if true.size and (high := (true >= np.quantile(true, 0.9)) & (true > 0)).any():
            total += errors.error[rows][mask][high].sum()
            count += high.sum()
    return _percent(total / count) if count else None


def _residual_dynamics(errors: _Errors) -> Dict[str, Any]:
    """Structure left in the error along the lead time, night included so that the series has no gaps."""
    valid, error = errors.valid, errors.error
    steps = error.shape[1]
    result: Dict[str, Any] = {}
    for lag in ACF_LAGS:
        if lag < steps:
            both = valid[:, :-lag] & valid[:, lag:]
            result[f"acf_lag{lag}"] = _correlation(error[:, :-lag], error[:, lag:], both)

    # Missing steps count as "no deviation"; windows that are mostly missing are left out.
    known = valid.sum(axis=1)
    rows = known >= max(2, steps / 2)
    if rows.any():
        mean = error[rows].sum(axis=1) / known[rows]
        centred = np.where(valid[rows], error[rows] - mean[:, None], 0.0)
        power = (np.abs(np.fft.rfft(centred, axis=1)) ** 2).mean(axis=0)[1:]
        if power.sum() > NEGLIGIBLE**2:
            peak = int(np.argmax(power))
            result["dominant_period_steps"] = _round(steps / (peak + 1), 1)
            result["period_power_share"] = _round(power[peak] / power.sum(), 2)

    halves = [error[:, part][valid[:, part]] for part in (slice(None, steps // 2), slice(steps // 2, None))]
    if all(half.size > 1 for half in halves):
        early, late = halves
        result["half_mean_shift_pct"] = _percent(late.mean() - early.mean())
        result["half_std_ratio"] = _ratio(late.std(), early.std())
    return result


def _correlation(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> Optional[float]:
    a, b = a[mask], b[mask]
    if a.size < 2:
        return None
    a, b = a - a.mean(), b - b.mean()
    norm = math.sqrt((a @ a) * (b @ b))
    return _round((a @ b) / norm, 2) if norm > NEGLIGIBLE**2 * a.size else None


def _training_dynamics(state: Optional[TrainerState]) -> Optional[Dict[str, Any]]:
    """Loss summary. An unreadable state costs this block only, never the diagnosis."""
    if state is None:
        return None
    try:
        if not isinstance(state, Mapping):
            state = json.loads(Path(state).read_text(encoding="utf-8"))
        history = [entry for entry in state["log_history"] if isinstance(entry, Mapping)]
        if len(history) != len(state["log_history"]):
            raise ValueError("log_history must be a list of objects")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        logger.warning("Ignoring an unusable trainer state: %s: %s", type(exc).__name__, exc)
        return None

    def logged(key: str) -> List[Tuple[Any, float]]:
        rows = [(entry.get("epoch", entry.get("step")), entry.get(key)) for entry in history]
        return [(when, float(loss)) for when, loss in rows if isinstance(loss, (int, float)) and math.isfinite(loss)]

    train = logged("loss") or logged("train_loss")
    evaluated = logged("eval_loss")
    result: Dict[str, Any] = {"train_loss_final": _loss(train[-1][1]) if train else None}
    if evaluated:
        best_index = min(range(len(evaluated)), key=lambda i: evaluated[i][1])
        when, best = evaluated[best_index]
        final = evaluated[-1][1]
        result.update(eval_loss_best=_loss(best), best_epoch_or_step=when)
        if train:
            result["overfit_gap"] = _loss(final - train[-1][1])  # final eval loss over final train loss
        if len(evaluated) > 1:
            improving = best_index == len(evaluated) - 1
            worse = final - best > 0.05 * abs(best)
            result["trend"] = "still_improving" if improving else "overfitting" if worse else "converged"
    return result


def _loss(value: float) -> float:
    return float(f"{value:.4g}")  # losses have no fixed scale


def _find_trainer_state(run_dir: Optional[str]) -> Optional[Path]:
    """The last checkpoint's state: it holds the whole history."""

    def step(path: Path) -> int:
        number = path.parent.name.rpartition("-")[2]
        return int(number) if number.isdigit() else -1

    return max(Path(run_dir, "train").rglob("trainer_state.json"), key=step, default=None) if run_dir else None


# -- layer 2 ---------------------------------------------------------------------------------------


def _station_rows(data: Windows, station: int) -> slice:
    start, stop = np.searchsorted(data.station, (station, station + 1))  # rows are sorted by station
    return slice(int(start), int(stop))


def _stations(errors: _Errors, config: DiagnosisConfig) -> Dict[str, Any]:
    data = errors.data
    profiles = []
    for index, name in enumerate(data.stations):
        rows = _station_rows(data, index)
        mask = errors.day[rows]
        count = mask.sum()
        if count:
            total, squared = errors.error[rows][mask].sum(), errors.squared[rows][mask].sum()
            profiles.append((squared / count, {
                "station": name,
                "cap": _loss(data.caps[index]),
                "n_windows": int(data.windows_per_station[index]),
                **_error_pair(count, total, squared),
                "ramp_ratio": _round(errors.ramp[rows].sum() / count, 3),
            }))
    if not profiles:
        return {}
    profiles.sort(key=lambda item: -item[0])
    ranked = [profile for _, profile in profiles]
    worst = ranked[: config.top_k_stations]
    best = ranked[len(worst) :][::-1][: config.top_k_stations]
    nrmse = np.sqrt([mse for mse, _ in profiles])
    points = {"min": 0, "p25": 0.25, "median": 0.5, "p75": 0.75, "max": 1}
    return {
        "nrmse_pct_distribution": {name: _percent(np.quantile(nrmse, q)) for name, q in points.items()},
        "worst": worst,
        "best": best,
    }


def _worst_cases(errors: _Errors, config: DiagnosisConfig) -> Dict[str, Any]:
    """The windows with the largest error around ramps, each cut to the steps around its worst moment."""
    data = errors.data
    has_ramps = errors.ramp.any()
    focus = errors.ramp if has_ramps else errors.day
    squared = np.where(focus, errors.squared, 0.0)
    remaining = squared.sum(axis=1)
    cases = []
    while len(cases) < config.top_k_cases and remaining.max() > 0:
        row = int(np.argmax(remaining))
        cases.append(_case(errors, row, squared[row], config))
        # Windows issued within a day of each other mostly show the same event.
        near = np.abs(data.issued - data.issued[row]) < np.timedelta64(1, "D")
        remaining[near & (data.station == data.station[row])] = 0.0
    ranked_by = "ramp_error" if has_ramps else "all_daytime_error"
    return {"ranked_by": ranked_by, "step_minutes": config.step_minutes, "cases": cases}


def _case(errors: _Errors, row: int, squared: np.ndarray, config: DiagnosisConfig) -> Dict[str, Any]:
    data = errors.data
    steps = len(squared)
    width = min(config.case_steps, steps)
    # The stretch with the most error, then a third of the slice as lead-in to it.
    core = max(1, width - width // 3)
    start = int(np.argmax(np.convolve(squared, np.ones(core), mode="valid"))) - width // 3
    start = min(max(start, 0), steps - width)
    worst = start + int(np.argmax(squared[start : start + width]))
    # Only the gapless stretch around the worst step, so that "from" and the step length date every value.
    first = last = worst
    while first > 0 and errors.valid[row, first - 1]:
        first -= 1
    while last < steps - 1 and errors.valid[row, last + 1]:
        last += 1
    start = max(first, min(start, last + 1 - width))
    window = range(start, min(start + width, last + 1))
    true, pred = data.true[row], data.pred[row]
    targets = data.issued[row] + (np.arange(1, steps + 1) * config.step_minutes).astype("timedelta64[m]")

    def clock(moment: Any) -> str:
        return str(moment)[:16].replace("T", " ")

    miss = None
    pairs = [(i, true[i] - true[i - 1], pred[i] - pred[i - 1]) for i in window if i > 0 and errors.valid[row, i - 1]]
    if pairs:
        step, true_change, pred_change = max(pairs, key=lambda pair: abs(pair[1] - pair[2]))
        miss = {
            "time": clock(targets[step]),
            "lead_step": int(step) + 1,
            "true_change_pct": round(100 * true_change),
            "pred_change_pct": round(100 * pred_change),
        }
    return _compact({
        "station": data.stations[data.station[row]],
        "issue_time": clock(data.issued[row]),
        "cap": _loss(data.caps[data.station[row]]),
        "window_nrmse_pct": _percent(math.sqrt(errors.squared[row][errors.day[row]].mean())),
        "largest_miss": miss,
        "from": clock(targets[start])[11:],
        "true_pct": [round(100 * true[i]) for i in window],
        "pred_pct": [round(100 * pred[i]) for i in window],
    })


def _compared_values(summary: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    """The values worth comparing, regrouped so that rows have short names."""
    regimes = summary.get("regime_breakdown", {})
    tail = summary.get("tail_and_physics", {})
    periods = summary.get("diurnal_profile", {})

    def pick(source: Mapping[str, Any], *names: str) -> Dict[str, Any]:
        return {name: source[name] for name in names if name in source}

    return {
        "scores": pick(summary.get("scores", {}), *BOARDS),
        "overall": pick(regimes.get("overall", {}), "nrmse_pct", "bias_pct"),
        "clear_sky": pick(regimes.get("clear_sky", {}), "nrmse_pct", "bias_pct"),
        "cloudy_ramp": pick(regimes.get("cloudy_ramp", {}), "nrmse_pct", "bias_pct", "ramp_lag_steps", "ramp_dir_acc"),
        "nrmse_by_period": {name: pair[0] for name, pair in pick(periods, *PERIODS).items()},
        "nrmse_by_horizon": summary.get("horizon_decay", {}).get("nrmse_pct", {}),
        "tail": {**pick(tail.get("abs_err_pct", {}), "p99"), **pick(tail, "high_power_peak_bias_pct")},
    }


def _compare(summary: Mapping[str, Any], references: Mapping[str, Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    """One table of changes, taken from the values the agent can read in the summaries so that both agree."""
    if not references:
        return None
    now = _compared_values(summary)
    before = [_compared_values(reference) for reference in references.values()]

    def row(group: str, key: str) -> List[Any]:
        value = now[group].get(key)
        if value is None:
            return [NOT_AVAILABLE] * (1 + len(before))
        changes = [_difference(value, values[group][key]) if key in values[group] else NOT_AVAILABLE for values in before]
        return [value, *changes]

    table: Dict[str, Any] = {"columns": [summary["meta"]["exp_id"], *(f"minus_{name}" for name in references)]}
    for group in now:
        keys = dict.fromkeys(key for values in (now, *before) for key in values[group])
        table[group] = {key: row(group, key) for key in keys}
    same_data = ("n_stations", "n_windows", "pred_len", "regime_source")
    others = [name for name, reference in references.items()
              if any(summary["meta"].get(key) != reference.get("meta", {}).get(key) for key in same_data)]
    if others:
        table["warning"] = f"Evaluated on other windows, so the changes are not only due to the model: {', '.join(others)}"
    return table


def _difference(value: Any, reference: Any) -> Any:
    difference = value - reference
    return difference if isinstance(difference, int) else _round(difference, 2)
