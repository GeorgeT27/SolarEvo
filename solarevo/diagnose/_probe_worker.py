"""Core of the input sensitivity probe, and the child process that applies it to a trained checkpoint.

Run as ``python _probe_worker.py <request.json>``; the outcome goes to ``request["result_path"]``. Like the
L2 worker it runs model-written code and imports nothing from ``solarevo``: only the workspace's own
packages may be on ``sys.path``. Everything else should go through ``sensitivity_probe.py``.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import traceback
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np

DAY_HOURS = range(6, 20)  # as in pv_diagnose, which this file cannot import
HINT_COLUMN = "tsfm_cov_predict"
WINDOWS_PER_STATION = 64
DAYS_PER_TIME = 8

Inputs = Union[Sequence[str], Mapping[str, Sequence[str]]]
Source = Optional[np.ndarray]  # row that supplies each row's values; None sets them to zero


class RecordingBatch(dict):
    """A batch that notes which keys the model reads. Copying it counts as reading everything."""

    def __init__(self, batch: Mapping[str, Any], seen: Set[str]) -> None:
        super().__init__(batch)
        self._seen = seen

    def _all(self) -> None:
        self._seen.update(map(str, super().keys()))

    def __getitem__(self, key: Any) -> Any:
        self._seen.add(str(key))
        return super().__getitem__(key)

    def get(self, key: Any, default: Any = None) -> Any:
        return self[key] if key in self else default

    def pop(self, key: Any, *default: Any) -> Any:
        self._seen.add(str(key))
        return super().pop(key, *default)

    def __iter__(self) -> Iterator[Any]:  # also keeps dict(batch) off CPython's shortcut around __getitem__
        return super().__iter__()

    def items(self) -> Any:
        self._all()
        return super().items()

    def values(self) -> Any:
        self._all()
        return super().values()

    def copy(self) -> Dict[Any, Any]:
        self._all()
        return dict(super().items())


@contextmanager
def recorded_reads(model: Any) -> Iterator[Callable[[], Optional[Set[str]]]]:
    """Yield a function returning the keys read so far, or None if the model was not given a dictionary."""
    seen: Set[str] = set()
    recorded = False

    def wrap(module: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Tuple[Tuple[Any, ...], Dict[str, Any]]:
        nonlocal recorded
        if isinstance(kwargs.get("batch_dict"), Mapping):
            recorded = True
            kwargs = {**kwargs, "batch_dict": RecordingBatch(kwargs["batch_dict"], seen)}
        elif args and isinstance(args[0], Mapping):
            recorded = True
            args = (RecordingBatch(args[0], seen), *args[1:])
        return args, kwargs

    handle = model.register_forward_pre_hook(wrap, with_kwargs=True)
    try:
        yield lambda: seen if recorded else None
    finally:
        handle.remove()


def _spread(count: int, wanted: int) -> np.ndarray:
    """At most ``wanted`` positions, evenly spread over ``range(count)``."""
    return np.unique(np.linspace(0, count - 1, min(count, max(1, wanted))).round().astype(int))


def _minute_of_day(issued: np.ndarray) -> np.ndarray:
    return issued.astype("datetime64[m]").astype(np.int64) % 1440


def choose_windows(station: np.ndarray, issued: np.ndarray, max_windows: int) -> np.ndarray:
    """Row numbers of a subset in which windows of one station and issue time recur on several days."""
    names = np.unique(station)
    names = names[_spread(len(names), max_windows // WINDOWS_PER_STATION)]
    quota = max(2, max_windows // len(names))
    minutes = _minute_of_day(issued)
    chosen: List[int] = []
    for name in names:
        rows = np.nonzero(station == name)[0]
        rows = rows[np.argsort(issued[rows], kind="stable")]
        times, counts = np.unique(minutes[rows], return_counts=True)
        if counts.max() < 2:  # nothing to permute; still report the error of the model
            chosen.extend(rows[_spread(len(rows), quota)])
            continue
        times = times[counts >= 2]
        days = min(DAYS_PER_TIME, int(counts.max()), quota)
        for time in times[_spread(len(times), quota // days)]:
            same = rows[minutes[rows] == time]
            chosen.extend(same[_spread(len(same), days)])
    return np.sort(np.asarray(chosen, dtype=int))


def _sources(station: np.ndarray, issued: np.ndarray, mode: str, repeats: int, seed: int) -> Tuple[List[Source], np.ndarray]:
    """Row sources of each repetition, and which windows got the values of another one."""
    count = len(station)
    if mode == "zero":
        return [None], np.ones(count, dtype=bool)
    keys = np.zeros((count, 1), dtype=np.int64)
    if mode == "same_time":
        keys = np.stack([np.unique(station, return_inverse=True)[1].reshape(-1), _minute_of_day(issued)], axis=1)
    groups = np.unique(keys, axis=0, return_inverse=True)[1].reshape(-1)
    members = [np.nonzero(groups == group)[0] for group in range(groups.max() + 1)]
    rng = np.random.default_rng(seed)
    sources = []
    for _ in range(repeats):
        source = np.arange(count)
        for rows in members:
            order = rng.permutation(rows)
            source[order] = np.roll(order, 1)  # a cycle, so no window keeps its own values
        sources.append(source)
    return sources, np.bincount(groups)[groups] > 1


def measure(
    predict: Callable[[Sequence[str], Source], np.ndarray],
    column: Callable[[str], Sequence[Any]],
    groups: Mapping[str, Sequence[str]],
    *,
    reads: Callable[[], Optional[Set[str]]],
    truth: np.ndarray,
    capacity: np.ndarray,
    station: np.ndarray,
    issued: np.ndarray,
    mode: str,
    repeats: int,
    seed: int,
    min_windows: int,
    unused_ratio: float,
    step_minutes: int,
) -> Dict[str, Any]:
    """Rise of the daytime error when each group of inputs loses its information.

    ``predict(names, source)`` forecasts all windows with the named inputs taken from the rows ``source``;
    ``predict((), None)`` changes nothing. A group without columns is one that the model is never given.
    """
    truth = np.asarray(truth, dtype=float)
    scale = np.asarray(capacity, dtype=float).reshape(-1, 1)
    ahead = np.arange(1, truth.shape[1] + 1) * step_minutes
    hour = (_minute_of_day(issued)[:, None] + ahead) // 60 % 24
    scored = np.isfinite(truth) & (hour >= DAY_HOURS.start) & (hour < DAY_HOURS.stop)
    sources, moved = _sources(station, issued, mode, repeats, seed)
    enough = moved.sum() >= min_windows
    if enough:
        scored &= moved[:, None]
    if not scored.any():
        raise ValueError("No daytime step with a finite truth to measure the error on")

    def squared_error(names: Sequence[str], source: Source) -> float:
        forecast = np.asarray(predict(names, source), dtype=float)
        if forecast.shape != truth.shape:
            raise ValueError(f"The model returned shape {forecast.shape}, expected {truth.shape}")
        error = ((forecast - truth) / scale)[scored]
        if not np.isfinite(error).all():
            raise ValueError("The model's forecast is not finite" + (f" after changing {', '.join(names)}" if names else ""))
        return float((error**2).mean())

    def differs(names: Sequence[str], source: np.ndarray) -> float:
        """Share of windows whose values another window really changed."""
        changed = np.zeros(len(source), dtype=bool)
        for name in names:
            values = column(name)
            for row in np.nonzero(moved & ~changed)[0]:
                old, new = (np.asarray(values[index], dtype=float) for index in (row, source[row]))
                changed[row] = old.shape != new.shape or not np.allclose(old, new, rtol=1e-4, atol=1e-6, equal_nan=True)
        return changed[moved].mean()

    base = 100 * np.sqrt(squared_error((), None))
    seen = reads()
    known = None if seen is None else {name.casefold() for name in seen}
    measured, others, unread = [], [], []
    for group, names in groups.items():
        read = [name for name in names if known is None or name.casefold() in known]
        if not read:
            unread.append({"name": group, "status": "not_read"})
        elif not enough:
            others.append({"name": group, "status": "not_measurable", "reason": "too few windows share station and issue time"})
        elif sources[0] is not None and differs(read, sources[0]) < 0.5:
            others.append({"name": group, "status": "not_measurable", "reason": "hardly differs between days"})
        else:
            error = np.mean([squared_error(read, source) for source in sources])
            drop = float(100 * np.sqrt(error) - base)
            matters = abs(drop) > unused_ratio * base and abs(drop) >= 0.005
            status = "unused" if not matters else "used" if drop > 0 else "harmful"
            measured.append({"name": group, "status": status, "drop": round(drop, 2) + 0.0})
    measured.sort(key=lambda item: -item["drop"])
    return {
        "mode": mode,
        "n_windows": int(scored.any(axis=1).sum()),
        "n_stations": int(len(np.unique(station))),
        "nrmse_pct": round(float(base), 2),
        "inputs": [*measured, *others, *unread],
    }


def as_groups(inputs: Inputs) -> Dict[str, List[str]]:
    if isinstance(inputs, Mapping):
        return {name: list(columns) for name, columns in inputs.items()}
    return {name: [name] for name in inputs}


def probe_inputs(
    model: Any,
    batch: Mapping[str, Any],
    inputs: Inputs,
    *,
    truth: Any,
    capacity: Any,
    issued: np.ndarray,
    station: Optional[Sequence[Any]] = None,
    batch_size: int = 64,
    **settings: Any,
) -> Dict[str, Any]:
    """Probe a PyTorch model called as ``model(batch_dict)``; see ``sensitivity_probe.probe_inputs``."""
    import torch

    groups = as_groups(inputs)
    count = len(issued)
    absent = sorted({name for names in groups.values() for name in names if name not in batch})
    if absent:
        raise ValueError(f"The batch has no {', '.join(absent)}")

    def per_window(value: Any) -> bool:
        return isinstance(value, torch.Tensor) and value.ndim > 0 and len(value) == count

    def predict(names: Sequence[str], source: Source) -> np.ndarray:
        outputs = []
        for start in range(0, count, batch_size):
            rows = torch.arange(start, min(start + batch_size, count))
            part = {}
            for key, value in batch.items():
                if not per_window(value):
                    part[key] = value
                elif key not in names:
                    part[key] = value[rows.to(value.device)]  # indexing copies: the model may edit its batch
                elif source is None:
                    part[key] = torch.zeros_like(value[rows.to(value.device)])
                else:
                    part[key] = value[torch.as_tensor(source)[rows].to(value.device)]
            output = model(part)
            output = getattr(output, "logits", output)
            outputs.append(output.detach().to("cpu", torch.float64).numpy())
        return np.concatenate(outputs)

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad(), recorded_reads(model) as reads:
            return measure(
                predict,
                lambda name: batch[name].detach().cpu().numpy(),
                groups,
                reads=reads,
                truth=np.asarray(truth),
                capacity=np.asarray(capacity),
                station=np.zeros(count, dtype=int) if station is None else np.asarray(station),
                issued=np.asarray(issued),
                **settings,
            )
    finally:
        model.train(was_training)


# -- child process ---------------------------------------------------------------------------------


def _local_times(values: Any, timezone: str) -> np.ndarray:
    import pandas as pd

    times = pd.to_datetime(pd.Series(values).reset_index(drop=True))
    if times.dt.tz is not None:
        times = times.dt.tz_convert(timezone).dt.tz_localize(None)
    return times.to_numpy(dtype="datetime64[ns]")


def _configured_inputs(cfg: Mapping[str, Any]) -> List[str]:
    names: List[str] = []
    for role in ("past_covariate", "future_covariate", "past_target", "future_target"):
        value = (cfg.get("data") or {}).get(role) or []
        names.extend([value] if isinstance(value, str) else value)
    return list(dict.fromkeys(names))


def _data_columns(paths: Any) -> Set[str]:
    import pyarrow.parquet as pq

    from pipelines.training_data import expand_inputs

    return set(pq.read_schema(expand_inputs(paths)[0]).names)


def run(request: Dict[str, Any]) -> Dict[str, Any]:
    """Load the checkpoint of an L2 run with the frozen pipeline and probe it on some validation windows."""
    import pandas as pd
    import torch
    import yaml

    from pipelines import training_backends, training_config

    settings = dict(request["probe"])
    max_windows, inputs, batch_size = (settings.pop(name) for name in ("max_windows", "inputs", "batch_size"))
    bundle = json.loads(Path(request["bundle"]).read_text(encoding="utf-8"))
    job = training_config.load_training_config(bundle["trial_config"])
    job["evaluation"]["batch_size"] = batch_size
    cfg = yaml.safe_load(Path(bundle["model_config"]).read_text(encoding="utf-8"))
    backend = training_backends.get_backend(job)
    timezone = backend.data_settings(job, cfg).get("timezone") or "Asia/Shanghai"

    # The windows come from the prediction table, so that only the chosen stations are read in full.
    table = pd.read_parquet(request["predictions"], columns=["station", "timestamp_win"])
    station, issued = table["station"].astype(str).to_numpy(dtype=str), _local_times(table["timestamp_win"], timezone)
    chosen = choose_windows(station, issued, max_windows)
    wanted = pd.MultiIndex.from_arrays([station[chosen], issued[chosen]])
    frame, _ = backend.read_valid(request["valid_dir"], job, cfg, entities=set(station[chosen]))
    attributes = dict(frame.attrs)
    keys = pd.MultiIndex.from_arrays([frame["__entity"].astype(str).to_numpy(dtype=str), _local_times(frame["__time"], timezone)])
    frame = frame[keys.isin(wanted)].reset_index(drop=True)
    frame.attrs.update(attributes)
    if frame.empty:
        raise ValueError("The validation data has none of the windows of the prediction table")

    available = _data_columns(request["valid_dir"])
    if inputs is None:
        inputs = _configured_inputs(cfg)
        if not inputs:
            raise ValueError("The model's data config names no inputs; list them in ProbeConfig.inputs")
        if HINT_COLUMN in available and HINT_COLUMN not in inputs:
            inputs.append(HINT_COLUMN)
    # The data loaders match column names case-insensitively. A column that the pipeline did not load for
    # this model leaves its group empty, which is reported as not read.
    loaded = {str(name).casefold(): name for name in frame.columns}
    present = {name.casefold() for name in available} | set(loaded)
    groups = as_groups(inputs)
    absent = sorted({name for names in groups.values() for name in names if name.casefold() not in present})
    if absent:
        raise ValueError(f"The validation data has no {', '.join(absent)}")
    groups = {group: [loaded[name.casefold()] for name in names if name.casefold() in loaded] for group, names in groups.items()}

    model = training_backends.load_checkpoint_model(bundle, job["runtime"]["device"]).eval()

    def predict(names: Sequence[str], source: Source) -> np.ndarray:
        changed = frame.copy(deep=False)
        for name in names:
            values = frame[name].to_list()
            if source is None:
                changed[name] = pd.Series([np.zeros_like(np.asarray(value, dtype=float)) for value in values])
            else:
                changed[name] = pd.Series([values[row] for row in source])
        changed.attrs.update(attributes)
        torch.manual_seed(settings["seed"])
        return backend.predict(bundle, job, changed, model=model)

    with torch.no_grad(), recorded_reads(model) as reads:
        return measure(
            predict,
            lambda name: frame[name].to_numpy(),
            groups,
            reads=reads,
            truth=np.stack(frame["__label"]),
            capacity=frame["__capacity"].to_numpy(),
            station=frame["__entity"].astype(str).to_numpy(dtype=str),
            issued=_local_times(frame["__time"], timezone),
            **settings,
        )


def _l2_worker() -> Any:
    """The sibling worker, loaded by path: it holds the import guards for the workspace's code."""
    path = Path(__file__).resolve().parents[1] / "verifiers" / "_l2_worker.py"
    spec = importlib.util.spec_from_file_location("_solarevo_l2_worker", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    request = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    del sys.path[0]  # this script's own directory
    l2_worker = _l2_worker()
    l2_worker.preload_heavy_packages()
    sys.path.insert(0, request["workspace"])
    try:
        outcome = {"ok": True, "result": run(request)}
        l2_worker.check_module_origins(Path(request["workspace"]), request["base_model"])
    except BaseException as exc:  # including SystemExit raised by model code
        traceback.print_exc()
        outcome = l2_worker.describe_failure(exc)
    result_path = Path(request["result_path"])
    temporary = result_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(outcome), encoding="utf-8")
    temporary.replace(result_path)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)  # threads left by model code could block the interpreter's teardown


if __name__ == "__main__":
    main()
