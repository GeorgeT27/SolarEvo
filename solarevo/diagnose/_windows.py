"""Load a prediction table into aligned, capacity-normalised arrays."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Union

import numpy as np
import pandas as pd

STANDARD_COLUMNS = ("station", "timestamp_win", "cap", "observe_power_future", "observe_power_predict")
KEY = ["station", "timestamp_win"]
Table = Union[pd.DataFrame, str, Path]


@dataclass(frozen=True)
class Windows:
    """N forecast windows of P steps, sorted by station and issue time. Power is a fraction of capacity."""

    stations: List[str]
    caps: np.ndarray  # [stations]
    station: np.ndarray  # [N], index into stations
    issued: np.ndarray  # [N], datetime64[ns], local clock
    hour: np.ndarray  # [N, P], clock hour of each target
    true: np.ndarray  # [N, P], NaN where missing
    pred: np.ndarray  # [N, P], NaN where not finite
    total_windows: int  # before sampling, without dropped stations
    windows_per_station: np.ndarray  # [stations], before sampling
    dropped_stations: int
    ghi: Optional[np.ndarray] = None  # [N, P], any unit
    prompt: Optional[np.ndarray] = None  # [N, P], fraction of capacity


def read_table(table: Table, columns: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """A frame as is, or the wanted columns of a parquet file or directory of shards."""
    if isinstance(table, pd.DataFrame):
        return table
    import pyarrow.dataset

    source = pyarrow.dataset.dataset(str(table), format="parquet")
    names = [name for name in source.schema.names if columns is None or name in columns]
    return source.to_table(columns=names).to_pandas()


def _local_times(values: pd.Series, timezone: str) -> pd.Series:
    """Naive local timestamps. Epoch numbers and aware times are converted, naive times are already local."""
    if pd.api.types.is_numeric_dtype(values):
        largest = float(values.abs().max())
        unit = next((unit for unit, limit in (("s", 1e11), ("ms", 1e14), ("us", 1e17)) if largest < limit), "ns")
        values = pd.to_datetime(values, unit=unit, utc=True)
    else:
        values = pd.to_datetime(values)
    if values.dt.tz is not None:
        values = values.dt.tz_convert(timezone).dt.tz_localize(None)
    return values.astype("datetime64[ns]")


def _matrix(column: pd.Series, steps: Optional[int] = None) -> np.ndarray:
    """Stack per-window arrays into [N, steps]; short or missing arrays are padded with NaN, long ones cut."""
    arrays = [np.atleast_1d(np.asarray([] if value is None else value, dtype=float)) for value in column]
    steps = steps or max(map(len, arrays))
    if all(len(array) == steps for array in arrays):
        matrix = np.concatenate(arrays).reshape(len(arrays), steps)
    else:
        matrix = np.full((len(arrays), steps), np.nan)
        for row, array in zip(matrix, arrays):
            row[: len(array)] = array[:steps]
    matrix[~np.isfinite(matrix)] = np.nan
    return matrix


def _keyed(frame: pd.DataFrame, timezone: str) -> pd.DataFrame:
    return frame.assign(station=frame["station"].astype(str), timestamp_win=_local_times(frame["timestamp_win"], timezone))


def load_windows(
    predictions: Table,
    covariates: Optional[Table],
    *,
    step_minutes: int,
    timezone: str,
    ghi_column: str,
    prompt_columns: Sequence[str],
    max_windows: Optional[int],
) -> Windows:
    extra = (ghi_column, *prompt_columns)
    frame = read_table(predictions, (*STANDARD_COLUMNS, *extra))
    missing = [name for name in STANDARD_COLUMNS if name not in frame]
    if missing:
        raise ValueError(f"Prediction table lacks columns {missing}")
    if frame.empty:
        raise ValueError("Prediction table is empty")
    frame = _keyed(frame[[name for name in (*STANDARD_COLUMNS, *extra) if name in frame]], timezone)
    if covariates is not None:
        table = read_table(covariates, (*KEY, *extra))
        names = [name for name in extra if name in table and name not in frame]
        table = _keyed(table[[*KEY, *names]], timezone).drop_duplicates(KEY, keep="last")
        frame = frame.merge(table, on=KEY, how="left")

    # The frozen scorer divides by the station median too, so one odd row cannot change the scale here.
    caps = pd.to_numeric(frame["cap"], errors="coerce").groupby(frame["station"]).median()
    usable = caps[np.isfinite(caps) & (caps > 0)]
    if usable.empty:
        raise ValueError("No station has a positive capacity")
    frame = frame[frame["station"].isin(usable.index)].sort_values(KEY, kind="stable")
    station = usable.index.get_indexer(frame["station"])
    total, per_station = len(frame), np.bincount(station, minlength=len(usable))
    if max_windows is not None and total > max_windows:
        # Random rather than every k-th row, which could pick the same issue hours each day.
        chosen = np.sort(np.random.default_rng(0).choice(total, max_windows, replace=False))
        frame, station = frame.iloc[chosen], station[chosen]
    scale = usable.to_numpy()[station][:, None]

    pred = _matrix(frame["observe_power_predict"])
    count, steps = pred.shape
    true = _matrix(frame["observe_power_future"], steps)
    if not (np.isfinite(pred) & np.isfinite(true)).any():
        raise ValueError("No step has both a finite truth and a finite prediction")

    def covariate(names: Sequence[str]) -> Optional[np.ndarray]:
        name = next((name for name in names if name in frame), None)
        # A left join leaves a float NaN where a window has no partner.
        return None if name is None else _matrix(frame[name], steps)

    prompt = covariate(prompt_columns)
    issued = frame["timestamp_win"].to_numpy()
    # Element i of a window targets issue time + (i + 1) steps.
    minute = (issued - issued.astype("datetime64[D]")) / np.timedelta64(1, "m")
    hour = ((minute[:, None] + np.arange(1, steps + 1) * step_minutes) // 60 % 24).astype(np.intp)
    return Windows(
        stations=list(usable.index),
        caps=usable.to_numpy(),
        station=station,
        issued=issued,
        hour=hour,
        true=true / scale,
        pred=pred / scale,
        total_windows=total,
        windows_per_station=per_station,
        dropped_stations=len(caps) - len(usable),
        ghi=covariate([ghi_column]),
        prompt=None if prompt is None else prompt / scale,
    )
