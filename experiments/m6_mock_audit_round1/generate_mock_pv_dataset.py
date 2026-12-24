"""Generate a realistic mock PV dataset for M6 inside NextGenPVForecast/dataset/mock_m6.

Creates disjoint train and valid splits with 2 stations and 5 consecutive days per split (480 15-min
issue windows per station -> 960 rows per split). Includes clear-sky diurnal curves, multi-day
intermittent cloud ramps, temperature cycles, and an imperfect prompt forecast (`tsfm_cov_predict`)
so all 4 ODS/Nanwang boards, pv_diagnose (clear vs cloudy-ramp regimes), and sensitivity_probe run
end-to-end.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

PAST_LEN = 672   # 7 days * 96 steps/day (15-min)
FUTURE_LEN = 192 # 2 days * 96 steps/day (15-min)
STEP_MINUTES = 15


def _simulate_station_series(
    total_steps: int,
    start_ts: pd.Timestamp,
    capacity_mw: float,
    seed: int,
) -> Dict[str, np.ndarray]:
    """Generate a continuous 15-min physical series for one station."""
    rng = np.random.default_rng(seed)
    times = pd.date_range(start_ts, periods=total_steps, freq=f"{STEP_MINUTES}min")
    hour = times.hour.to_numpy(dtype=np.float64) + times.minute.to_numpy(dtype=np.float64) / 60.0
    day_idx = np.arange(total_steps) // 96

    # Clear-sky solar elevation proxy: 06:00 -> 19:00
    daytime = (hour >= 6.0) & (hour <= 19.0)
    solar_angle = np.where(daytime, np.sin(np.pi * (hour - 6.0) / 13.0), 0.0)
    clear_ghi = 950.0 * np.power(np.clip(solar_angle, 0.0, 1.0), 1.15)

    # Intermittent cloud attenuation per day, with sharp cloud-ramp events (>15% per 15-min step)
    cloud = np.ones(total_steps, dtype=np.float64)
    n_days = int(day_idx.max()) + 1
    for d in range(n_days):
        base = d * 96
        if d % 2 == 1:
            # Cloudy ramp day: 2 sharp cloud passages during midday
            for event_start in (base + 38, base + 56):
                dur = int(rng.integers(4, 9))
                end = min(total_steps, event_start + dur)
                depth = float(rng.uniform(0.30, 0.55))
                cloud[event_start:end] *= depth
        elif d % 3 == 0:
            # Partly cloudy afternoon
            s = min(total_steps, base + 48)
            e = min(total_steps, base + 64)
            cloud[s:e] *= float(rng.uniform(0.65, 0.80))

    # Slight smoothing only for non-ramp noise, keeping sharp ramp edges
    ghi = np.clip(clear_ghi * cloud + rng.normal(0.0, 8.0, size=total_steps) * daytime, 0.0, 1100.0)
    ghi = np.where(daytime, ghi, 0.0)

    # Forecasted GHI (NWP): slightly smoothed + small error so cloudy ramps are still visible
    nwp_ghi = np.clip(
        0.88 * ghi + 0.12 * clear_ghi + rng.normal(0.0, 15.0, size=total_steps) * daytime,
        0.0,
        1100.0,
    )
    nwp_ghi = np.where(daytime, nwp_ghi, 0.0)

    # Temperature: 18-32 C diurnal wave + day-to-day drift
    day_offset = np.repeat(rng.normal(0.0, 2.0, size=n_days), 96)[:total_steps]
    temp = 24.0 + 7.0 * np.sin(np.pi * (hour - 9.0) / 12.0) + day_offset + rng.normal(0.0, 0.3, size=total_steps)
    nwp_temp = temp + rng.normal(0.0, 0.6, size=total_steps)

    # True PV power: nonlinear efficiency with temperature derating + capacity scaling
    temp_factor = 1.0 - 0.0035 * np.maximum(0.0, temp - 25.0)
    power = capacity_mw * np.clip((ghi / 1000.0) * 0.92 * temp_factor, 0.0, 1.0)
    power = np.clip(power + rng.normal(0.0, 0.012 * capacity_mw, size=total_steps) * daytime, 0.0, capacity_mw)
    power = np.where(daytime, power, 0.0)

    # Prompt forecast (`tsfm_cov_predict`): lagged by 2 steps + mild over-forecast on cloudy ramps
    lagged_power = np.roll(power, 2)
    lagged_power[:2] = power[:2]
    prompt_power = np.clip(
        0.75 * lagged_power + 0.25 * (capacity_mw * (clear_ghi / 1000.0) * 0.85)
        + rng.normal(0.0, 0.025 * capacity_mw, size=total_steps) * daytime,
        0.0,
        capacity_mw,
    )
    prompt_power = np.where(daytime, prompt_power, 0.0)

    return {
        "times": times,
        "ghi": ghi.astype(np.float32),
        "nwp_ghi": nwp_ghi.astype(np.float32),
        "temp": temp.astype(np.float32),
        "nwp_temp": nwp_temp.astype(np.float32),
        "power": power.astype(np.float32),
        "prompt_power": prompt_power.astype(np.float32),
    }


def _build_split_frame(
    stations: List[Tuple[str, float, int]],
    issue_start: str,
    n_days: int,
) -> pd.DataFrame:
    n_issues = n_days * 96
    start_issue = pd.Timestamp(issue_start)
    # Need PAST_LEN steps up to and including issue_t, and FUTURE_LEN steps strictly after issue_t.
    series_start = start_issue - pd.Timedelta(minutes=STEP_MINUTES * (PAST_LEN - 1))
    total_steps = (PAST_LEN - 1) + n_issues + FUTURE_LEN

    rows = []
    for station_name, cap_mw, seed in stations:
        s = _simulate_station_series(total_steps, series_start, cap_mw, seed)
        for i in range(n_issues):
            idx = (PAST_LEN - 1) + i
            past_slice = slice(idx - PAST_LEN + 1, idx + 1)
            fut_slice = slice(idx + 1, idx + 1 + FUTURE_LEN)
            rows.append(
                {
                    "station": station_name,
                    "timestamp_win": s["times"][idx],
                    "cap_power_on": np.float32(cap_mw),
                    "general_ghi": s["ghi"][past_slice],
                    "general_temp": s["temp"][past_slice],
                    "observe_power": s["power"][past_slice],
                    "general_ghi_predict": s["nwp_ghi"][fut_slice],
                    "general_temp_predict": s["nwp_temp"][fut_slice],
                    "tsfm_cov_predict": s["prompt_power"][fut_slice],
                    "observe_power_future": s["power"][fut_slice],
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, help="Output dataset root (will create train/ and valid/)")
    parser.add_argument("--days", type=int, default=5, help="Issue days per split (default: 5)")
    args = parser.parse_args()

    out = Path(args.out).resolve()
    train_dir = out / "train"
    valid_dir = out / "valid"
    train_dir.mkdir(parents=True, exist_ok=True)
    valid_dir.mkdir(parents=True, exist_ok=True)

    stations_train = [
        ("mock_station_01", 100.0, 101),
        ("mock_station_02", 150.0, 102),
    ]
    stations_valid = [
        ("mock_station_01", 100.0, 201),
        ("mock_station_02", 150.0, 202),
    ]

    train_df = _build_split_frame(stations_train, "2026-06-01 00:00:00", args.days)
    valid_df = _build_split_frame(stations_valid, "2026-06-15 00:00:00", args.days)

    for station_name, group in train_df.groupby("station", sort=True):
        group.reset_index(drop=True).to_parquet(train_dir / f"{station_name}.parquet", index=False)
    for station_name, group in valid_df.groupby("station", sort=True):
        group.reset_index(drop=True).to_parquet(valid_dir / f"{station_name}.parquet", index=False)

    print(f"Created mock dataset at {out}")
    print(f"  train: {len(train_df)} rows across {train_df['station'].nunique()} stations ({train_df['timestamp_win'].min()} -> {train_df['timestamp_win'].max()})")
    print(f"  valid: {len(valid_df)} rows across {valid_df['station'].nunique()} stations ({valid_df['timestamp_win'].min()} -> {valid_df['timestamp_win'].max()})")


if __name__ == "__main__":
    main()
