"""Tests of the two-layer PV diagnosis, its tool section, the prompt and the L2 callback.

The numeric classes need numpy, pandas and pyarrow. The tool and prompt classes do not, because the tool
layer must keep working in a Python without them.
"""

from __future__ import annotations

import importlib.util
import json
import math
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List
from unittest import mock

from runtime_fixtures import act, call, make_context, patch, verify

from solarevo.runtime import SolarEvoEnv
from solarevo.tools import ToolRegistry
from solarevo.tools.context import ExperimentNode
from solarevo.tools.schemas import OPENAI_TOOL_SCHEMAS

HAS_NUMERIC = all(importlib.util.find_spec(name) for name in ("numpy", "pandas", "pyarrow"))
if HAS_NUMERIC:
    import numpy as np
    import pandas as pd

    from solarevo.diagnose.pv_diagnose import DiagnosisConfig, build_diagnosis, make_l2_diagnosis_callback

needs_numeric = unittest.skipUnless(HAS_NUMERIC, "needs numpy, pandas and pyarrow")

METRICS = {"ods_ultra_short": 91.234, "ods_short": 85.0, "nanwang_ultra_short": 88.0, "nanwang_short": None}
STEP = 15
START = "2026-06-01"


def clear_sky(minutes: Any) -> Any:
    """Smooth day curve, 0.8 of capacity at noon. Its steepest step (0.052) is below the ramp threshold."""
    return 0.8 * np.clip(np.sin((minutes % 1440 - 360) / 720 * np.pi), 0, None)


def cloudy_sky(minutes: Any, seed: int = 0) -> Any:
    """The same curve under clouds that change abruptly every 1.5 hours."""
    factor = np.random.default_rng(seed).permutation(np.tile([1.0, 0.25, 0.7, 0.1, 0.9, 0.4], 200))
    return clear_sky(minutes) * factor[(minutes // 90).astype(int)]


def make_frame(power: Any = None, predict: Any = None, *, stations: Any = ("A",), cap: float = 50.0, days: int = 3,
               steps: int = 192, every: int = 4, step_minutes: int = STEP) -> Any:
    """Predictions in the format of ``prediction_table``.

    ``power(minutes)`` gives the truth as a fraction of capacity on an absolute clock, and
    ``predict(true, minutes, lead)`` the forecast. Element i targets issue time + (i + 1) steps.
    """
    power, predict = power or clear_sky, predict or (lambda true, minutes, lead: true)
    issues = pd.date_range(START, periods=days * 1440 // (every * step_minutes), freq=f"{every * step_minutes}min")
    lead = np.arange(1, steps + 1)
    rows = []
    for station in stations:
        for issue in issues:
            minutes = (issue - pd.Timestamp(START)).total_seconds() / 60 + lead * step_minutes
            true = power(minutes)
            rows.append({"station": station, "timestamp_win": issue, "cap": cap, "observe_power_future": true * cap,
                         "observe_power_predict": np.asarray(predict(true, minutes, lead), float) * cap})
    return pd.DataFrame(rows)


def summary_of(frame: Any, **kwargs: Any) -> Dict[str, Any]:
    return build_diagnosis(frame, **kwargs)["summary"]


def leaves(value: Any) -> List[Any]:
    if isinstance(value, dict):
        return [leaf for item in value.values() for leaf in leaves(item)]
    if isinstance(value, list):
        return [leaf for item in value for leaf in leaves(item)]
    return [value]


def estimated_tokens(value: Any) -> float:
    """Estimate without a tokenizer: Qwen needs one token per digit and about one per 3 other characters."""
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    digits = sum(char.isdigit() for char in text)
    return digits + (len(text) - digits) / 3


class DiagnoseCase(unittest.TestCase):
    def assertCompactJson(self, bundle: Dict[str, Any]) -> None:
        json.dumps(bundle, allow_nan=False)
        for leaf in leaves(bundle):
            self.assertIn(type(leaf), (str, int, float, bool), leaf)  # no None, no numpy scalars


@needs_numeric
class TestSummary(DiagnoseCase):
    def test_standalone_mode_has_every_section(self) -> None:
        frame = make_frame(cloudy_sky, lambda true, minutes, lead: cloudy_sky(minutes - 30) + 0.02, stations=("A", "B"))
        bundle = build_diagnosis(frame, exp_id="exp_3", metrics=METRICS)
        self.assertCompactJson(bundle)
        self.assertEqual(set(bundle), {"summary", "hourly", "stations", "worst_cases"})
        summary = bundle["summary"]
        self.assertEqual(list(summary), ["meta", "scores", "regime_breakdown", "diurnal_profile", "horizon_decay",
                                         "tail_and_physics", "residual_dynamics"])
        self.assertEqual(summary["meta"], {"exp_id": "exp_3", "n_stations": 2, "n_windows": 144, "pred_len": 192,
                                           "regime_source": "power_ramp"})
        self.assertEqual(summary["scores"], {"ods_ultra_short": 91.23, "ods_short": 85.0, "nanwang_ultra_short": 88.0})

    def test_only_the_five_standard_columns_are_needed_and_the_input_is_untouched(self) -> None:
        frame = make_frame(every=24)
        before = frame.copy(deep=True)
        build_diagnosis(frame)
        pd.testing.assert_frame_equal(frame, before)
        with self.assertRaisesRegex(ValueError, "observe_power_predict"):
            build_diagnosis(frame.drop(columns="observe_power_predict"))

    def test_row_order_does_not_matter(self) -> None:
        frame = make_frame(cloudy_sky, lambda true, minutes, lead: true * 0.9, stations=("A", "B"))
        self.assertEqual(build_diagnosis(frame), build_diagnosis(frame.sample(frac=1, random_state=1)))

    def test_constant_bias_is_all_bias(self) -> None:
        regime = summary_of(make_frame(predict=lambda true, minutes, lead: true + 0.05))["regime_breakdown"]
        self.assertEqual(regime["overall"], {"nrmse_pct": 5.0, "bias_pct": 5.0})
        clear = regime["clear_sky"]
        self.assertEqual((clear["nrmse_pct"], clear["bias_pct"], clear["ratio"]), (5.0, 5.0, 1.0))
        self.assertEqual(clear["mse_share_pct"], {"bias2": 100, "amplitude": 0, "phase": 0})
        self.assertNotIn("cloudy_ramp", regime)  # a clear sunrise is not a cloud ramp
        self.assertNotIn("ramp_to_clear_ratio", regime)

    def test_scaling_around_the_mean_is_all_amplitude(self) -> None:
        day_mean = 0.8 * np.mean(np.clip(np.sin((np.arange(360, 1200, STEP) - 360) / 720 * np.pi), 0, None))
        frame = make_frame(predict=lambda true, minutes, lead: day_mean + 0.5 * (true - day_mean))
        share = summary_of(frame)["regime_breakdown"]["clear_sky"]["mse_share_pct"]
        self.assertAlmostEqual(share["amplitude"], 100, delta=1)

    def test_mse_decomposition_matches_its_definition(self) -> None:
        rng = np.random.default_rng(3)
        frame = make_frame(predict=lambda true, minutes, lead: 0.7 * true + 0.04 + rng.normal(0, 0.05, len(true)))
        clear = summary_of(frame)["regime_breakdown"]["clear_sky"]
        minutes = np.concatenate([[(t.hour * 60 + t.minute + (i + 1) * STEP) % 1440 for i in range(192)]
                                  for t in frame.timestamp_win])
        day = (minutes >= 360) & (minutes < 1200)
        true = np.concatenate(frame.observe_power_future.to_list())[day] / 50
        pred = np.concatenate(frame.observe_power_predict.to_list())[day] / 50
        mse = np.mean((pred - true) ** 2)
        rho = np.corrcoef(true, pred)[0, 1]
        expected = {"bias2": (pred.mean() - true.mean()) ** 2, "amplitude": (pred.std() - true.std()) ** 2,
                    "phase": 2 * pred.std() * true.std() * (1 - rho)}
        self.assertAlmostEqual(clear["nrmse_pct"], 100 * math.sqrt(mse), delta=0.006)
        for name, value in expected.items():
            self.assertAlmostEqual(clear["mse_share_pct"][name], 100 * value / mse, delta=0.51)

    def test_rescale_share(self) -> None:
        """What stretching around the mean removes: all of a pure scaling error, none of the best forecast's error."""
        rng = np.random.default_rng(3)

        def share(predict: Any) -> int:
            return summary_of(make_frame(predict=predict))["regime_breakdown"]["clear_sky"]["rescale_share_pct"]

        day_mean = 0.8 * np.mean(np.clip(np.sin((np.arange(360, 1200, STEP) - 360) / 720 * np.pi), 0, None))
        self.assertAlmostEqual(share(lambda true, minutes, lead: day_mean + 0.5 * (true - day_mean)), 100, delta=1)
        self.assertAlmostEqual(share(lambda true, minutes, lead: day_mean + 1.5 * (true - day_mean)), -100, delta=1)  # too lively
        frame = make_frame(predict=lambda true, minutes, lead: true)
        # The truth gets noise that the forecast cannot know: the forecast is flatter, and rightly so.
        frame["observe_power_future"] = [row + 50 * rng.normal(0, 0.1, len(row)) for row in frame["observe_power_future"]]
        self.assertAlmostEqual(summary_of(frame)["regime_breakdown"]["clear_sky"]["rescale_share_pct"], 0, delta=1)

    def test_shift_share(self) -> None:
        def ramp(delay_steps: int) -> Dict[str, Any]:
            frame = make_frame(cloudy_sky, lambda true, minutes, lead: cloudy_sky(minutes - delay_steps * STEP))
            return summary_of(frame)["regime_breakdown"]["cloudy_ramp"]

        self.assertEqual(ramp(3)["shift_share_pct"], 100)
        self.assertEqual(ramp(-2)["shift_share_pct"], 100)
        self.assertNotIn("shift_share_pct", ramp(0))

    def test_ramp_lag_and_direction(self) -> None:
        def ramp(delay_steps: int) -> Dict[str, Any]:
            frame = make_frame(cloudy_sky, lambda true, minutes, lead: cloudy_sky(minutes - delay_steps * STEP))
            return summary_of(frame)["regime_breakdown"]["cloudy_ramp"]

        for delay in (0, 1, 2, 5):
            self.assertEqual(ramp(delay)["ramp_lag_steps"], delay)
        self.assertEqual(ramp(-2)["ramp_lag_steps"], -2)  # negative: the forecast moves too early
        self.assertEqual(ramp(0)["ramp_dir_acc"], 1.0)
        self.assertLess(ramp(2)["ramp_dir_acc"], 0.7)

    def test_an_unrelated_forecast_gets_no_lag(self) -> None:
        frame = make_frame(cloudy_sky, lambda true, minutes, lead: np.full_like(true, 0.3))
        ramp = summary_of(frame)["regime_breakdown"]["cloudy_ramp"]
        self.assertNotIn("ramp_lag_steps", ramp)
        self.assertEqual(ramp["ramp_dir_acc"], 0.0)

    def test_errors_are_attributed_to_the_right_regime(self) -> None:
        def power(minutes: Any) -> Any:  # day one clear, day two cloudy, and so on
            return np.where(minutes // 1440 % 2 == 1, cloudy_sky(minutes), clear_sky(minutes))

        frame = make_frame(power, lambda true, minutes, lead: np.where(minutes // 1440 % 2 == 1, clear_sky(minutes), true + 0.01))
        regime = summary_of(frame)["regime_breakdown"]
        self.assertGreater(regime["cloudy_ramp"]["nrmse_pct"], 20)
        self.assertGreater(regime["ramp_to_clear_ratio"], 2)
        self.assertAlmostEqual(regime["ramp_to_clear_ratio"],
                               regime["cloudy_ramp"]["nrmse_pct"] / regime["clear_sky"]["nrmse_pct"], delta=0.02)
        self.assertAlmostEqual(regime["cloudy_ramp"]["ratio"] + regime["clear_sky"]["ratio"], 1.0, delta=0.002)

    def test_diurnal_profile_uses_target_time(self) -> None:
        offsets = {**dict.fromkeys([20, 21, 22, 23, 0, 1, 2, 3, 4, 5], 0.03), **dict.fromkeys([6, 7, 8], -0.04),
                   **dict.fromkeys([10, 11, 12, 13], 0.06), **dict.fromkeys([15, 16, 17, 18], -0.02)}
        frame = make_frame(predict=lambda true, minutes, lead: true + [offsets.get(int(m % 1440 // 60), 0.9) for m in minutes])
        self.assertEqual(summary_of(frame)["diurnal_profile"], {
            "columns": "[nrmse_pct, bias_pct]", "night_20_06": [3.0, 3.0], "sunrise_06_09": [4.0, -4.0],
            "noon_10_14": [6.0, 6.0], "sunset_15_19": [2.0, -2.0],
        })

    def test_horizon_decay(self) -> None:
        def predict(true: Any, minutes: Any, lead: Any) -> Any:
            return true + np.select([lead <= 16, lead <= 96], [0.01, 0.02], 0.04)

        self.assertEqual(summary_of(make_frame(predict=predict))["horizon_decay"], {
            "nrmse_pct": {"ultra_short_1_16": 1.0, "d1_17_96": 2.0, "d2_97_192": 4.0},
            "d1_to_ultra_ratio": 2.0, "d2_to_ultra_ratio": 4.0})

    def test_other_lengths_and_resolutions(self) -> None:
        def predict(true: Any, minutes: Any, lead: Any) -> Any:
            return true + 0.03 * np.sin(lead / 3)

        bundle = build_diagnosis(make_frame(cloudy_sky, predict, steps=48))
        self.assertCompactJson(bundle)
        self.assertEqual(bundle["summary"]["meta"]["pred_len"], 48)
        self.assertEqual(list(bundle["summary"]["horizon_decay"]["nrmse_pct"]), ["ultra_short_1_16", "d1_17_48"])
        self.assertNotIn("acf_lag96", bundle["summary"]["residual_dynamics"])
        self.assertIn("acf_lag16", bundle["summary"]["residual_dynamics"])

        hourly = summary_of(make_frame(predict=predict, steps=72, every=1, step_minutes=60), config=DiagnosisConfig(step_minutes=60))
        self.assertEqual(list(hourly["horizon_decay"]["nrmse_pct"]), ["ultra_short_1_4", "d1_5_24", "d2_25_48", "beyond_49_72"])
        self.assertNotIn("cloudy_ramp", hourly["regime_breakdown"])  # the ramp threshold follows the resolution

        for steps in (1, 2, 3):
            self.assertCompactJson(build_diagnosis(make_frame(cloudy_sky, predict, steps=steps, every=1)))

    def test_tail_and_physics(self) -> None:
        # Daytime errors: 0.01 everywhere, plus 0.5 at noon exactly (1 of 56 daytime steps).
        def predict(true: Any, minutes: Any, lead: Any) -> Any:
            clock = minutes % 1440
            return np.select([clock == 720, clock == 0], [true + 0.5, -0.1], true + 0.01)

        tail = summary_of(make_frame(predict=predict, every=96))["tail_and_physics"]
        self.assertEqual(tail["abs_err_pct"], {"p50": 1.0, "p90": 1.0, "p99": 50.0})
        # 3 windows of 2 days hold 336 daytime steps, 6 of them at noon; the largest 5 % are 17 steps.
        expected = (6 * 0.5**2 + 11 * 0.01**2) / (6 * 0.5**2 + 330 * 0.01**2)
        self.assertAlmostEqual(tail["top_5pct_mse_share"], expected, delta=0.002)
        self.assertAlmostEqual(tail["negative_pred_ratio"], 1 / 96, delta=1e-4)
        self.assertAlmostEqual(tail["over_cap_ratio"], 1 / 96, delta=1e-4)

        graded = summary_of(make_frame(predict=lambda true, minutes, lead: true + lead / 1000, every=96))["tail_and_physics"]
        lead = np.repeat([k for k in range(1, 193) if 6 <= k * STEP % 1440 / 60 < 20], 3)  # 3 windows issued at midnight
        self.assertAlmostEqual(graded["top_5pct_mse_share"], (lead[-17:] ** 2).sum() / (lead**2).sum(), delta=0.0006)
        self.assertAlmostEqual(graded["abs_err_pct"]["p90"], np.quantile(lead, 0.9) / 10, delta=0.02)

        capped = summary_of(make_frame(predict=lambda true, minutes, lead: np.minimum(true, 0.6)))["tail_and_physics"]
        self.assertLess(capped["high_power_peak_bias_pct"], -15)
        self.assertEqual((capped["negative_pred_ratio"], capped["over_cap_ratio"]), (0.0, 0.0))

    def test_residual_dynamics(self) -> None:
        def seasonal(true: Any, minutes: Any, lead: Any) -> Any:
            return true + 0.05 * np.sin(2 * np.pi * minutes / 1440)

        residual = summary_of(make_frame(predict=seasonal))["residual_dynamics"]
        self.assertEqual(residual["dominant_period_steps"], 96.0)
        self.assertGreater(residual["period_power_share"], 0.99)
        for lag in (1, 4, 16, 96):
            self.assertAlmostEqual(residual[f"acf_lag{lag}"], math.cos(2 * math.pi * lag / 96), delta=0.01)

        rng = np.random.default_rng(0)
        noise = summary_of(make_frame(predict=lambda t, m, lead: t + rng.normal(0, np.where(lead <= 96, 0.02, 0.06))
                                      + np.where(lead <= 96, 0, 0.03)))["residual_dynamics"]
        self.assertLess(abs(noise["acf_lag1"]), 0.2)
        self.assertAlmostEqual(noise["half_std_ratio"], 3.0, delta=0.1)
        self.assertAlmostEqual(noise["half_mean_shift_pct"], 3.0, delta=0.15)

    def test_a_perfect_forecast_has_no_undefined_ratios(self) -> None:
        bundle = build_diagnosis(make_frame(cloudy_sky), references={"exp_0": build_diagnosis(make_frame(cloudy_sky))})
        self.assertCompactJson(bundle)
        self.assertEqual(bundle["summary"]["regime_breakdown"]["overall"]["nrmse_pct"], 0.0)
        self.assertNotIn("ramp_to_clear_ratio", bundle["summary"]["regime_breakdown"])


@needs_numeric
class TestDirtyInput(DiagnoseCase):
    def test_missing_truth_is_excluded_not_zero(self) -> None:
        frame = make_frame(predict=lambda true, minutes, lead: true + 0.05, stations=("A", "B"))
        future = frame.observe_power_future.to_list()
        future[0] = None
        future[1] = np.full(192, np.nan)
        future[2] = np.array([None] * 100 + [1.0] * 92, dtype=object)[:40]  # short and partly null
        for i in range(3, 60):
            future[i] = np.where(np.arange(192) % 7 == 0, np.nan, future[i])
        frame["observe_power_future"] = pd.Series(future, dtype=object)
        bundle = build_diagnosis(frame)
        self.assertCompactJson(bundle)
        self.assertEqual(bundle["summary"]["regime_breakdown"]["overall"], {"nrmse_pct": 5.0, "bias_pct": 5.0})
        self.assertGreater(bundle["summary"]["meta"]["missing_truth_ratio"], 0)

    def test_nonfinite_predictions_are_reported(self) -> None:
        frame = make_frame(predict=lambda true, minutes, lead: np.where(lead == 5, np.inf, true + 0.05))
        bundle = build_diagnosis(frame)
        self.assertCompactJson(bundle)
        self.assertAlmostEqual(bundle["summary"]["tail_and_physics"]["nonfinite_pred_ratio"], 1 / 192, delta=1e-4)
        self.assertEqual(bundle["summary"]["regime_breakdown"]["overall"]["nrmse_pct"], 5.0)

    def test_capacity_is_the_station_median_as_in_scoring(self) -> None:
        frame = make_frame(predict=lambda true, minutes, lead: true + 0.05, stations=("A", "B"))
        frame.loc[0, "cap"], frame.loc[1, "cap"] = np.nan, 5000.0
        frame.loc[frame.station == "B", "cap"] = 0.0
        summary = summary_of(frame)
        self.assertEqual(summary["regime_breakdown"]["overall"]["nrmse_pct"], 5.0)
        self.assertEqual((summary["meta"]["n_stations"], summary["meta"]["dropped_stations"]), (1, 1))

    def test_unusable_tables_raise(self) -> None:
        frame = make_frame(every=24)
        for bad, text in ((frame.iloc[:0], "empty"), (frame.assign(cap=0.0), "capacity"),
                          (frame.assign(observe_power_future=None), "finite")):
            with self.assertRaisesRegex(ValueError, text):
                build_diagnosis(bad)

    def test_timestamp_formats(self) -> None:
        frame = make_frame(predict=lambda true, minutes, lead: true + np.where(minutes % 1440 < 720, 0.1, 0.0))
        expected = build_diagnosis(frame)
        local = pd.DatetimeIndex(frame.timestamp_win).tz_localize("Asia/Shanghai")
        epoch = (local - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)
        for stamps in (epoch, epoch * 1000, local, local.tz_convert("UTC"), frame.timestamp_win.astype(str)):
            self.assertEqual(build_diagnosis(frame.assign(timestamp_win=stamps)), expected)

    def test_parquet_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.parquet"
            frame = make_frame(cloudy_sky, lambda true, minutes, lead: true * 0.9)
            frame.to_parquet(path, index=False)
            self.assertEqual(build_diagnosis(path), build_diagnosis(frame))
            self.assertEqual(build_diagnosis(str(path)), build_diagnosis(frame))


@needs_numeric
class TestOptionalInputs(DiagnoseCase):
    def frame_with_covariates(self) -> Any:
        """Power is smooth, but the irradiance forecast has cloud steps in the afternoon."""
        frame = make_frame(predict=lambda true, minutes, lead: true + np.where(minutes % 1440 >= 720, 0.06, 0.02))
        ghi, prompt = [], []
        for issue in frame.timestamp_win:
            minutes = (issue - pd.Timestamp(START)).total_seconds() / 60 + np.arange(1, 193) * STEP
            cloud = np.where((minutes % 1440 >= 720) & (minutes // 45 % 2 == 0), 0.4, 1.0)
            ghi.append(clear_sky(minutes) * 1000 * cloud)
            prompt.append((clear_sky(minutes) + 0.04) * 50)
        return frame.assign(general_ghi_predict=ghi, tsfm_cov_predict=prompt)

    def test_irradiance_drives_the_regime_split(self) -> None:
        summary = summary_of(self.frame_with_covariates())
        self.assertEqual(summary["meta"]["regime_source"], "ghi")
        self.assertGreater(summary["regime_breakdown"]["cloudy_ramp"]["nrmse_pct"], 5.5)
        self.assertLess(summary["regime_breakdown"]["clear_sky"]["nrmse_pct"], 4.5)

    def test_unusable_irradiance_falls_back_to_power(self) -> None:
        frame = self.frame_with_covariates()
        smooth = [np.asarray(v) * 20 for v in frame.observe_power_future]
        missing = [np.full(192, np.nan)] * len(frame)
        for ghi in (smooth, missing):
            self.assertEqual(summary_of(frame.assign(general_ghi_predict=ghi))["meta"]["regime_source"], "power_ramp")

    def test_steps_without_irradiance_belong_to_no_regime(self) -> None:
        frame = self.frame_with_covariates()
        expected = summary_of(frame)["regime_breakdown"]["clear_sky"]["nrmse_pct"]
        ghi, predict = list(frame.general_ghi_predict), list(frame.observe_power_predict)
        ghi[0], predict[0] = np.full(192, np.nan), predict[0] + 45.0  # a gap that hides a huge error
        summary = summary_of(frame.assign(general_ghi_predict=ghi, observe_power_predict=predict))
        self.assertEqual(summary["meta"]["regime_source"], "ghi")
        self.assertAlmostEqual(summary["regime_breakdown"]["clear_sky"]["nrmse_pct"], expected, delta=0.05)
        self.assertGreater(summary["regime_breakdown"]["overall"]["nrmse_pct"], 10)

    def test_a_station_missed_by_sampling_does_not_switch_the_regime_source(self) -> None:
        frame = self.frame_with_covariates()
        tiny = [frame.iloc[[0]].assign(station=f"tiny{k}") for k in range(5)]
        summary = summary_of(pd.concat([frame, *tiny], ignore_index=True), config=DiagnosisConfig(max_windows=10))
        self.assertEqual((summary["meta"]["regime_source"], summary["meta"]["n_stations"]), ("ghi", 6))

    def test_prompt_baseline(self) -> None:
        prompt = summary_of(self.frame_with_covariates())["prompt_baseline"]
        self.assertEqual(prompt["nrmse_pct"], 4.0)
        self.assertGreater(prompt["clear_sky_skill_pct"], prompt["cloudy_ramp_skill_pct"])
        self.assertLess(prompt["cloudy_ramp_skill_pct"], 0)  # the model is worse than its hint on ramps
        self.assertEqual(prompt["window_win_rate"], 0.0)

        better = self.frame_with_covariates()
        better["observe_power_predict"] = better.observe_power_future
        self.assertEqual(summary_of(better)["prompt_baseline"]["window_win_rate"], 1.0)

    def test_a_prompt_on_another_scale_is_ignored(self) -> None:
        frame = self.frame_with_covariates()
        frame["tsfm_cov_predict"] = [np.asarray(v) / 5000 for v in frame.tsfm_cov_predict]
        with self.assertLogs("solarevo.diagnose", "WARNING"):
            self.assertNotIn("prompt_baseline", summary_of(frame))

    def test_covariates_from_a_separate_table(self) -> None:
        full = self.frame_with_covariates()
        plain = full[["station", "timestamp_win", "cap", "observe_power_future", "observe_power_predict"]]
        table = full[["station", "timestamp_win", "general_ghi_predict", "tsfm_cov_predict"]].sample(frac=1, random_state=0)
        epoch = (pd.DatetimeIndex(table.timestamp_win).tz_localize("Asia/Shanghai") - pd.Timestamp(0, tz="UTC")) // pd.Timedelta("1s")
        # The raw data uses epoch seconds and may hold longer future windows.
        table = table.assign(timestamp_win=epoch, general_ghi_predict=[np.append(v, [7.0] * 50) for v in table.general_ghi_predict])
        self.assertEqual(build_diagnosis(plain, covariates=table), build_diagnosis(full))
        with tempfile.TemporaryDirectory() as tmp:
            table.iloc[:20].to_parquet(Path(tmp) / "a.parquet")
            table.iloc[20:].to_parquet(Path(tmp) / "b.parquet")
            self.assertEqual(build_diagnosis(plain, covariates=tmp), build_diagnosis(full))
        unrelated = table.assign(station="other")
        self.assertEqual(build_diagnosis(plain, covariates=unrelated), build_diagnosis(plain))

    def test_training_dynamics(self) -> None:
        history = [{"step": 10, "epoch": 1.0, "loss": 0.9}, {"step": 10, "epoch": 1.0, "eval_loss": 0.8},
                   {"step": 20, "epoch": 2.0, "loss": 0.4}, {"step": 20, "epoch": 2.0, "eval_loss": 0.5},
                   {"step": 30, "epoch": 3.0, "loss": 0.1}, {"step": 30, "epoch": 3.0, "eval_loss": 0.7},
                   {"step": 30, "epoch": 3.0, "train_loss": 0.46, "train_runtime": 3.0}]
        frame = make_frame(every=24)
        state = {"log_history": history, "global_step": 30}
        expected = {"train_loss_final": 0.1, "eval_loss_best": 0.5, "best_epoch_or_step": 2.0,
                    "overfit_gap": 0.6, "trend": "overfitting"}
        self.assertEqual(summary_of(frame, trainer_state=state)["training_dynamics"], expected)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trainer_state.json"
            path.write_text(json.dumps(state), encoding="utf-8")
            self.assertEqual(summary_of(frame, trainer_state=path)["training_dynamics"], expected)

        improving = summary_of(frame, trainer_state={"log_history": history[:4]})["training_dynamics"]
        self.assertEqual((improving["trend"], improving["overfit_gap"]), ("still_improving", 0.1))
        no_eval = summary_of(frame, trainer_state={"log_history": [{"step": 1, "loss": 0.3}, {"step": 2, "loss": float("nan")}]})
        self.assertEqual(no_eval["training_dynamics"], {"train_loss_final": 0.3})

    def test_unusable_training_state_is_omitted(self) -> None:
        frame = make_frame(every=24)
        with tempfile.TemporaryDirectory() as tmp:
            broken = Path(tmp) / "trainer_state.json"
            broken.write_text("{not json", encoding="utf-8")
            for state in (broken, Path(tmp) / "absent.json", [1, 2], {"log_history": "x"}):
                with self.assertLogs("solarevo.diagnose", "WARNING"):
                    self.assertNotIn("training_dynamics", summary_of(frame, trainer_state=state))
        self.assertNotIn("training_dynamics", summary_of(frame, trainer_state={"log_history": []}))


@needs_numeric
class TestDrillDown(DiagnoseCase):
    def test_hourly(self) -> None:
        frame = make_frame(predict=lambda true, minutes, lead: true + (minutes % 1440 // 60) / 100)
        hourly = build_diagnosis(frame)["hourly"]
        self.assertEqual(hourly["hour"], list(range(24)))
        self.assertEqual(hourly["nrmse_pct"], [float(h) for h in range(24)])
        self.assertEqual(hourly["bias_pct"], hourly["nrmse_pct"])
        self.assertAlmostEqual(max(hourly["true_mean_pct"]), 79, delta=1.5)

        daytime = make_frame(steps=8, every=96)  # targets 00:15-02:00 only
        self.assertEqual(build_diagnosis(daytime)["hourly"]["hour"], [0, 1, 2])

    def test_stations(self) -> None:
        parts = [make_frame(cloudy_sky, lambda true, minutes, lead, k=k: true + k / 100, stations=(f"S{k}",), cap=10.0 * k)
                 for k in range(1, 9)]
        section = build_diagnosis(pd.concat(parts, ignore_index=True))["stations"]
        self.assertEqual(section["nrmse_pct_distribution"], {"min": 1.0, "p25": 2.75, "median": 4.5, "p75": 6.25, "max": 8.0})
        self.assertEqual([s["station"] for s in section["worst"]], ["S8", "S7", "S6"])
        self.assertEqual([s["station"] for s in section["best"]], ["S1", "S2", "S3"])
        worst = section["worst"][0]
        self.assertEqual((worst["cap"], worst["nrmse_pct"], worst["bias_pct"], worst["n_windows"]), (80.0, 8.0, 8.0, 72))

        single = build_diagnosis(make_frame())["stations"]
        self.assertEqual(([s["station"] for s in single["worst"]], "best" in single), (["A"], False))
        two = build_diagnosis(pd.concat(parts[:2], ignore_index=True))["stations"]  # nobody is both worst and best
        self.assertEqual([s["station"] for s in two["worst"] + two.get("best", [])], ["S2", "S1"])

    def test_worst_cases_show_the_missed_ramp(self) -> None:
        def sky(minutes: Any) -> Any:  # one cloud a day at 12:00, deeper on day three
            drop = np.where(minutes // 1440 == 2, 0.8, 0.4)
            return clear_sky(minutes) - np.where((minutes % 1440 >= 720) & (minutes % 1440 < 780), drop * clear_sky(minutes), 0)

        frame = make_frame(sky, lambda true, minutes, lead: clear_sky(minutes), stations=("A", "B"), days=4, steps=96)
        cases = build_diagnosis(frame)["worst_cases"]["cases"]
        self.assertEqual(len(cases), 3)
        case = cases[0]
        self.assertEqual((case["station"], case["cap"]), ("A", 50.0))
        self.assertEqual(case["largest_miss"]["time"][:10], "2026-06-03")
        self.assertEqual((case["largest_miss"]["true_change_pct"], case["largest_miss"]["pred_change_pct"]), (-64, 0))
        self.assertEqual(case["largest_miss"]["time"], "2026-06-03 12:00")
        self.assertEqual((len(case["true_pct"]), len(case["pred_pct"])), (8, 8))
        first = pd.Timestamp("2026-06-03 " + case["from"])
        cloud = int((pd.Timestamp("2026-06-03 12:00") - first) / pd.Timedelta(minutes=STEP))
        self.assertEqual((case["true_pct"][cloud - 1], case["true_pct"][cloud], case["pred_pct"][cloud]), (80, 16, 80))
        # Overlapping windows of one station would show the same event three times.
        keys = [(c["station"], c["issue_time"][:10]) for c in cases]
        self.assertEqual(len(set(keys)), 3)

    def test_worst_cases_without_ramps_or_with_gaps(self) -> None:
        clear = build_diagnosis(make_frame(predict=lambda true, minutes, lead: true * 0.8))["worst_cases"]
        self.assertEqual(clear["ranked_by"], "all_daytime_error")
        frame = make_frame(cloudy_sky, lambda true, minutes, lead: true * 0.5)
        frame["observe_power_future"] = [np.where(np.arange(192) % 3 == 0, np.nan, v) for v in frame.observe_power_future]
        bundle = build_diagnosis(frame)
        self.assertCompactJson(bundle)
        for case in bundle["worst_cases"]["cases"]:  # only the stretch without gaps, so that "from" dates every value
            self.assertEqual((len(case["true_pct"]), len(case["pred_pct"])), (2, 2))

    def test_compare_is_the_difference_of_the_summaries(self) -> None:
        def run(exp_id: str, bias: float, delay: int, score: float, **kwargs: Any) -> Dict[str, Any]:
            frame = make_frame(cloudy_sky, lambda true, minutes, lead: cloudy_sky(minutes - delay * STEP) + bias, stations=("A", "B"))
            return build_diagnosis(frame, exp_id=exp_id, metrics={**METRICS, "ods_short": score}, **kwargs)

        base = run("exp_0", 0.05, 3, 80.0)
        parent = run("exp_1", 0.03, 2, 82.0, references={"exp_0": base})
        child = run("exp_4", 0.01, 0, 85.5, references={"exp_1": parent, "exp_0": base})
        self.assertCompactJson(child)
        self.assertNotIn("compare", base)
        self.assertEqual(parent["compare"]["columns"], ["exp_1", "minus_exp_0"])
        self.assertEqual(child["compare"]["columns"], ["exp_4", "minus_exp_1", "minus_exp_0"])
        self.assertEqual(child["compare"]["scores"]["ods_short"], [85.5, 3.5, 5.5])
        self.assertEqual(child["compare"]["cloudy_ramp"]["ramp_lag_steps"], [0, -2, -3])
        self.assertEqual(child["summary"]["scores"]["delta_vs_exp_0"]["ods_short"], 5.5)
        now, _, diff = child["compare"]["cloudy_ramp"]["nrmse_pct"]
        self.assertEqual(now, child["summary"]["regime_breakdown"]["cloudy_ramp"]["nrmse_pct"])
        self.assertAlmostEqual(now - diff, base["summary"]["regime_breakdown"]["cloudy_ramp"]["nrmse_pct"], delta=1e-6)
        self.assertEqual(child["compare"]["nrmse_by_period"]["night_20_06"], [1.0, -2.0, -4.0])

        # A value one reference lacks keeps its column, and a value the experiment lost stays visible.
        lost = run("exp_5", 0.01, 0, None, references={"exp_1": {"summary": {"scores": {"ods_short": 82.0}}}, "exp_0": base})
        self.assertCompactJson(lost)
        self.assertEqual(lost["compare"]["scores"]["ods_short"], ["n/a", "n/a", "n/a"])
        self.assertEqual(lost["compare"]["overall"]["nrmse_pct"][1], "n/a")
        overall = [bundle["summary"]["regime_breakdown"]["overall"]["nrmse_pct"] for bundle in (lost, base)]
        self.assertAlmostEqual(lost["compare"]["overall"]["nrmse_pct"][2], overall[0] - overall[1], delta=1e-6)

    def test_compare_flags_different_windows_and_skips_flat_references(self) -> None:
        frame = make_frame()
        other = build_diagnosis(make_frame(days=2))
        same = build_diagnosis(frame)
        compare = build_diagnosis(frame, exp_id="exp_2", references={"exp_1": other, "exp_0": same})["compare"]
        self.assertIn("exp_1", compare["warning"])
        self.assertNotIn("exp_0", compare["warning"])
        self.assertNotIn("warning", build_diagnosis(frame, exp_id="exp_1", references={"exp_0": same})["compare"])
        flat = build_diagnosis(frame, exp_id="exp_1", metrics=METRICS, references={"exp_0": {"station": "A", "mae": 1}})
        self.assertNotIn("compare", flat)
        given = build_diagnosis(frame, exp_id="exp_1", metrics=METRICS, baseline_metrics={"ods_short": 84.0, "nanwang_short": 80.0})
        self.assertEqual(given["summary"]["scores"]["delta_vs_exp_0"], {"ods_short": 1.0})


@needs_numeric
class TestSizeAndSpeed(DiagnoseCase):
    def test_sections_are_compact(self) -> None:
        rng = np.random.default_rng(0)

        def predict(true: Any, minutes: Any, lead: Any) -> Any:
            return cloudy_sky(minutes - 30) * 0.83 + rng.normal(0.01, 0.06, len(true))

        frame = make_frame(cloudy_sky, predict, stations=[f"station_{k:02d}" for k in range(8)], cap=123.4)
        state = {"log_history": [{"step": 10, "epoch": 1.0, "loss": 0.12345}, {"step": 10, "epoch": 1.0, "eval_loss": 0.23456}]}
        base = build_diagnosis(frame, metrics=METRICS)
        parent = build_diagnosis(frame, exp_id="exp_1", metrics=METRICS, references={"exp_0": base})
        bundle = build_diagnosis(frame, exp_id="exp_12", metrics=METRICS, trainer_state=state, references={"exp_1": parent, "exp_0": base})
        # With the real Qwen2.5/Qwen3/Qwen3.5 tokenizers a bundle like this has 645, 335, 359, 469 and 436 tokens.
        for name, limit in (("summary", 660), ("hourly", 290), ("stations", 390), ("worst_cases", 490), ("compare", 420)):
            self.assertLess(estimated_tokens(bundle[name]), limit, name)

    def test_large_tables_are_sampled_the_same_way_every_time(self) -> None:
        def run(delay: int, limit: Any) -> Dict[str, Any]:
            frame = make_frame(cloudy_sky, lambda true, minutes, lead: cloudy_sky(minutes - delay * STEP), stations=("A", "B"),
                               days=8, every=2)
            return build_diagnosis(frame, config=DiagnosisConfig(max_windows=limit))

        full, sampled = run(2, None)["summary"], run(2, 200)
        self.assertEqual(sampled, run(2, 200))
        self.assertNotIn("sampled_windows", full["meta"])
        self.assertEqual((sampled["summary"]["meta"]["n_windows"], sampled["summary"]["meta"]["sampled_windows"]), (768, 200))
        for regime in ("clear_sky", "cloudy_ramp"):
            exact, estimate = (s["regime_breakdown"][regime]["nrmse_pct"] for s in (full, sampled["summary"]))
            self.assertAlmostEqual(estimate / exact, 1, delta=0.05)

    def test_a_proxy_sized_table_takes_under_a_second(self) -> None:
        frame = make_frame(cloudy_sky, lambda true, minutes, lead: cloudy_sky(minutes - 30) * 0.9,
                           stations=[f"S{k}" for k in range(10)], days=10, every=1)
        started = time.process_time()
        build_diagnosis(frame)
        self.assertLess(time.process_time() - started, 1.0, f"{len(frame)} windows")


@needs_numeric
class TestCallback(DiagnoseCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, name: str, bias: float) -> Path:
        path = self.root / name / "validation" / "predictions.parquet"
        path.parent.mkdir(parents=True)
        make_frame(cloudy_sky, lambda true, minutes, lead: true + bias).to_parquet(path, index=False)
        return path

    def test_l2_fills_the_diagnosis_and_the_agent_can_drill_down(self) -> None:
        from solarevo.verifiers import l2_proxy_runner as l2

        base = build_diagnosis(self.write("base", 0.08), metrics=METRICS)
        runs = {"exp_1": 0.05, "exp_3": 0.02}

        def fake_run(workspace: Any, config: Any, exp_id: str) -> Any:
            path = self.write(exp_id, runs[exp_id])
            state = path.parents[1] / "train/trials/trial_00000/hf"
            for step in (2, 10):  # numeric, not alphabetical, order decides which one is last
                (state / f"checkpoint-{step}").mkdir(parents=True)
                (state / f"checkpoint-{step}/trainer_state.json").write_text(
                    json.dumps({"global_step": step, "log_history": [{"step": step, "loss": step / 100}]}), encoding="utf-8")
            return l2.L2RunResult(ok=True, run_dir=path.parents[1], log_path=self.root / "log", duration_s=1.0,
                                  metrics={**METRICS, "ods_short": 86.0}, pred_parquet_path=path)

        ctx = make_context(self.root / "ws", diagnoses={"exp_0": base})
        config = l2.L2ProxyConfig(train_dir=self.root, valid_dir=self.root)
        ctx.l2_verifier = l2.make_l2_verifier(config, {**METRICS, "ods_short": 85.0}, on_l2_complete=make_l2_diagnosis_callback(ctx))
        env = SolarEvoEnv(ctx)
        first = env.reset()[1]["content"]
        self.assertIn('"regime_breakdown"', first)
        self.assertNotIn('"worst"', first)

        def tool(action: Any) -> Dict[str, Any]:
            return json.loads(env.step(action)[0][0]["content"])

        with mock.patch.object(l2, "run_l2_proxy", fake_run):
            for body in ("a = 1\n",):  # exp_1 is measured
                tool(act(patch(body)))
                tool(act(verify("l1")))
                self.assertTrue(tool(act(verify("l2")))["ok"])
            for body in ("a = 2\n", "a = 3\n"):  # exp_2 is only an intermediate patch of the second trial
                tool(act(patch(body)))
            tool(act(verify("l1")))
            self.assertTrue(tool(act(verify("l2")))["ok"])

        self.assertEqual(set(ctx.diagnoses), {"exp_0", "exp_1", "exp_3"})
        summary = tool(act(call("get_diagnosis", exp_id="exp_3")))["result"]["diagnosis"]
        self.assertEqual(summary["regime_breakdown"]["overall"]["nrmse_pct"], 2.0)
        self.assertEqual(summary["scores"]["delta_vs_exp_0"]["ods_short"], 1.0)
        self.assertEqual(summary["training_dynamics"], {"train_loss_final": 0.1})
        compare = tool(act(call("get_diagnosis", exp_id="exp_3", section="compare")))["result"]["diagnosis"]
        self.assertEqual(compare["columns"], ["exp_3", "minus_exp_1", "minus_exp_0"])  # skips the unmeasured exp_2
        self.assertEqual(compare["overall"]["nrmse_pct"], [2.0, -3.0, -6.0])

    def test_a_rerun_of_the_baseline_is_not_compared_with_itself(self) -> None:
        path = self.write("base", 0.08)
        ctx = make_context(self.root / "ws", diagnoses={"exp_0": build_diagnosis(path, metrics=METRICS)})
        make_l2_diagnosis_callback(ctx)(ctx.lineage["exp_0"], {"metrics": METRICS, "pred_parquet_path": str(path)})
        self.assertNotIn("compare", ctx.diagnoses["exp_0"])
        self.assertNotIn("delta_vs_exp_0", ctx.diagnoses["exp_0"]["summary"]["scores"])

    def test_callback_without_predictions_records_nothing(self) -> None:
        ctx = make_context(self.root / "ws")
        node = ExperimentNode("exp_1", "exp_0", "Follow-up", "test hypothesis")
        ctx.lineage["exp_1"] = node
        with self.assertLogs("solarevo.diagnose", "WARNING"):
            make_l2_diagnosis_callback(ctx)(node, {"metrics": METRICS})
        self.assertNotIn("exp_1", ctx.diagnoses)

    def test_bundle_survives_the_baseline_cache(self) -> None:
        from solarevo.verifiers.workspace import BaselineCache

        bundle = build_diagnosis(self.write("base", 0.08), metrics=METRICS)
        entry = BaselineCache(self.root / "cache").put("0" * 64, METRICS, bundle)
        self.assertEqual(entry.diagnosis, bundle)


BUNDLE = {
    "summary": {"meta": {"exp_id": "exp_0"}, "regime_breakdown": {"ramp_to_clear_ratio": 2.4}},
    "hourly": {"hour": [12], "nrmse_pct": [7.1]},
    "stations": {"worst": [{"station": "S9"}]},
    "worst_cases": {"cases": [{"station": "S7"}]},
}


class TestSectionTool(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.legacy = {"station": "station_01", "cloudy_ramp_mae": 0.148}
        self.ctx = make_context(self.root, diagnoses={"exp_0": BUNDLE, "exp_1": self.legacy})
        self.reg = ToolRegistry(self.ctx)

    def get(self, **arguments: Any) -> Any:
        return self.reg.dispatch("get_diagnosis", arguments)

    def test_bundle_sections(self) -> None:
        for arguments in ({"exp_id": "exp_0"}, {"exp_id": "exp_0", "section": "summary"}, {"exp_id": "exp_0", "section": None}):
            result = self.get(**arguments).result
            self.assertEqual(result, {"exp_id": "exp_0", "section": "summary", "diagnosis": BUNDLE["summary"],
                                      "other_sections": ["hourly", "stations", "worst_cases"]})
        self.assertEqual(self.get(exp_id="exp_0", section="hourly").result,
                         {"exp_id": "exp_0", "section": "hourly", "diagnosis": BUNDLE["hourly"]})

    def test_flat_dictionary_is_returned_as_before(self) -> None:
        for arguments in ({"exp_id": "exp_1"}, {"exp_id": "exp_1", "section": "summary"}):
            self.assertEqual(self.get(**arguments).result, {"exp_id": "exp_1", "diagnosis": self.legacy})
        self.ctx.diagnoses["exp_2"] = {"summary": "text", "mae": 1}
        self.ctx.diagnoses["exp_3"] = {"summary": {"mae": 1}, "station": "A"}
        for exp_id in ("exp_2", "exp_3"):  # an old dictionary that happens to use the word
            self.assertIs(self.get(exp_id=exp_id).result["diagnosis"], self.ctx.diagnoses[exp_id])

    def test_unavailable_and_invalid_sections(self) -> None:
        for exp_id, section, code, available in (
            ("exp_0", "compare", "SECTION_NOT_AVAILABLE", ["summary", "hourly", "stations", "worst_cases"]),
            ("exp_1", "hourly", "SECTION_NOT_AVAILABLE", ["summary"]),
            ("exp_0", "everything", "INVALID_SECTION", ["summary", "hourly", "stations", "worst_cases"]),
            ("exp_0", ["hourly"], "INVALID_SECTION", ["summary", "hourly", "stations", "worst_cases"]),
        ):
            response = self.get(exp_id=exp_id, section=section)
            self.assertFalse(response.ok)
            self.assertEqual((response.error["code"], response.error["available_sections"]), (code, available))
            self.assertIn(available[-1], response.error["message"])
        self.assertEqual(self.get(exp_id="exp_9", section="hourly").error["code"], "DIAGNOSIS_NOT_FOUND")

    def test_schema(self) -> None:
        parameters = OPENAI_TOOL_SCHEMAS[0]["function"]["parameters"]
        self.assertEqual(parameters["required"], ["exp_id"])
        self.assertEqual(parameters["properties"]["section"]["enum"], ["summary", "hourly", "stations", "worst_cases", "compare"])

    def test_prompt_holds_only_the_summary(self) -> None:
        env = SolarEvoEnv(self.ctx)
        prompt = env.reset()[1]["content"]
        self.assertIn(json.dumps(BUNDLE["summary"], separators=(",", ":")), prompt)
        for leaked in ("S9", "S7", "7.1"):
            self.assertNotIn(leaked, prompt)
        self.assertIn("hourly, stations, worst_cases", prompt)

    def test_prompt_of_a_flat_dictionary_holds_all_of_it(self) -> None:
        env = SolarEvoEnv(make_context(self.root / "flat", diagnoses={"exp_0": self.legacy}))
        self.assertTrue(env.reset()[1]["content"].startswith(
            f"Baseline diagnosis (exp_0):\n{json.dumps(self.legacy, separators=(',', ':'))}\n\nLineage table:"))


if __name__ == "__main__":
    unittest.main()
