"""Tests of the input sensitivity probe: the PyTorch core on synthetic models, the child process, and real M6.

The real run takes about a minute; enable it with SOLAREVO_SMOKE=1 and a Python that has torch.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Dict
from unittest import mock

import test_verifiers_l2 as l2

from solarevo.diagnose.sensitivity_probe import ProbeConfig, probe_inputs, run_sensitivity_probe
from solarevo.verifiers.l2_proxy_runner import L2ProxyConfig, L2RunResult, run_l2_proxy
from solarevo.verifiers.workspace import WorkspaceManager

ROOT = Path(__file__).resolve().parents[1]
HAS_TORCH = all(importlib.util.find_spec(name) for name in ("torch", "numpy", "pandas", "pyarrow"))


class TestLightImport(unittest.TestCase):
    def test_import_needs_neither_torch_nor_numpy(self) -> None:
        code = ("import sys; sys.modules.update(torch=None, numpy=None, pandas=None);"
                "import solarevo.diagnose.sensitivity_probe as p; print(p.ProbeConfig())")
        result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_bad_settings_are_rejected(self) -> None:
        for settings in ({"mode": "noise"}, {"max_windows": 1}, {"timeout_s": 0}, {"repeats": 0}):
            with self.subTest(settings), self.assertRaises(ValueError):
                ProbeConfig(**settings)


@unittest.skipUnless(HAS_TORCH, "needs torch")
class TestCore(unittest.TestCase):
    DAYS, STEPS = 24, 96

    def setUp(self) -> None:
        import numpy as np
        import torch

        rng = np.random.default_rng(0)
        issue_hours = (0, 6, 12, 18)
        self.issued = np.array([np.datetime64("2026-05-01T00:00") + np.timedelta64(24 * day + hour, "h")
                                for day in range(self.DAYS) for hour in issue_hours])
        weather = np.repeat(rng.uniform(0.2, 1.0, self.DAYS + 2), 24 * 4)  # one cloudiness per calendar day
        hours = np.arange(len(weather)) / 4
        self.clear = np.clip(np.sin((hours % 24 - 6) / 12 * np.pi), 0, None)
        first = ((self.issued - self.issued[0]) / np.timedelta64(15, "m")).astype(int)
        index = first[:, None] + 1 + np.arange(self.STEPS)
        ghi = (self.clear * weather)[index]
        count = len(index)
        self.shape = torch.tensor(self.clear[index], dtype=torch.float32)
        self.batch = {
            "ghi": torch.tensor(1000 * ghi, dtype=torch.float32),
            "temp": torch.tensor(rng.normal(20, 5, (count, self.STEPS)), dtype=torch.float32),
            "wind": torch.tensor(rng.normal(5, 1, (count, self.STEPS)), dtype=torch.float32),
            "cap": torch.full((count,), 50.0),
        }
        self.truth = 50 * ghi

        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor([0.05, 0.0]))
                self.dropout = torch.nn.Dropout(0.5)

            def forward(self, batch_dict: Dict[str, Any], labels: Any = None) -> Any:
                return self.dropout(self.weight[0] * batch_dict["ghi"] + self.weight[1] * batch_dict["temp"])

        self.model = Model()

    def probe(self, model: Any = None, **settings: Any) -> Dict[str, Any]:
        rows = {"truth": self.truth, "capacity": self.batch["cap"], "issued": self.issued}
        rows.update({key: settings.pop(key) for key in list(settings) if key in ("truth", "station", "issued")})
        names = settings.pop("inputs", ["temp", "wind", "ghi"])
        return probe_inputs(model or self.model, self.batch, names, probe=ProbeConfig(**settings), **rows)

    def status(self, result: Dict[str, Any]) -> Dict[str, str]:
        return {item["name"]: item["status"] for item in result["inputs"]}

    def test_used_unused_and_unread_inputs(self) -> None:
        for mode in ("same_time", "shuffle", "zero"):
            result = self.probe(mode=mode)
            self.assertEqual(self.status(result), {"ghi": "used", "temp": "unused", "wind": "not_read"}, mode)
            self.assertEqual([item["name"] for item in result["inputs"]], ["ghi", "temp", "wind"])
            ghi, temp, wind = result["inputs"]
            self.assertGreater(ghi["drop"], 3)
            self.assertEqual(temp["drop"], 0)
            self.assertNotIn("drop", wind)
            json.dumps(result, allow_nan=False)
            self.assertNotIn("null", json.dumps(result))
        self.assertLess(result["nrmse_pct"], 0.01)

    def test_day_and_night_alone_do_not_count_as_use(self) -> None:
        import torch

        class ClockModel(torch.nn.Module):
            """Reads irradiance, but only to tell day from night."""

            def forward(self, batch_dict: Dict[str, Any], labels: Any = None) -> Any:
                day = (batch_dict["ghi"] > 0).float()
                return 30 * day * (0.5 + 0.5 * day)

        result = self.probe(ClockModel(), inputs=["ghi"])
        self.assertEqual(result["inputs"], [{"name": "ghi", "status": "unused", "drop": 0.0}])
        for misleading in ("shuffle", "zero"):  # why they are not the default
            self.assertEqual(self.status(self.probe(ClockModel(), inputs=["ghi"], mode=misleading)), {"ghi": "used"})

    def test_drop_is_in_points_of_daytime_nrmse(self) -> None:
        import numpy as np

        result = self.probe(inputs=["ghi"], mode="zero")
        hour = (self.issued.astype("datetime64[h]").astype(int) % 24)[:, None] + np.arange(1, self.STEPS + 1) / 4
        day = (hour % 24 >= 6) & (hour % 24 < 20)
        expected = 100 * np.sqrt(((self.truth / 50)[day] ** 2).mean())
        self.assertAlmostEqual(result["inputs"][0]["drop"], expected, places=1)

    def test_stations_are_not_mixed(self) -> None:
        import numpy as np

        # Two windows per station and time: the only partner is the other day of the same station.
        station = np.repeat(np.arange(self.DAYS // 2), 8)
        scale = self.batch["ghi"].new_tensor(1.0 + station)[:, None]
        self.batch["ghi"] = self.batch["ghi"] * 0 + 100 * scale  # the same on both days, different between stations
        result = self.probe(inputs=["ghi"], station=station)
        self.assertEqual(self.status(result), {"ghi": "not_measurable"})
        self.assertIn("between days", result["inputs"][0]["reason"])

    def test_too_few_partners_is_not_a_number(self) -> None:
        import numpy as np

        self.issued = np.datetime64("2026-05-01T00:00") + np.arange(len(self.issued)) * np.timedelta64(15, "m")
        result = self.probe()
        self.assertEqual(self.status(result), {"ghi": "not_measurable", "temp": "not_measurable", "wind": "not_read"})
        self.assertTrue(all("drop" not in item for item in result["inputs"]))
        json.dumps(result, allow_nan=False)

    def test_an_input_that_makes_the_forecast_worse_is_not_called_unused(self) -> None:
        import torch

        class Backwards(torch.nn.Module):
            def forward(self, batch_dict: Dict[str, Any], labels: Any = None) -> Any:
                sunny = batch_dict["ghi"].amax(dim=1, keepdim=True) / 1000
                return 50 * batch_dict["clock"] * (1.2 - sunny)  # less power, the more sun

        self.batch["clock"] = self.shape
        (item,) = self.probe(Backwards(), inputs=["ghi"])["inputs"]
        self.assertEqual(item["status"], "harmful")
        self.assertLess(item["drop"], 0)

    def test_groups_are_replaced_together(self) -> None:
        result = self.probe(inputs={"weather": ["ghi", "temp"], "none": ["wind"]})
        self.assertEqual(self.status(result), {"weather": "used", "none": "not_read"})

    def test_deterministic_and_without_side_effects(self) -> None:
        import torch

        self.model.train()
        before = copy.deepcopy(self.batch), copy.deepcopy(self.model.state_dict())
        first = self.probe()
        self.assertEqual(first, self.probe())  # dropout is off, the permutation is seeded
        self.assertTrue(self.model.training)
        self.assertFalse(self.model._forward_pre_hooks)
        for old, new in ((before[0], self.batch), (before[1], self.model.state_dict())):
            self.assertTrue(all(torch.equal(old[key], new[key]) for key in old))
        self.assertIsNone(self.model.weight.grad)

    def test_a_model_that_copies_the_batch_is_read_conservatively(self) -> None:
        import torch

        class Copying(torch.nn.Module):
            def forward(self, batch_dict: Dict[str, Any], labels: Any = None) -> Any:
                batch = dict(batch_dict)
                batch["ghi"] *= 0.05  # in place: must not reach the caller's tensors
                return batch["ghi"]

        before = self.batch["ghi"].clone()
        self.assertEqual(self.status(self.probe(Copying())), {"ghi": "used", "temp": "unused", "wind": "unused"})
        self.assertTrue(torch.equal(before, self.batch["ghi"]))

    def test_non_finite_forecasts_are_an_error(self) -> None:
        import torch

        class Broken(torch.nn.Module):
            def forward(self, batch_dict: Dict[str, Any], labels: Any = None) -> Any:
                return batch_dict["ghi"] / 0

        with self.assertRaisesRegex(ValueError, "finite"):
            self.probe(Broken())

    def test_daytime_matches_the_diagnosis(self) -> None:
        from solarevo.diagnose import _probe_worker, pv_diagnose

        self.assertEqual(_probe_worker.DAY_HOURS, pv_diagnose.DAY_HOURS)

    def test_window_choice_is_bounded_spread_and_paired(self) -> None:
        import numpy as np

        from solarevo.diagnose._probe_worker import choose_windows

        days = np.arange(40) * np.timedelta64(1, "D")
        times = (np.datetime64("2026-05-01T00:00") + days[:, None] + np.arange(96) * np.timedelta64(15, "m")).ravel()
        station, issued = np.repeat(np.arange(10), len(times)), np.tile(times, 10)
        chosen = choose_windows(station, issued, max_windows=256)
        self.assertLessEqual(len(chosen), 256)
        self.assertGreater(len(chosen), 200)
        self.assertGreaterEqual(len(set(station[chosen])), 4)
        keys = list(zip(station[chosen], issued[chosen].astype("datetime64[m]").astype(int) % 1440))
        self.assertGreaterEqual(min(keys.count(key) for key in set(keys)), 4)
        self.assertGreaterEqual(len({minute for _, minute in keys}), 4)
        self.assertTrue(np.array_equal(chosen, choose_windows(station, issued, max_windows=256)))
        # Issue times that occur on one day only cannot be permuted, so they are not worth a window.
        once = times[0] + np.timedelta64(7, "m") + np.arange(90) * np.timedelta64(15, "m")
        issued = np.concatenate([times[:96 * 3], once])
        chosen = choose_windows(np.zeros(len(issued)), issued, max_windows=64)
        self.assertFalse(set(chosen) & set(range(96 * 3, len(issued))))


class TestChildProcess(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = L2ProxyConfig(train_dir=self.root, valid_dir=self.root, cuda_visible_devices="7")
        self.run_result = L2RunResult(ok=True, run_dir=self.root / "run", log_path=self.root / "log", duration_s=1.0)
        bundle = self.root / "run/final_checkpoint/bundle.json"
        bundle.parent.mkdir(parents=True)
        bundle.write_text("{}", encoding="utf-8")

    def stub(self, body: str) -> Any:
        worker = self.root / "worker.py"
        worker.write_text("import json, os, sys, time\nrequest = json.load(open(sys.argv[1]))\n" + body, encoding="utf-8")
        return mock.patch("solarevo.diagnose.sensitivity_probe._WORKER", worker)

    def test_result_and_environment(self) -> None:
        body = ("out = {'ok': True, 'result': {'cuda': os.environ['CUDA_VISIBLE_DEVICES'], 'cwd': os.getcwd(),\n"
                "  'windows': request['probe']['max_windows'], 'pycache': os.environ['PYTHONPYCACHEPREFIX']}}\n"
                "json.dump(out, open(request['result_path'], 'w'))\n")
        with self.stub(body):
            result = run_sensitivity_probe(self.root, self.run_result, self.config, ProbeConfig(max_windows=64))
        self.assertEqual((result["cuda"], result["cwd"], result["windows"]), ("7", str(self.root.resolve()), 64))
        self.assertTrue(result["pycache"].startswith(str((self.root / "run").resolve())))

    def test_timeout_kills_the_whole_group(self) -> None:
        body = ("import subprocess\nchild = subprocess.Popen(['sleep', '60'])\n"
                "open(os.path.join(request['workspace'], 'pid'), 'w').write(str(child.pid))\ntime.sleep(60)\n")
        started = time.monotonic()
        with self.stub(body), self.assertRaisesRegex(RuntimeError, "timeout_s=1"):
            run_sensitivity_probe(self.root, self.run_result, self.config, ProbeConfig(timeout_s=1))
        self.assertLess(time.monotonic() - started, 5)
        stat = Path("/proc", (self.root / "pid").read_text(), "stat")
        for _ in range(50):
            if not stat.exists() or stat.read_text().split()[2] == "Z":
                return
            time.sleep(0.05)
        self.fail("the grandchild survived")

    def test_failures_are_readable(self) -> None:
        report = "json.dump({'ok': False, 'failure_kind': 'oom', 'traceback': 'CUDA out of memory'}, open(request['result_path'], 'w'))"
        for body, text in ((report, "oom.*\n.*CUDA out of memory"), ("print('boom'); sys.exit(3)", "exit code 3.*\n(.|\n)*boom")):
            with self.stub(body), self.assertRaisesRegex(RuntimeError, text):
                run_sensitivity_probe(self.root, self.run_result, self.config)

    def test_a_run_without_checkpoint(self) -> None:
        (self.root / "run/final_checkpoint/bundle.json").unlink()
        with self.assertRaisesRegex(RuntimeError, "checkpoint"):
            run_sensitivity_probe(self.root, self.run_result, self.config)


@unittest.skipUnless(os.environ.get("SOLAREVO_SMOKE") and l2.HAS_PIPELINE_DEPS and l2.TARGET_REPO.is_dir(),
                     "set SOLAREVO_SMOKE=1 and use a Python with torch, transformers and datasets")
class TestRealM6(unittest.TestCase):
    INPUTS = ("general_ghi", "general_temp", "general_ghi_predict", "general_temp_predict", "observe_power", "tsfm_cov_predict")

    def _write_split(self, name: str, start: str, days: int, station: str = "A") -> Path:
        """Weather differs from day to day, unlike in the L2 smoke data, where a permutation changes nothing."""
        import numpy as np
        import pandas as pd

        rng = np.random.default_rng(days)
        times = pd.date_range(start, periods=days * 96, freq="15min")
        calendar = pd.date_range(times[0] - pd.Timedelta("8D"), times[-1] + pd.Timedelta("3D"), freq="15min")
        hours = np.asarray(calendar.hour + calendar.minute / 60)
        weather = np.repeat(rng.uniform(0.2, 1, len(calendar) // 96 + 2), 96)[: len(calendar)]
        ghi = (np.clip(np.sin((hours - 6) / 12 * np.pi), 0, None) * weather * 1000).astype(np.float32)
        temp = (20 + 10 * weather + rng.normal(0, 1, len(ghi))).astype(np.float32)
        power = (ghi * 0.08).astype(np.float32)
        at = calendar.get_indexer(times)

        def rows(values: Any, first: int, count: int) -> list:
            return [values[i + first : i + first + count] for i in at]

        frame = pd.DataFrame({
            "timestamp_win": times, "station": station, "cap_power_on": 100.0,
            "observe_power": rows(power, -671, 672), "general_ghi": rows(ghi, -671, 672), "general_temp": rows(temp, -671, 672),
            "observe_power_future": rows(power, 1, 192), "general_ghi_predict": rows(ghi, 1, 192),
            "general_temp_predict": rows(temp, 1, 192), "tsfm_cov_predict": rows(power * 0.9, 1, 192)})
        directory = self.root / name
        directory.mkdir(exist_ok=True)
        frame.to_parquet(directory / f"{station}.parquet", index=False)
        return directory

    def test_probe_after_a_real_proxy_run(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        config = L2ProxyConfig(train_dir=self._write_split("train", "2026-05-01", 3), valid_dir=self._write_split("valid", "2026-06-01", 8),
                               max_steps=40, device="cpu", overrides={"train": {"batch_size": 16, "logging_steps": 10, "lr": 0.002}})
        manager = WorkspaceManager(l2.TARGET_REPO, self.root / "episodes")
        with mock.patch.dict(os.environ, {"OMP_NUM_THREADS": "1"}), manager.session() as workspace:
            yaml_path = workspace / "forecast_backbones/exp_m6/config/configs.yaml"
            text = yaml_path.read_text(encoding="utf-8")
            yaml_path.write_text(text.replace("d_model: 256", "d_model: 16").replace("d_ff: 1024", "d_ff: 32"), encoding="utf-8")
            run = run_l2_proxy(workspace, config, "exp_0").raise_for_failure()
            started = time.monotonic()
            result = run_sensitivity_probe(workspace, run, config, ProbeConfig(max_windows=64))
            print("\n", round(time.monotonic() - started, 1), "s", json.dumps(result))
            manager.verify_frozen(workspace)
        self.assertEqual({item["name"] for item in result["inputs"]}, set(self.INPUTS))
        # M6 takes the hint forecast through data.future_target, so nothing here goes unread.
        self.assertTrue(all(item["status"] in ("used", "unused", "harmful") for item in result["inputs"]), result)
        self.assertGreater(result["n_windows"], 32)
        json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
