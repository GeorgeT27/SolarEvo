"""Offline tests of ``solarevo verify-l3`` and ``export-sft --l3-verdicts``; only training is replaced."""

from __future__ import annotations

import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Tuple
from unittest import mock

import yaml
from runtime_fixtures import make_context, score_baseline
from test_l2_calibration import MODEL_YAML, FakeTraining, make_repo

from solarevo.cli import main
from solarevo.runtime import SolarEvoEnv
from solarevo.runtime.sft_export import convert_trace_file


class FilterCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.repo = make_repo(self.root)
        self.runs, self.trace, self.out = self.root / "runs", self.root / "runs/trace.jsonl", self.root / "l3/verdicts.jsonl"
        self.runs.mkdir()
        self.training = FakeTraining()
        self.error = ""

    def episode(self, name: str, quality: float, l2: Any = 0.03, *, best: str = "exp_2", artifact: bool = True, model: str = "m6",
                **record: Any) -> None:
        """An episode whose best experiment gains ``quality`` under L3 and gained ``l2`` under L2."""
        if artifact:
            directory = self.runs / name / "artifacts" / f"exp_{model}"
            (directory / "config").mkdir(parents=True)
            (directory / "config/configs.yaml").write_text(yaml.safe_dump({**MODEL_YAML, "model": {"dropout": 0.3, "quality": quality}}))
        segments = [{"exp_id": "exp_1", "delta_gain": 0.5}, {"exp_id": best, "delta_gain": l2}, {"fold_reason": "finish"}]
        values = {"episode_id": name, "base_model": model, "station_id": "s1", "split_group": "held_in", "best_exp_id": best,
                  "segments": segments, **record}
        with self.trace.open("a") as trace:
            trace.write(json.dumps({key: value for key, value in values.items() if value is not None}) + "\n")

    def cli(self, *arguments: str) -> Tuple[int, List[Dict[str, Any]]]:
        out, err = io.StringIO(), io.StringIO()
        with mock.patch("solarevo.verifiers.l2_proxy_runner.run_l2_proxy", self.training), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(list(arguments))
        self.error = err.getvalue()
        return code, [json.loads(line) for line in out.getvalue().splitlines() if line.startswith("{")]

    def verify(self, *arguments: str, data: Tuple[str, ...] = ()) -> Tuple[int, Dict[str, Any]]:
        data = data or ("--train-dir", str(self.root / "train"), "--valid-dir", str(self.root / "valid"), "--station-id", "s1")
        code, lines = self.cli("verify-l3", "--trace", str(self.trace), "--base-model", "m6", "--target-repo", str(self.repo),
                               "--artifacts-root", str(self.runs), "--l3-epochs", "30", "--l3-timeout-s", "600", "--out", str(self.out),
                               *data, *arguments)
        return code, lines[-1] if lines else {}

    def verdicts(self) -> Dict[str, str]:
        return {name: record["verdict"] for name, record in self.records().items()}

    def records(self) -> Dict[str, Dict[str, Any]]:
        return {record["episode_id"]: record for record in map(json.loads, self.out.read_text().splitlines())}


class TestVerdicts(FilterCase):
    def test_all_four(self) -> None:
        self.episode("good", 0.02)
        self.episode("overfit", -0.02)
        self.episode("flat", 0.001)  # not beyond the noise
        self.episode("baseline_best", 0.0, best="exp_0", l2=None)
        self.episode("weak_l2", 0.02, l2=0.001)
        self.episode("crash", 0.02)
        crash = self.runs / "crash/artifacts/exp_m6/config/configs.yaml"
        crash.write_text(crash.read_text().replace("0.02", "0.77"))
        self.training.score = lambda exp_id, quality, config: None if quality == 0.77 else quality
        code, totals = self.verify()
        self.assertEqual(code, 0, self.error)
        self.assertEqual(self.verdicts(), {"good": "confirmed", "overfit": "proxy_overfit", "flat": "proxy_overfit",
                                           "baseline_best": "neutral", "weak_l2": "neutral", "crash": "failed"})
        self.assertEqual(totals["verdicts"], {"confirmed": 1, "failed": 1, "neutral": 2, "proxy_overfit": 2})
        self.assertEqual(self.training.names().count("exp_0"), 3)  # one baseline with three seeds, for all episodes
        self.assertEqual(self.training.names().count("exp_2"), 4)  # neutral episodes are not trained
        good = self.records()["good"]
        self.assertAlmostEqual(good["l3_delta_gain"], 0.02)
        self.assertEqual((good["l2_delta_gain"], good["base_model"]), (0.03, "m6"))
        self.assertEqual(self.records()["crash"]["failure_kind"], "timeout")

    def test_regressed_board_is_overfitting(self) -> None:
        self.episode("ep", 0.05)
        plain = self.training.__call__

        def one_board_down(workspace: Path, config: Any, exp_id: str) -> Any:
            result = plain(workspace, config, exp_id)
            if exp_id != "exp_0":
                result.metrics["nanwang_short"] = 95.0
            return result

        with mock.patch.object(self, "training", one_board_down):
            self.verify()
        record = self.records()["ep"]
        self.assertGreater(record["l3_delta_gain"], 0.002)
        self.assertEqual((record["verdict"], list(record["l3_regressed_boards"])), ("proxy_overfit", ["nanwang_short"]))

    def test_changed_frozen_code_and_linked_artifact_fail(self) -> None:
        self.episode("cheat", 0.05)
        self.episode("link", 0.05)
        (self.runs / "link/artifacts/exp_m6/data").symlink_to(self.root)

        def cheat(workspace: Path) -> None:
            if self.training.names()[-1] != "exp_0":
                (workspace / "pipelines/a.py").write_text("x = 2\n")

        self.training.inside = cheat
        self.verify()
        self.assertEqual({(r["verdict"], r["failure_kind"]) for r in self.records().values()}, {("failed", "integrity")})
        self.assertEqual(self.training.names().count("exp_2"), 1)

    def test_significance_of_the_episode_counts(self) -> None:
        self.episode("noisy", 0.05, l2=0.03, significance_delta=0.04)
        self.verify()
        self.assertEqual(self.verdicts(), {"noisy": "neutral"})
        self.assertEqual(self.training.calls, [])

    def test_measured_l3_noise_raises_the_threshold(self) -> None:
        self.episode("ep", 0.01)
        self.training.score = lambda exp_id, quality, config: quality + (config.seed - 42) * 0.02 * (exp_id == "exp_0")
        self.verify()
        record = self.records()["ep"]
        self.assertGreater(record["l3_threshold"], 0.02)
        self.assertEqual(record["verdict"], "proxy_overfit")

    def test_only_borderline_results_get_more_seeds(self) -> None:
        self.episode("clear", 0.3)
        self.episode("close", 0.03)
        # exp_0 varies, so the noise is about 0.028; under seed 42 "close" is below it, the mean of all seeds decides.
        self.training.score = lambda exp_id, quality, config: (
            (config.seed - 42) * 0.02 if exp_id == "exp_0" else quality + (config.seed - 42) * 0.06 * (quality < 0.1))
        self.verify("--l3-confirm-seeds", "3")
        seeds = {name: sorted(record["l3_seed_metrics"]) for name, record in self.records().items()}
        self.assertEqual(seeds, {"clear": ["42"], "close": ["42", "43", "44"]})
        # Mean 0.09 against the mean 0.02 of exp_0 with the same seeds.
        self.assertAlmostEqual(self.records()["close"]["l3_delta_gain"], (1.09 - 1.02) / 1.02)
        self.assertEqual(self.verdicts()["close"], "confirmed")

    def test_missing_artifact_is_not_a_failed_model(self) -> None:
        self.episode("gone", 0.05, artifact=False)
        with self.assertLogs("solarevo", "WARNING") as logs:
            code, totals = self.verify()
        self.assertEqual((code, totals["skipped"], totals["verdicts"]), (1, {"missing_artifact": 1}, {}))
        self.assertIn("keep_mutable", logs.output[0])

    def test_failed_baseline_leaves_episodes_unjudged(self) -> None:
        self.episode("ep", 0.05)
        self.training.score = lambda exp_id, quality, config: None
        code, totals = self.verify()
        self.assertEqual((code, totals["skipped"]), (1, {"baseline_failed": 1}))
        self.assertFalse(self.out.exists())


class TestSelection(FilterCase):
    def test_other_models_are_skipped_or_refused(self) -> None:
        self.episode("mine", 0.02)
        self.episode("theirs", 0.02, model="m8")
        self.assertEqual(self.verify("--strict-base-model")[0], 2)
        self.assertEqual(self.training.calls, [])
        code, totals = self.verify()
        self.assertEqual((code, totals["skipped"], self.verdicts()), (0, {"other_base_model": 1}, {"mine": "confirmed"}))
        self.assertEqual({config.base_model for _, config, _ in self.training.calls}, {"m6"})

    def test_old_traces_are_recognized_by_their_artifact(self) -> None:
        self.episode("mine", 0.02, base_model=None)
        self.episode("theirs", 0.02, model="m8", base_model=None)
        self.episode("unknown", 0.02, base_model=None, artifact=False)
        code, totals = self.verify()
        self.assertEqual((code, self.verdicts()), (1, {"mine": "confirmed"}))
        self.assertEqual(totals["skipped"], {"missing_artifact": 1, "other_base_model": 1})

    def manifest(self, *episodes: Dict[str, Any]) -> Tuple[str, ...]:
        path = self.root / "batch.json"
        defaults = {"target_repo": str(self.repo), "model": "x", "base_model": "m6"}
        path.write_text(json.dumps({"defaults": defaults, "episodes": list(episodes)}))
        return ("--manifest", str(path))

    def data(self, station: str, **more: str) -> Dict[str, str]:
        for name in ("train", "valid"):
            (self.root / station / name).mkdir(parents=True, exist_ok=True)
        return {"station_id": station.split("_")[0], "train_dir": str(self.root / station / "train"),
                "valid_dir": str(self.root / station / "valid"), **more}

    def test_each_station_uses_its_own_data_and_baseline(self) -> None:
        self.episode("a1", 0.02, station_id="A")
        self.episode("a2", 0.02, station_id="A")
        self.episode("b1", 0.02, station_id="B")
        code, _ = self.verify(data=self.manifest(self.data("A"), self.data("B")))
        self.assertEqual(code, 0, self.error)
        used = [(exp_id, Path(config.train_dir).parent.name) for exp_id, config, _ in self.training.calls]
        self.assertEqual({key: used.count(key) for key in used}, {("exp_0", "A"): 3, ("exp_0", "B"): 3, ("exp_2", "A"): 2, ("exp_2", "B"): 1})

    def test_ambiguous_and_unknown_stations_are_errors(self) -> None:
        self.episode("ep", 0.02, station_id="A")
        both = [self.data("A_1"), self.data("A_2")]
        self.assertEqual(self.verify(data=self.manifest(*both))[0], 2)
        self.assertIn("episode_id", self.error)
        self.assertEqual(self.verify(data=self.manifest(self.data("B")))[0], 2)
        self.assertEqual(self.training.calls, [])
        both[1]["episode_id"] = "ep"
        self.assertEqual(self.verify(data=self.manifest(*both))[0], 0, self.error)
        self.assertEqual({Path(config.train_dir).parent.name for _, config, _ in self.training.calls}, {"A_2"})

    def test_a_single_station_skips_the_others(self) -> None:
        self.episode("mine", 0.02)
        self.episode("other", 0.02, station_id="s2")
        self.assertEqual(self.verify()[1]["skipped"], {"other_station": 1})
        self.assertEqual(set(self.verdicts()), {"mine"})

    def test_usage_errors(self) -> None:
        self.episode("ep", 0.02)
        for arguments in (("--l3-overrides", '{"train": {"lr": 1}}'), ("--l3-overrides", "{"), ("--workers", "0"), ("--manifest", "x")):
            with self.subTest(arguments):
                self.assertEqual(self.verify(*arguments)[0], 2)
        self.assertEqual(self.verify(data=("--station-id", "s1"))[0], 2)
        self.assertEqual(self.verify("--out", str(self.trace))[0], 2)
        self.episode("../escape", 0.02, artifact=False)
        self.assertEqual(self.verify()[0], 2)
        self.assertEqual(self.training.calls, [])


class TestResume(FilterCase):
    def test_finished_episodes_and_baselines_are_kept(self) -> None:
        self.episode("one", 0.02)
        self.episode("none", 0.0, best="exp_0", l2=None)
        self.verify()
        self.training.calls.clear()
        _, totals = self.verify()
        self.assertEqual((self.training.calls, totals["skipped"]), ([], {"already_verified": 2}))
        self.assertEqual(totals["verdicts"], {"confirmed": 1, "neutral": 1})
        self.episode("two", 0.02)
        self.verify("--workers", "2", "--gpus", "0,1")
        self.assertEqual(self.training.names(), ["exp_2"])  # the L3 baseline comes from the cache

    def test_changes_and_failures_are_run_again(self) -> None:
        self.episode("ep", 0.02)
        self.training.score = lambda exp_id, quality, config: None if exp_id == "exp_2" else quality
        self.verify()
        self.assertEqual(self.verdicts(), {"ep": "failed"})
        self.training.score = lambda exp_id, quality, config: quality
        self.verify()
        self.assertEqual(self.verdicts(), {"ep": "confirmed"})
        shutil.rmtree(self.runs / "ep")
        self.trace.unlink()
        self.episode("ep", -0.02)
        self.verify()
        self.assertEqual(self.verdicts(), {"ep": "proxy_overfit"})


class TestExport(FilterCase):
    def setUp(self) -> None:
        super().setUp()
        env = SolarEvoEnv(make_context(self.root / "ws"), metadata={"episode_id": "x", "station_id": "s1", "base_model": "m6"})
        env.reset()
        env.step({"role": "assistant", "content": "", "tool_calls": [score_baseline()]})
        real = env.episode_record()
        gain = [{**real["segments"][0], "exp_id": "exp_2", "delta_gain": 0.03}]
        for name, quality in (("good", 0.02), ("overfit", -0.02), ("late", 0.02)):
            self.episode(name, quality, **{**real, "episode_id": name, "best_exp_id": "exp_2", "segments": gain})
        lines = self.trace.read_text().splitlines()
        self.trace.write_text("\n".join(lines[:2]) + "\n")
        self.assertEqual(self.verify()[0], 0, self.error)
        self.trace.write_text("\n".join(lines) + "\n")  # "late" has no verdict

    def export(self, *arguments: str) -> Tuple[int, List[str]]:
        output = self.root / "sft.jsonl"
        code, _ = self.cli("export-sft", str(self.trace), str(output), *arguments)
        return code, [json.loads(line)["metadata"]["episode_id"] for line in output.read_text().splitlines()] if output.exists() else []

    def test_only_allowed_verdicts_are_exported(self) -> None:
        verdicts = ("--l3-verdicts", str(self.out))
        with self.assertLogs("solarevo", "WARNING") as logs:
            self.assertEqual(self.export(*verdicts), (0, ["good"]))
        self.assertIn("1 episodes by their L3 verdict and 1 without", logs.output[0])
        self.assertEqual(self.export(*verdicts, "--allowed-verdicts", "confirmed, proxy_overfit"), (0, ["good", "overfit"]))
        self.assertEqual(self.export(*verdicts, "--allowed-verdicts", "failed"), (0, []))

    def test_without_verdicts_nothing_changes(self) -> None:
        self.assertEqual(self.export(), (0, ["good", "overfit", "late"]))
        convert_trace_file(self.trace, self.root / "direct.jsonl")
        self.assertEqual((self.root / "direct.jsonl").read_bytes(), (self.root / "sft.jsonl").read_bytes())

    def test_idle_episodes(self) -> None:
        records = [{**json.loads(line), "n_l2_runs": 0} for line in self.trace.read_text().splitlines()[:1]]
        self.trace.write_text(json.dumps(records[0]) + "\n")
        with self.assertLogs("solarevo", "WARNING") as logs:
            self.assertEqual(self.export(), (0, []))
        self.assertIn("1 idle segments", logs.output[0])
        self.assertEqual(self.export("--no-drop-idle"), (0, ["good"]))

    def test_usage_errors(self) -> None:
        for arguments in (("--allowed-verdicts", "confirmed"), ("--l3-verdicts", "/nowhere"),
                          ("--l3-verdicts", str(self.out), "--allowed-verdicts", "confirmd")):
            with self.subTest(arguments):
                self.assertEqual(self.export(*arguments), (2, []))
        before = self.out.read_bytes()
        self.assertEqual(self.cli("export-sft", str(self.trace), str(self.out), "--l3-verdicts", str(self.out))[0], 2)
        self.assertEqual(self.out.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
