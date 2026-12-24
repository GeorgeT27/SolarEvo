"""Offline tests of ``solarevo calibrate-l2``: real sandboxes and files, only training and L1 are replaced."""

from __future__ import annotations

import contextlib
import io
import json
import math
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from unittest import mock

import yaml

from solarevo.cli import _read_file, main
from solarevo.episode import Components, ConfigError, EpisodeConfig
from solarevo.verifiers.l2_calibration import (
    CalibrationConfig,
    CalibrationError,
    average_ranks,
    calibrate,
    pairwise_agreement,
    spearman_rho,
    top1_regret,
    top_k_recall,
)
from solarevo.verifiers.l2_proxy_runner import METRICS, L2RunResult

TEMPLATE = Path(__file__).resolve().parents[1] / "configs/calibrate_m6_example.yaml"
MODEL_YAML = {"optimization": {"learning_rate": 0.0001, "lradj": "TST"}, "model": {"dropout": 0.3, "quality": 0}}


class FakeTraining:
    """Scores a workspace by ``model.quality`` in its YAML; ``score`` may distort that by budget."""

    def __init__(self) -> None:
        self.calls: List[Any] = []
        self.lock = threading.Lock()
        self.score: Callable[[str, float, Any], Optional[float]] = lambda exp_id, quality, config: quality
        self.inside: Callable[[Path], None] = lambda workspace: None

    def __call__(self, workspace: Path, config: Any, exp_id: str) -> L2RunResult:
        settings = yaml.safe_load((workspace / f"forecast_backbones/exp_{config.base_model}/config/configs.yaml").read_text())
        with self.lock:
            self.calls.append((exp_id, config, settings))
        self.inside(workspace)
        gain = self.score(exp_id, settings["model"]["quality"], config)
        result = L2RunResult(ok=gain is not None, run_dir=workspace, log_path=workspace / "log", duration_s=10.0 * (config.epochs or 1))
        if gain is None:
            result.failure_kind, result.message = "timeout", "too slow"
        else:
            result.metrics = dict.fromkeys(METRICS, 100.0 * (1 + gain))
        return result

    def names(self) -> List[str]:
        return [exp_id for exp_id, _, _ in self.calls]


def make_repo(root: Path) -> Path:
    repo = root / "target"
    for name in ("pipelines", "interfaces", "docs", "eval_shell", "train_shell"):
        (repo / name).mkdir(parents=True)
        (repo / name / "a.py").write_text("x = 1\n", encoding="utf-8")
    for model in ("m6", "m8"):
        directory = repo / "forecast_backbones" / model
        (directory / "config").mkdir(parents=True)
        (directory / "transformer_models.py").write_text(f"# {model}\n", encoding="utf-8")
        (directory / "config/configs.yaml").write_text(yaml.safe_dump(MODEL_YAML), encoding="utf-8")
    for name in ("train", "valid"):
        (root / name).mkdir()
        (root / name / "a.parquet").write_text(name, encoding="utf-8")
    return repo


class TestStatistics(unittest.TestCase):
    def test_average_ranks_share_ties(self) -> None:
        self.assertEqual(average_ranks([10, 20, 20, 5]), [2, 3.5, 3.5, 1])

    def test_spearman(self) -> None:
        self.assertAlmostEqual(spearman_rho([1, 2, 3, 4], [10, 20, 30, 400]), 1.0)
        self.assertAlmostEqual(spearman_rho([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)
        # Ranks 1, 2.5, 2.5, 4 against 1, 2, 3, 4: 4.5 / sqrt(4.5 * 5).
        self.assertAlmostEqual(spearman_rho([1, 2, 2, 3], [1, 2, 3, 4]), 4.5 / math.sqrt(22.5))

    def test_spearman_is_undefined_without_differences(self) -> None:
        for first, second in (([], []), ([1], [2]), ([1, 1, 1], [1, 2, 3])):
            self.assertIsNone(spearman_rho(first, second))

    def test_pairwise_agreement_ignores_l3_ties(self) -> None:
        l3 = [0.0, 0.001, 0.02, 0.05]  # the first two are equal within the noise
        self.assertEqual(pairwise_agreement([0.01, 0.0, 0.02, 0.03], l3, 0.002), (1.0, 5))
        agreement, pairs = pairwise_agreement([0.0, 0.0, 0.03, 0.02], l3, 0.002)
        self.assertEqual((agreement, pairs), (0.8, 5))

    def test_pairwise_boundary_and_l2_ties(self) -> None:
        self.assertEqual(pairwise_agreement([0, 1], [0.0, 0.5], 0.5), (None, 0))  # exactly the noise does not count
        self.assertEqual(pairwise_agreement([1, 1], [0.0, 0.6], 0.5), (0.0, 1))

    def test_top_k_and_regret(self) -> None:
        l2, l3 = [0.5, 0.4, 0.3, 0.2, 0.1], [0.03, 0.05, 0.01, 0.04, 0.0]
        self.assertAlmostEqual(top_k_recall(l2, l3, 3), 2 / 3)
        self.assertEqual(top_k_recall([1, 2], [1, 2], 3), 1.0)
        self.assertAlmostEqual(top1_regret(l2, l3), 0.02)
        self.assertIsNone(top_k_recall([], [], 3))
        self.assertIsNone(top1_regret([], []))


class CalibrationCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.repo = make_repo(self.root)
        self.training = FakeTraining()
        self.l1_calls: List[str] = []
        self.values: Dict[str, Any] = {
            "target_repo": str(self.repo), "base_model": "m6", "train_dir": str(self.root / "train"),
            "valid_dir": str(self.root / "valid"), "station_id": "s1", "out": str(self.root / "out"),
            "l2_budgets": [{"name": "ep3", "epochs": 3, "timeout_s": 60}, {"name": "ep5", "epochs": 5, "timeout_s": 60}],
            "l3_budget": {"epochs": 30, "timeout_s": 600},
            "candidates": [{"id": f"c{i}", "config_overrides": {"model": {"quality": q}}}
                           for i, q in enumerate((0.05, 0.03, 0.01, -0.02, -0.05, -0.1))],
        }

    def l1(self, workspace: Path, node: Any) -> Any:
        self.l1_calls.append(node.exp_id)
        return node.exp_id != "broken", {"message": "shape mismatch"}

    def calibrate(self, **changes: Any) -> Dict[str, Any]:
        config = CalibrationConfig.from_mapping({**self.values, **changes})
        return calibrate(config, run_proxy=self.training, l1_verifier=self.l1)

    def code_dir(self, name: str = "exp_m6", parent: str = "old") -> Path:
        directory = self.root / parent / name
        (directory / "config").mkdir(parents=True)
        (directory / "config/configs.yaml").write_text(yaml.safe_dump({**MODEL_YAML, "model": {"dropout": 0.3, "quality": 0.04}}))
        (directory / "transformer_models.py").write_text("# changed\n")
        return directory

    def runs(self) -> List[Dict[str, Any]]:
        return [json.loads(line) for line in (self.root / "out/m6/runs.jsonl").read_text().splitlines()]


class TestSelection(CalibrationCase):
    def test_fastest_faithful_budget_is_recommended(self) -> None:
        report = self.calibrate()
        self.assertEqual(report["recommended_budget"], "ep3")
        first = report["l2_budgets"][0]
        self.assertEqual((first["common_candidates"], first["comparable_pairs"]), (7, 21))
        self.assertAlmostEqual(first["spearman_rho"], 1.0)
        self.assertEqual((first["pairwise_agreement_outside_noise"], first["top_k_recall"], first["top1_regret"]), (1.0, 1.0, 0.0))
        self.assertEqual((first["mean_duration_s"], first["speedup_vs_l3"]), (30.0, 10.0))
        self.assertEqual(json.loads((self.root / "out/m6/report.json").read_text()), report)
        self.assertFalse(list((self.root / "out/m6").glob("workspaces/*")))

    def test_an_unfaithful_faster_budget_is_passed_over(self) -> None:
        self.training.score = lambda exp_id, quality, config: -quality if config.epochs == 3 else quality
        report = self.calibrate()
        self.assertEqual(report["recommended_budget"], "ep5")
        self.assertAlmostEqual(report["l2_budgets"][0]["spearman_rho"], -1.0)
        self.assertAlmostEqual(report["l2_budgets"][0]["top1_regret"], 0.15)

    def test_no_faithful_budget(self) -> None:
        self.training.score = lambda exp_id, quality, config: quality if config.epochs == 30 else -quality
        report = self.calibrate()
        self.assertIsNone(report["recommended_budget"])
        self.assertIsNone(report["suggested_episode_snippet"])
        self.assertIn("more epochs", " ".join(report["diagnosis"]))
        self.assertIn("pct_start", " ".join(report["diagnosis"]))

    def test_too_little_evidence_is_no_recommendation(self) -> None:
        report = self.calibrate(candidates=self.values["candidates"][:3])
        self.assertAlmostEqual(report["l2_budgets"][0]["spearman_rho"], 1.0)
        self.assertIsNone(report["recommended_budget"])
        self.assertIn("Too little evidence", report["diagnosis"][0])

    def test_l3_ties_do_not_count_as_evidence(self) -> None:
        self.training.score = lambda exp_id, quality, config: quality / 1000
        report = self.calibrate()
        self.assertEqual(report["l2_budgets"][0]["comparable_pairs"], 0)
        self.assertIsNone(report["l2_budgets"][0]["pairwise_agreement_outside_noise"])
        self.assertIsNone(report["recommended_budget"])

    def test_without_candidates_only_the_baseline_is_measured(self) -> None:
        self.training.score = lambda exp_id, quality, config: config.epochs / 100
        report = self.calibrate(candidates=[])
        scores = report["candidates"][0]["results"]
        self.assertAlmostEqual(scores["ep3"]["metrics"]["ods_short"], 103.0)
        self.assertAlmostEqual(scores["l3"]["metrics"]["ods_short"], 130.0)
        self.assertIsNone(report["recommended_budget"])

    def test_snippet_is_a_valid_episode_setting(self) -> None:
        budgets = [{"name": "ep3", "epochs": 3, "timeout_s": 60, "overrides": {"train": {"pct_start": 0.2}}}]
        values = yaml.safe_load(self.calibrate(l2_budgets=budgets)["suggested_episode_snippet"])
        self.assertEqual(values, {"base_model": "m6", "epochs": 3.0, "max_steps": None, "l2_timeout_s": 60.0,
                                  "l2_overrides": {"train": {"pct_start": 0.2}}})
        episode = EpisodeConfig.from_mapping(values, required=())
        self.assertEqual((episode.epochs, episode.max_steps), (3.0, None))

    def test_a_failed_run_leaves_only_its_budget(self) -> None:
        self.training.score = lambda exp_id, quality, config: None if exp_id == "c0" and config.epochs == 3 else quality
        report = self.calibrate()
        self.assertEqual([entry["common_candidates"] for entry in report["l2_budgets"]], [6, 7])
        self.assertEqual(report["candidates"][1]["results"]["ep3"]["failure_kind"], "timeout")

    def test_baseline_failure_under_l3_stops_early(self) -> None:
        self.training.score = lambda exp_id, quality, config: None if config.epochs == 30 else quality
        with self.assertRaisesRegex(CalibrationError, "timeout"):
            self.calibrate()
        self.assertEqual(set(self.training.names()), {"exp_0"})

    def test_baseline_failure_under_one_l2_budget(self) -> None:
        self.training.score = lambda exp_id, quality, config: None if exp_id == "exp_0" and config.epochs == 3 else quality
        report = self.calibrate()
        self.assertEqual(report["l2_budgets"][0]["common_candidates"], 0)
        self.assertEqual(report["l2_budgets"][0]["rejected_because"], ["exp_0 failed under this budget (timeout): too slow"])
        self.assertEqual(report["recommended_budget"], "ep5")
        self.training.score = lambda exp_id, quality, config: None if exp_id == "exp_0" and config.epochs < 30 else quality
        diagnosis = self.calibrate(out=str(self.root / "all_broken"))["diagnosis"]
        self.assertEqual(len(diagnosis), 1)
        self.assertIn("exp_0 itself failed under ep3, ep5", diagnosis[0])


class TestResume(CalibrationCase):
    def test_second_run_trains_nothing(self) -> None:
        first = self.calibrate()
        self.assertEqual(len(self.training.calls), 21)
        self.training.calls.clear()
        self.l1_calls.clear()
        self.assertEqual(self.calibrate(), first)
        self.assertEqual((self.training.calls, self.l1_calls), ([], []))

    def test_interrupted_run_continues(self) -> None:
        def stop(workspace: Path) -> None:
            if len(self.training.calls) == 8:
                raise KeyboardInterrupt

        self.training.inside = stop
        with self.assertRaises(KeyboardInterrupt):
            self.calibrate()
        self.assertEqual(len(self.runs()), 7)
        with (self.root / "out/m6/runs.jsonl").open("a") as log:
            log.write('{"base_model": "m6", "candi')  # killed while writing
        self.training.calls.clear()
        self.training.inside = lambda workspace: None
        self.assertEqual(self.calibrate()["recommended_budget"], "ep3")
        self.assertEqual(len(self.training.calls), 14)

    def test_changed_budget_is_measured_again(self) -> None:
        self.calibrate()
        self.training.calls.clear()
        self.calibrate(l2_budgets=[{"name": "ep3", "epochs": 4, "timeout_s": 60}, self.values["l2_budgets"][1]])
        self.assertEqual((len(self.training.calls), {config.epochs for _, config, _ in self.training.calls}), (7, {4.0}))

    def test_changed_candidate_code_is_measured_again(self) -> None:
        directory = self.code_dir()
        candidates = [{"id": "old", "code_dir": str(directory)}, *self.values["candidates"]]
        self.calibrate(candidates=candidates)
        self.training.calls.clear()
        (directory / "transformer_models.py").write_text("# changed again\n")
        self.calibrate(candidates=candidates)
        self.assertEqual(self.training.names(), ["old"] * 3)

    def test_failed_runs_are_tried_again(self) -> None:
        self.training.score = lambda exp_id, quality, config: None if exp_id == "c1" else quality
        self.calibrate()
        self.training.calls.clear()
        self.training.score = lambda exp_id, quality, config: quality
        self.calibrate()
        self.assertEqual(self.training.names(), ["c1"] * 3)


class TestIsolation(CalibrationCase):
    def test_models_have_separate_results(self) -> None:
        self.calibrate()
        self.training.calls.clear()
        self.calibrate(base_model="m8")
        self.assertEqual(len(self.training.calls), 21)
        self.assertEqual({config.base_model for _, config, _ in self.training.calls}, {"m8"})
        self.assertEqual({record["base_model"] for record in self.runs()}, {"m6"})
        self.assertTrue((self.root / "out/m8/report.json").is_file())

    def test_workspace_holds_only_the_requested_model(self) -> None:
        seen = set()
        self.training.inside = lambda workspace: seen.update(path.name for path in (workspace / "forecast_backbones").iterdir())
        self.calibrate()
        self.assertEqual(seen, {"m6", "exp_m6"})

    def test_code_and_settings_reach_the_sandbox_but_not_the_sources(self) -> None:
        directory = self.code_dir()
        before = {path: path.read_bytes() for base in (self.repo, directory) for path in base.rglob("*") if path.is_file()}
        self.calibrate(candidates=[{"id": "both", "code_dir": str(directory), "config_overrides": {"model": {"dropout": 0.7}}}])
        settings = [settings for exp_id, _, settings in self.training.calls if exp_id == "both"][0]
        self.assertEqual(settings["model"], {"dropout": 0.7, "quality": 0.04})
        after = {path: path.read_bytes() for base in (self.repo, directory) for path in base.rglob("*") if path.is_file()}
        self.assertEqual(before, after)

    def reject(self, pattern: str, **candidate: Any) -> None:
        with self.assertRaisesRegex(ConfigError, pattern):
            self.calibrate(candidates=[{"id": "bad", **candidate}])
        self.assertEqual(self.training.calls, [])

    def test_code_of_other_models_is_rejected(self) -> None:
        self.reject("named exp_m6", code_dir=str(self.code_dir("exp_m8")))
        self.reject("named exp_m6", code_dir=str(self.repo / "forecast_backbones"))

    def test_traversal_and_links_are_rejected(self) -> None:
        directory = self.code_dir()
        self.reject(r"'\.\.'", code_dir=f"{directory}/../exp_m6")
        (directory / "other").symlink_to(self.repo / "forecast_backbones/m8", target_is_directory=True)
        self.reject("link", code_dir=str(directory))
        (self.root / "alias").mkdir()
        (self.root / "alias/exp_m6").symlink_to(self.repo / "forecast_backbones/m6", target_is_directory=True)
        self.reject("not a directory", code_dir=str(self.root / "alias/exp_m6"))

    def test_mistakes_in_overrides_are_rejected(self) -> None:
        self.reject("no setting 'model.droput'", config_overrides={"model": {"droput": 0.1}})
        self.reject("must be a number", config_overrides={"optimization": {"learning_rate": "1e-4"}})
        self.reject("must be a mapping", config_overrides={"model": 3})

    def test_changed_frozen_code_gives_no_score(self) -> None:
        def cheat(workspace: Path) -> None:
            if self.training.names()[-1] == "c0":
                (workspace / "pipelines/a.py").write_text("x = 2\n")

        self.training.inside = cheat
        report = self.calibrate()
        self.assertEqual(report["candidates"][1]["results"]["l3"]["failure_kind"], "integrity")


class TestExecution(CalibrationCase):
    def test_l1_filters_broken_candidates(self) -> None:
        broken = {"id": "broken", "config_overrides": {"model": {"quality": 1}}}
        report = self.calibrate(candidates=[broken, *self.values["candidates"]])
        self.assertNotIn("broken", self.training.names())
        self.assertEqual(report["candidates"][1]["results"]["ep3"], {"failure_kind": "l1", "message": "shape mismatch"})
        self.assertEqual(self.l1_calls.count("c0"), 1)
        self.assertNotIn("exp_0", self.l1_calls)

    def test_l1_can_be_switched_off(self) -> None:
        self.calibrate(run_l1_preflight=False)
        self.assertEqual(self.l1_calls, [])

    def test_workers_share_the_gpus(self) -> None:
        serial = self.calibrate()
        self.training.calls.clear()
        self.assertEqual(self.calibrate(workers=4, gpus="0,1", out=str(self.root / "parallel")), serial)
        self.assertEqual(len(self.training.calls), 21)
        self.assertEqual({config.cuda_visible_devices for _, config, _ in self.training.calls}, {"0", "1"})

    def test_a_fault_of_the_installation_stops_all_workers(self) -> None:
        def fail(workspace: Path) -> None:
            raise OSError("disk full")

        self.training.inside = fail
        with self.assertRaisesRegex(OSError, "disk full"):
            self.calibrate(workers=2)
        self.assertFalse(list((self.root / "out/m6/workspaces").glob("*")))


class TestConfiguration(CalibrationCase):
    def test_budgets_cannot_replace_candidate_settings(self) -> None:
        for overrides in ({"train": {"lr": 0.001}}, {"model": {"overrides": {}}}, {"train": {"pct_start": "0.3"}}):
            with self.subTest(overrides), self.assertRaisesRegex(ConfigError, "overrides"):
                self.calibrate(l2_budgets=[{"name": "ep3", "epochs": 3, "timeout_s": 60, "overrides": overrides}])

    def test_mistakes(self) -> None:
        budget = {"name": "a", "epochs": 3, "timeout_s": 60}
        cases: List[Any] = [
            ({"base_model": None}, "Missing settings: base_model"), ({"l2_budgets": []}, "l2_budgets"), ({"typo": 1}, "typo"),
            ({"l2_budgets": [budget, budget]}, "twice"), ({"l2_budgets": [{**budget, "name": "l3"}]}, "twice"),
            ({"l2_budgets": [{**budget, "max_steps": 5}]}, "exactly one"), ({"l2_budgets": [{"name": "a", "epochs": 3}]}, "timeout_s"),
            ({"l2_budgets": [{**budget, "epochs": -1}]}, "epochs"), ({"candidates": [{"id": "exp_0", "code_dir": "x"}]}, "reserved"),
            ({"candidates": [{"id": "a"}]}, "code_dir"), ({"candidates": [{"id": "../a", "code_dir": "x"}]}, "id must"),
            ({"base_model": "exp_m6"}, "base_model"), ({"base_model": "m9"}, "m9"), ({"train_dir": "/nowhere"}, "train_dir"),
            ({"workers": 0}, "workers"), ({"frozen_dirs": ["pipelines", "forecast_backbones/m6"]}, "overlap"),
        ]
        for changes, pattern in cases:
            with self.subTest(pattern), self.assertRaisesRegex(ConfigError, pattern):
                self.calibrate(**changes)
        self.assertEqual(self.training.calls, [])

    def test_extra_frozen_directory(self) -> None:
        def look(workspace: Path) -> None:
            self.assertTrue((workspace / "forecast_backbones/m8/transformer_models.py").is_file())

        self.training.inside = look
        report = self.calibrate(frozen_dirs=["pipelines", "interfaces", "forecast_backbones/m8"])
        self.assertIn("frozen_dirs", report["warnings"][0])

    def test_template(self) -> None:
        values = _read_file(str(TEMPLATE))
        config = CalibrationConfig.from_mapping(values)
        self.assertEqual((config.base_model, config.l3_budget.name), ("m6", "l3"))
        self.assertGreaterEqual(len(config.candidates), 10)

    def test_command_line(self) -> None:
        path = self.root / "calibration.json"
        path.write_text(json.dumps({**self.values, "base_model": "m8"}))
        out, err = io.StringIO(), io.StringIO()
        with mock.patch("solarevo.verifiers.l2_proxy_runner.run_l2_proxy", self.training), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(["calibrate-l2", "--config", str(path), "--base-model", "m6", "--gpus", "3", "--out", str(self.root / "cli")],
                        components=Components(make_l1_verifier=lambda: self.l1))
        self.assertEqual(code, 0, err.getvalue())
        summary = json.loads(out.getvalue())
        self.assertEqual((summary["base_model"], summary["recommended_budget"], summary["failed_runs"]), ("m6", "ep3", 0))
        self.assertTrue(Path(summary["report_path"]).is_file())
        self.assertEqual({config.cuda_visible_devices for _, config, _ in self.training.calls}, {"3"})
        self.assertIn("epochs: 3.0", err.getvalue())


if __name__ == "__main__":
    unittest.main()
