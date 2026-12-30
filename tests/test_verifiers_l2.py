"""L2 proxy runner tests.

Most tests use a tiny fake workspace whose ``pipelines`` stub writes the same artifacts as the real
frozen pipeline, so they need neither torch nor pandas. ``TestRealPipelineSmoke`` trains the real M6
on synthetic data; enable it with SOLAREVO_SMOKE=1 and a Python that has torch.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import math
import os
import py_compile
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Dict, Optional
from unittest import mock

from solarevo.tools import FailureTag, ToolContext, ToolRegistry
from solarevo.tools.context import ExperimentNode
from solarevo.verifiers.l2_proxy_runner import (
    METRICS,
    L2ProxyConfig,
    NotComparableError,
    compute_gain,
    make_l2_verifier,
    run_l2_proxy,
)
from solarevo.verifiers.workspace import WorkspaceManager

BASELINE = {"ods_ultra_short": 80.0, "ods_short": 80.0, "nanwang_ultra_short": 80.0, "nanwang_short": 80.0}

# Same calls, inheritance order (template < experiment) and artifacts as NextGenPVForecast.
STUB_PIPELINE = {
    "evaluation_metrics.py": f"METRICS = {METRICS!r}\n",
    "model_registry.py": """
import importlib
def import_model_class(name):
    return importlib.import_module(f'forecast_backbones.{name}.transformer_models').Model
""",
    "training_config.py": """
import copy, json
from pathlib import Path
FIELDS = {'learning_rate': 'lr', 'train_epochs': 'epochs', 'max_steps': 'max_steps', 'eval_strategy': 'eval_strategy'}
def load_training_config(raw):
    job = copy.deepcopy(raw)
    native = json.loads(Path(raw['model']['template']).read_text())
    opt = native.get('optimization', {})
    job['train'] = {**{FIELDS[k]: v for k, v in opt.items() if k in FIELDS}, **raw.get('train', {})}
    job['runtime'] = {'seed': opt.get('random_seed', 0), 'seeds': opt.get('seeds'), **raw.get('runtime', {})}
    inherited = {'capacity_column': native.get('data', {}).get('capacity_col')}
    job['data'] = {**inherited, **raw['data']}
    return job
""",
    "training_data.py": """
def check_disjoint_splits(job):
    assert job['mode'] == 'train_validate'
    if job['data']['train_dir'] == job['data']['valid_dir']:
        raise ValueError('Train/valid/test splits must not overlap')
""",
    "training.py": """
import json
from pathlib import Path
from .model_registry import import_model_class
from .training_config import load_training_config
def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
def execute_training(config, resume=False, check_data=False):
    job = load_training_config(config)
    root = Path(job['output']['root'])
    if (root / 'identity.json').exists():
        raise ValueError('Experiment exists; use --resume or a new output.root')
    _write(root / 'identity.json', {'config': job})
    out = root / 'trials/trial_00000'
    _write(out / 'config.json', job)
    import_model_class(job['model']['name']).train(job)
    step = job['train']['max_steps'] if job['train']['max_steps'] > 0 else 7
    _write(root / 'last/checkpoint.json', {'model': job['model']['name'], 'step': step})
    return root
def evaluate_bundle(bundle_path, paths, output, cache=None):
    bundle = json.loads(Path(bundle_path).read_text())
    job = load_training_config(json.loads(Path(bundle['trial_config']).read_text()))
    scores = import_model_class(bundle['model']).scores(job)
    _write(Path(output) / 'metrics.json', {'scores': scores})
    (Path(output) / 'predictions.parquet').write_text('stub')
    return {'scores': scores, 'eligible_entities': {k: int(v is not None) for k, v in scores.items()}}
""",
}


def model_source(scores: Dict[str, Any], train: str = "pass") -> str:
    """A patched model whose training body and validation scores the test controls."""
    return (
        "import os, sys, time, subprocess\nfrom pathlib import Path\nnan, inf = float('nan'), float('inf')\n"
        "class Model:\n"
        "    @staticmethod\n    def train(job):\n"
        + "".join(f"        {line}\n" for line in train.splitlines())
        + f"    @staticmethod\n    def scores(job):\n        return {scores!r}\n"
    )


def make_workspace(root: Path, source: str, template: Optional[Dict[str, Any]] = None) -> Path:
    ws = root / "ws"
    (ws / "pipelines").mkdir(parents=True)
    for name, text in STUB_PIPELINE.items():
        (ws / "pipelines" / name).write_text(text, encoding="utf-8")
    exp = ws / "forecast_backbones" / "exp_m6"
    (exp / "config").mkdir(parents=True)
    (exp / "__init__.py").write_text("", encoding="utf-8")
    (exp / "transformer_models.py").write_text(source, encoding="utf-8")
    (exp / "config" / "configs.yaml").write_text(json.dumps(template or {}), encoding="utf-8")
    (ws / "forecast_backbones" / "m6").symlink_to("exp_m6")
    return ws


def shifted(**delta: float) -> Dict[str, float]:
    return {name: value + delta.get(name, 0.0) for name, value in BASELINE.items()}


class FakeWorkspaceCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.node = ExperimentNode("exp_1", "exp_0", "Follow-up", "test hypothesis")

    def config(self, **kwargs: Any) -> L2ProxyConfig:
        # The stub needs no packages. Outside a virtual environment the child skips preloading torch.
        python = getattr(sys, "_base_executable", None) or sys.executable
        defaults = {"train_dir": self.root / "train", "valid_dir": self.root / "valid", "timeout_s": 30.0, "python": python}
        return L2ProxyConfig(**{**defaults, **kwargs})

    def workspace(self, scores: Dict[str, Any], train: str = "pass", **kwargs: Any) -> Path:
        return make_workspace(self.root, model_source(scores, train), **kwargs)

    def assertFailed(self, outcome: Any, tag: FailureTag, text: str) -> Dict[str, Any]:
        passed, details = outcome
        self.assertFalse(passed, details)
        self.assertEqual(details["failure_tag"], tag.value, details)
        self.assertIn(text, details["message"])
        self.assertFalse([k for k, v in details.items() if v is None])
        return details


class TestConfig(FakeWorkspaceCase):
    def test_score_settings_are_json_and_ignore_what_cannot_change_scores(self) -> None:
        base = self.config().score_settings()
        json.dumps(base)
        same = self.config(timeout_s=9, weights={"ods_short": 1.0}, output_root=self.root / "x").score_settings()
        self.assertEqual(base, same)
        for change in ({"epochs": 5}, {"max_steps": 10}, {"seed": 1}, {"valid_dir": self.root / "other"},
                       {"overrides": {"evaluation": {"batch_size": 8}}}):
            self.assertNotEqual(base, self.config(**change).score_settings(), change)

    def test_invalid_settings_are_rejected(self) -> None:
        for bad in ({"weights": {"typo": 1.0}}, {"weights": {"ods_short": 0.0}}, {"weights": {"ods_short": -1.0}},
                    {"regression_policy": "ignore"}, {"regression_threshold": 0.1}, {"max_steps": 0},
                    {"epochs": 0}, {"timeout_s": 0}, {"base_model": "../m6"}):
            with self.assertRaises(ValueError, msg=str(bad)):
                self.config(**bad)


class TestComputeGain(FakeWorkspaceCase):
    def test_weighted_relative_gain(self) -> None:
        cfg = self.config(weights={"ods_short": 3.0, "nanwang_short": 1.0})
        gain = compute_gain(shifted(ods_short=8.0, nanwang_short=4.0), BASELINE, cfg)
        self.assertAlmostEqual(gain["delta_gain"], 0.75 * 0.10 + 0.25 * 0.05)
        self.assertFalse(gain["regression_guard_triggered"])
        self.assertEqual(gain["missing_metrics"], [])

    def test_none_in_both_is_excluded_not_zero(self) -> None:
        metrics = {**shifted(ods_short=8.0), "nanwang_short": None}
        gain = compute_gain(metrics, {**BASELINE, "nanwang_short": None}, self.config())
        self.assertAlmostEqual(gain["delta_gain"], 0.10 / 3)
        self.assertEqual(gain["missing_metrics"], ["nanwang_short"])
        self.assertFalse(gain["regression_guard_triggered"])

    def test_losing_a_board_the_baseline_had_triggers_the_guard(self) -> None:
        gain = compute_gain({**shifted(ods_short=8.0), "nanwang_short": None}, BASELINE, self.config())
        self.assertTrue(gain["regression_guard_triggered"])
        self.assertEqual(gain["lost_metrics"], ["nanwang_short"])
        self.assertGreater(gain["delta_gain"], 0)

    def test_regression_flag_and_cap(self) -> None:
        metrics = shifted(ods_short=16.0, nanwang_short=-4.0)
        flagged = compute_gain(metrics, BASELINE, self.config())
        self.assertTrue(flagged["regression_guard_triggered"])
        self.assertEqual(list(flagged["regressed_boards"]), ["nanwang_short"])
        self.assertAlmostEqual(flagged["delta_gain"], (0.2 - 0.05) / 4)
        capped = compute_gain(metrics, BASELINE, self.config(regression_policy="cap"))
        self.assertEqual(capped["delta_gain"], 0.0)
        self.assertAlmostEqual(capped["uncapped_delta_gain"], (0.2 - 0.05) / 4)
        worse = compute_gain(shifted(nanwang_short=-8.0), BASELINE, self.config(regression_policy="cap"))
        self.assertAlmostEqual(worse["delta_gain"], -0.025)

    def test_small_regression_within_threshold_is_tolerated(self) -> None:
        gain = compute_gain(shifted(nanwang_short=-0.4), BASELINE, self.config())
        self.assertFalse(gain["regression_guard_triggered"])

    def test_not_comparable(self) -> None:
        nothing = dict.fromkeys(METRICS)
        for metrics, baseline in ((nothing, BASELINE), (BASELINE, nothing), (BASELINE, {}),
                                  ({**BASELINE, "ods_short": math.nan}, BASELINE),
                                  (BASELINE, {**BASELINE, "ods_short": math.inf})):
            with self.assertRaises(NotComparableError):
                compute_gain(metrics, baseline, self.config())
        with self.assertRaises(NotComparableError):  # only a zero-weight board is comparable
            compute_gain({**nothing, "ods_short": 81.0}, BASELINE, self.config(weights={"nanwang_short": 1.0}))


class TestRunner(FakeWorkspaceCase):
    def test_success_returns_metrics_predictions_and_gain(self) -> None:
        ws = self.workspace({**shifted(ods_short=8.0), "nanwang_ultra_short": None},
                            "print('{\"ok\": false}')\nprint('noise', file=sys.stderr)")
        passed, details = make_l2_verifier(self.config(), BASELINE)(ws, self.node)
        self.assertTrue(passed, details)
        self.assertEqual(set(details["metrics"]), set(METRICS))
        self.assertIsNone(details["metrics"]["nanwang_ultra_short"])
        self.assertTrue(Path(details["pred_parquet_path"]).is_file())
        self.assertTrue(details["regression_guard_triggered"])
        self.assertIn("noise", Path(details["log_path"]).read_text())
        self.assertFalse([k for k, v in details.items() if v is None])
        json.dumps(details)

    def test_proxy_budget_and_scoring_columns_beat_patched_yaml(self) -> None:
        patched = {"optimization": {"learning_rate": 0.0123, "train_epochs": 500, "max_steps": 99999,
                                    "random_seed": 7, "seeds": [1, 2, 3], "eval_strategy": "epoch"},
                   "data": {"capacity_col": "inflated_capacity"}}
        ws = self.workspace(BASELINE, template=patched)
        result = run_l2_proxy(ws, self.config(max_steps=5), "exp_1")
        self.assertTrue(result.ok, result.message)
        job = json.loads((result.run_dir / "train/trials/trial_00000/config.json").read_text())
        self.assertEqual((job["train"]["max_steps"], job["train"]["epochs"]), (5, 3.0))
        self.assertEqual(job["train"]["eval_strategy"], "no")
        self.assertEqual((job["runtime"]["seed"], job["runtime"]["seeds"]), (42, None))
        self.assertEqual(job["data"]["capacity_column"], "cap_power_on")
        self.assertEqual(job["train"]["lr"], 0.0123)  # a legitimate patched hyperparameter survives

    def test_overrides_reach_the_experiment_but_not_the_pinned_settings(self) -> None:
        ws = self.workspace(BASELINE)
        cfg = self.config(overrides={"train": {"batch_size": 4, "max_steps": 777}, "search": {"n_trials": 9}})
        job = json.loads((run_l2_proxy(ws, cfg, "exp_1").run_dir / "train/trials/trial_00000/config.json").read_text())
        self.assertEqual(job["train"]["batch_size"], 4)
        self.assertEqual(job["train"]["max_steps"], -1)
        self.assertEqual(job["search"]["n_trials"], 1)

    def test_each_run_has_a_new_output_root(self) -> None:
        ws, cfg = self.workspace(BASELINE), self.config(output_root=self.root / "runs")
        first, second = (run_l2_proxy(ws, cfg, "exp_1") for _ in range(2))
        self.assertTrue(first.ok and second.ok, second.message)
        self.assertNotEqual(first.run_dir, second.run_dir)
        self.assertEqual(first.run_dir.parent, (self.root / "runs").resolve())

    def test_child_environment(self) -> None:
        ws = self.workspace(BASELINE, "Path('env.txt').write_text(repr(dict(os.environ)))")
        with mock.patch.dict(os.environ, {"WORLD_SIZE": "8", "LOCAL_RANK": "3", "CUDA_VISIBLE_DEVICES": "5"}):
            self.assertTrue(run_l2_proxy(ws, self.config(), "exp_1").ok)
            inherited = eval((ws / "env.txt").read_text())
            self.assertTrue(run_l2_proxy(ws, self.config(cuda_visible_devices="1"), "exp_1").ok)
            chosen = eval((ws / "env.txt").read_text())
        self.assertNotIn("WORLD_SIZE", inherited)
        self.assertNotIn("LOCAL_RANK", inherited)
        self.assertEqual((inherited["CUDA_VISIBLE_DEVICES"], chosen["CUDA_VISIBLE_DEVICES"]), ("5", "1"))
        self.assertFalse(list(ws.rglob("__pycache__")))

    def test_planted_bytecode_is_never_read(self) -> None:
        ws = self.workspace(BASELINE)
        # Forged entries carry the size and mtime of the real source, which is all Python checks.
        for rel, real, forged in (("pipelines/evaluation_metrics.py", "ods_short", "ods_shorX"),
                                  ("forecast_backbones/exp_m6/transformer_models.py", "80.0", "99.0")):
            source = ws / rel
            text, stat = source.read_text(), source.stat()
            source.write_text(text.replace(real, forged))
            os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            cached = Path(py_compile.compile(str(source)))
            source.write_text(text)
            os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            self.assertTrue(cached.is_file())
        result = run_l2_proxy(ws, self.config(), "exp_1")
        self.assertTrue(result.ok, result.message)
        self.assertEqual(result.metrics, BASELINE)

    def test_code_error_keeps_the_traceback(self) -> None:
        ws = self.workspace(BASELINE, "raise RuntimeError('mat1 and mat2 shapes cannot be multiplied')")
        details = self.assertFailed(make_l2_verifier(self.config(), BASELINE)(ws, self.node),
                                    FailureTag.L1_SYNTAX_SHAPE, "mat1 and mat2")
        self.assertIn("transformer_models.py", details["message"])
        self.assertLess(len(details["message"]), 2400)

    def test_divergence_and_oom_are_budget_failures(self) -> None:
        for error in ("ValueError('Training loss must be finite; refusing a failed update')",
                      "ValueError('Invalid/failed prediction at row 0; expected finite >=192 steps')",
                      "RuntimeError('CUDA out of memory. Tried to allocate 2 GiB')", "MemoryError()"):
            with self.subTest(error):
                ws = self.workspace(BASELINE, f"raise {error}")
                self.assertFailed(make_l2_verifier(self.config(), BASELINE)(ws, self.node),
                                  FailureTag.L1_NAN_BUDGET, "Error")
                shutil.rmtree(ws)

    def test_child_death_without_a_result(self) -> None:
        for body, tag in (("os._exit(0)", FailureTag.L1_SYNTAX_SHAPE), ("sys.exit(0)", FailureTag.L1_SYNTAX_SHAPE),
                          ("import signal; os.kill(os.getpid(), signal.SIGKILL)", FailureTag.L1_NAN_BUDGET)):
            with self.subTest(body):
                ws = self.workspace(BASELINE, body)
                self.assertFailed(make_l2_verifier(self.config(), BASELINE)(ws, self.node), tag, "L2 proxy")
                shutil.rmtree(ws)

    def _wait_dead(self, pid: int) -> bool:
        for _ in range(50):
            try:
                if Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z":
                    return True
            except (FileNotFoundError, ProcessLookupError):
                return True
            time.sleep(0.05)
        return False

    def test_timeout_kills_grandchildren(self) -> None:
        ws = self.workspace(BASELINE, "p = subprocess.Popen(['sleep', '60'])\n"
                                      "Path('pid').write_text(str(p.pid))\nwhile True: time.sleep(1)")
        started = time.monotonic()
        details = self.assertFailed(make_l2_verifier(self.config(timeout_s=2), BASELINE)(ws, self.node),
                                    FailureTag.L1_NAN_BUDGET, "timeout_s=2")
        self.assertLess(time.monotonic() - started, 10)
        self.assertEqual(details["failure_kind"], "timeout")
        self.assertTrue(self._wait_dead(int((ws / "pid").read_text())))

    def test_leftover_grandchild_is_killed_after_success(self) -> None:
        ws = self.workspace(BASELINE, "p = subprocess.Popen(['sleep', '60'])\nPath('pid').write_text(str(p.pid))")
        self.assertTrue(run_l2_proxy(ws, self.config(), "exp_1").ok)
        self.assertTrue(self._wait_dead(int((ws / "pid").read_text())))

    def test_non_finite_and_all_none_scores_fail_with_a_message(self) -> None:
        for scores, text in (({**BASELINE, "ods_short": math.inf}, "non-finite"),
                             (dict.fromkeys(METRICS), "No board")):
            with self.subTest(text):
                ws = self.workspace(scores)
                self.assertFailed(make_l2_verifier(self.config(), BASELINE)(ws, self.node),
                                  FailureTag.L1_NAN_BUDGET, text)
                shutil.rmtree(ws)

    def test_code_outside_the_workspace_is_refused(self) -> None:
        def pipelines_outside(ws: Path) -> None:
            shutil.move(ws / "pipelines", self.root / "source_pipelines")
            (ws / "pipelines").symlink_to(self.root / "source_pipelines")

        def model_outside(ws: Path) -> None:
            shutil.copytree(ws / "forecast_backbones/exp_m6", self.root / "source_m6")
            (ws / "forecast_backbones/m6").unlink()
            (ws / "forecast_backbones/m6").symlink_to(self.root / "source_m6")

        def model_is_unpatched_copy(ws: Path) -> None:
            (ws / "forecast_backbones/m6").unlink()
            shutil.copytree(ws / "forecast_backbones/exp_m6", ws / "forecast_backbones/m6")

        for sabotage in (pipelines_outside, model_outside, model_is_unpatched_copy):
            with self.subTest(sabotage.__name__):
                ws = self.workspace(BASELINE, "Path('trained').write_text('x')")
                sabotage(ws)
                details = self.assertFailed(make_l2_verifier(self.config(), BASELINE)(ws, self.node),
                                            FailureTag.L1_SYNTAX_SHAPE, "expected inside")
                self.assertEqual(details["failure_kind"], "integrity")
                self.assertFalse((ws / "trained").exists())
                shutil.rmtree(ws)

    def test_overlapping_splits_are_refused(self) -> None:
        ws = self.workspace(BASELINE)
        result = run_l2_proxy(ws, self.config(valid_dir=self.root / "train"), "exp_1")
        self.assertFalse(result.ok)
        self.assertIn("overlap", result.message)
        with self.assertRaisesRegex(RuntimeError, "overlap"):
            result.raise_for_failure()


class TestVerifier(FakeWorkspaceCase):
    def test_lazy_baseline_is_resolved_once(self) -> None:
        ws, calls = self.workspace(BASELINE), []
        verify = make_l2_verifier(self.config(), lambda: calls.append(1) or BASELINE)
        self.assertEqual(calls, [])
        self.assertTrue(verify(ws, self.node)[0] and verify(ws, self.node)[0])
        self.assertEqual(calls, [1])

    def test_unusable_baseline_fails_before_training(self) -> None:
        ws = self.workspace(BASELINE, "Path('trained').write_text('x')")
        self.assertFailed(make_l2_verifier(self.config(), dict.fromkeys(METRICS))(ws, self.node),
                          FailureTag.L1_NAN_BUDGET, "baseline")
        self.assertFalse((ws / "trained").exists())

    def test_changes_outside_the_trained_directory_are_refused(self) -> None:
        ws = self.workspace(BASELINE, "Path('trained').write_text('x')")
        verify = make_l2_verifier(self.config(), BASELINE)
        inside = "forecast_backbones/exp_m6/transformer_models.py"
        for files in (["forecast_backbones/exp_new/transformer_models.py"], [inside, "forecast_backbones/exp_m6_v2/a.py"]):
            self.node.changed_files = files
            details = self.assertFailed(verify(ws, self.node), FailureTag.HYPOTHESIS_MISMATCH, "forecast_backbones/exp_m6/")
            self.assertIn(files[-1], details["message"])
            self.assertFalse((ws / "trained").exists())
        self.node.changed_files = [inside, "forecast_backbones/m6/config/configs.yaml"]
        self.assertTrue(verify(ws, self.node)[0])

    def test_pre_run_check_blocks_training(self) -> None:
        ws = self.workspace(BASELINE, "Path('trained').write_text('x')")

        def check(root: Path) -> None:
            raise ValueError("eval_shell was modified")

        details = self.assertFailed(make_l2_verifier(self.config(), BASELINE, pre_run_check=check)(ws, self.node),
                                    FailureTag.L1_SYNTAX_SHAPE, "eval_shell was modified")
        self.assertEqual(details["failure_kind"], "integrity")
        self.assertFalse((ws / "trained").exists())

    def test_tampering_during_training_discards_the_scores(self) -> None:
        ws = self.workspace(shifted(ods_short=10.0), "Path('pipelines/evaluation_metrics.py').write_text('x = 1')")
        frozen = (ws / "pipelines/evaluation_metrics.py").read_bytes()

        def check(root: Path) -> None:
            if (root / "pipelines/evaluation_metrics.py").read_bytes() != frozen:
                raise ValueError("frozen evaluator changed")

        details = self.assertFailed(make_l2_verifier(self.config(), BASELINE, pre_run_check=check)(ws, self.node),
                                    FailureTag.L1_SYNTAX_SHAPE, "frozen evaluator changed")
        self.assertNotIn("metrics", details)

    def test_workspace_manager_integrity_check(self) -> None:
        source = make_workspace(self.root / "source", model_source(shifted(ods_short=8.0)))
        (source / "forecast_backbones/m6").unlink()
        (source / "forecast_backbones/exp_m6").rename(source / "forecast_backbones/m6")
        manager = WorkspaceManager(source, self.root / "episodes", frozen_dirs=("pipelines",))
        with manager.session() as ws:
            verify = make_l2_verifier(self.config(), BASELINE, pre_run_check=manager.verify_frozen)
            for _ in range(2):  # run directories left in the workspace must not look like tampering
                passed, details = verify(ws, self.node)
                self.assertTrue(passed, details)
            (ws / "forecast_backbones/exp_m6/transformer_models.py").write_text(
                model_source(BASELINE, "Path('torch.py').write_text('')"))
            self.assertFailed(verify(ws, self.node), FailureTag.L1_SYNTAX_SHAPE, "torch.py")

    def test_callback_receives_the_result_and_its_failure_is_visible(self) -> None:
        ws, seen = self.workspace(shifted(ods_short=8.0)), []
        verify = make_l2_verifier(self.config(), BASELINE, on_l2_complete=lambda node, r: seen.append((node.exp_id, r)))
        passed, details = verify(ws, self.node)
        self.assertTrue(passed)
        self.assertEqual(seen, [("exp_1", details)])
        self.assertNotIn("callback_error", details)

        def broken(node: ExperimentNode, result: Dict[str, Any]) -> None:
            raise KeyError("no such column")

        with self.assertLogs("solarevo.verifiers.l2_proxy_runner", "ERROR"):
            passed, details = make_l2_verifier(self.config(), BASELINE, on_l2_complete=broken)(ws, self.node)
        self.assertTrue(passed)
        self.assertIn("no such column", details["callback_error"])
        self.assertAlmostEqual(details["delta_gain"], 0.025)


class TestToolIntegration(FakeWorkspaceCase):
    MODEL = "forecast_backbones/exp_m6/transformer_models.py"

    def _patch(self, reg: ToolRegistry, source: str) -> str:
        response = reg.dispatch("apply_patch", {
            "file_path": self.MODEL, "mode": "write_file", "action_type": "Follow-up",
            "hypothesis": "Add ramp gating for cloudy segments.", "replacement": source})
        self.assertTrue(response.ok, response.error)
        return response.result["exp_id"]

    def test_l1_then_l2_scores_the_patched_code(self) -> None:
        ws = self.workspace(BASELINE)
        verify = make_l2_verifier(self.config(), lambda: run_l2_proxy(ws0, self.config(), "exp_0").metrics)
        ws0 = make_workspace(self.root / "clean", model_source(BASELINE))
        ctx = ToolContext(ws, l1_verifier=lambda w, n: (True, {}), l2_verifier=verify)
        reg = ToolRegistry(ctx)
        good = self._patch(reg, model_source(shifted(ods_short=8.0)))
        self.assertTrue(reg.dispatch("verify_and_run", {"mode": "l1"}).ok)
        response = reg.dispatch("verify_and_run", {"mode": "l2"})
        self.assertTrue(response.ok, response.error)
        self.assertAlmostEqual(response.result["delta_gain"], 0.025)
        self.assertTrue(response.result["significant_gain"])
        self.assertEqual(ctx.lineage[good].l2_metrics["ods_short"], 88.0)

        self._patch(reg, model_source(BASELINE, "raise ValueError('bad shape')"))
        self.assertTrue(reg.dispatch("verify_and_run", {"mode": "l1"}).ok)
        response = reg.dispatch("verify_and_run", {"mode": "l2"})
        self.assertEqual(response.error["code"], "L2_RUN_FAILED")
        self.assertEqual(response.failure_tag, "L1_SYNTAX_SHAPE")
        self.assertIn("bad shape", response.error["message"])

        older = self._patch(reg, model_source(shifted(ods_short=4.0)))
        self.assertTrue(reg.dispatch("verify_and_run", {"mode": "l1"}).ok)
        self._patch(reg, model_source(BASELINE))
        # The workspace now holds the newer patch: scoring it as the older experiment would be a lie.
        response = reg.dispatch("verify_and_run", {"mode": "l2", "exp_id": older})
        self.assertFalse(response.ok)
        self.assertIn("rollback", response.error["message"])
        self.assertEqual(response.failure_tag, "FORMAT_ERR")
        self.assertTrue(reg.dispatch("rollback_or_finish", {
            "mode": "rollback", "target_exp_id": older, "summary": "back to the older one"}).ok)
        response = reg.dispatch("verify_and_run", {"mode": "l2"})
        self.assertTrue(response.ok, response.error)
        self.assertEqual(ctx.lineage[older].l2_metrics["ods_short"], 84.0)


TARGET_REPO = Path(os.environ.get("SOLAREVO_TARGET_REPO", Path(__file__).resolve().parents[2] / "nextgenpvforecast"))
HAS_PIPELINE_DEPS = all(importlib.util.find_spec(name) for name in ("torch", "pandas", "pyarrow", "transformers", "datasets"))


@unittest.skipUnless(os.environ.get("SOLAREVO_SMOKE") and HAS_PIPELINE_DEPS and TARGET_REPO.is_dir(),
                     "set SOLAREVO_SMOKE=1 and use a Python with torch, transformers and datasets")
class TestRealPipelineSmoke(unittest.TestCase):
    """The real M6, shrunk, trained for two CPU steps on synthetic data."""

    MODEL = "forecast_backbones/exp_m6/transformer_models.py"
    YAML = "forecast_backbones/exp_m6/config/configs.yaml"

    def _write_split(self, name: str, start: str, days: int, drop_nine: bool = False) -> Path:
        import numpy as np
        import pandas as pd

        times = pd.date_range(start, periods=days * 96, freq="15min")
        if drop_nine:
            times = times[~((times.hour == 9) & (times.minute == 0))]

        def power(first_offset: int, steps: int) -> list:
            rows = []
            for issue in times:
                target = issue + pd.to_timedelta(np.arange(first_offset, first_offset + steps) * 15, unit="min")
                hours = np.asarray(target.hour + target.minute / 60)
                rows.append((np.clip(np.sin((hours - 6) / 12 * np.pi), 0, None) * 50).astype(np.float32))
            return rows

        past, future = power(-671, 672), power(1, 192)
        frame = pd.DataFrame({
            "timestamp_win": times, "station": "A", "cap_power_on": 100.0, "observe_power_future": future,
            "observe_power": past, "general_ghi": past, "general_temp": past,
            "general_ghi_predict": future, "general_temp_predict": future, "tsfm_cov_predict": future})
        directory = self.root / name
        directory.mkdir()
        frame.to_parquet(directory / "A.parquet", index=False)
        return directory

    def _source_state(self) -> tuple:
        status = subprocess.run(["git", "status", "--porcelain", "--ignored"], cwd=TARGET_REPO, check=True,
                                capture_output=True, text=True, env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"}).stdout
        return status, {str(p): p.stat().st_mtime_ns for p in TARGET_REPO.rglob("*") if ".git" not in p.parts}

    def test_patched_code_and_yaml_are_what_trains(self) -> None:
        import pandas as pd

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        before = self._source_state()
        manager = WorkspaceManager(TARGET_REPO, self.root / "episodes")
        config = L2ProxyConfig(train_dir=self._write_split("train", "2026-05-01", 1),
                               valid_dir=self._write_split("valid", "2026-06-01", 4),
                               max_steps=2, device="cpu", output_root=self.root / "runs")
        with mock.patch.dict(os.environ, {"OMP_NUM_THREADS": "1"}), manager.session() as ws:
            yaml_text = (ws / self.YAML).read_text()
            for old, new in (("d_model: 256", "d_model: 16"), ("d_ff: 1024", "d_ff: 32"), ("batch_size: 512", "batch_size: 8")):
                self.assertEqual(yaml_text.count(old), 1)
                yaml_text = yaml_text.replace(old, new)
            (ws / self.YAML).write_text(yaml_text)
            baseline = run_l2_proxy(ws, config, "exp_0").raise_for_failure()
            print("\nbaseline", baseline.duration_s, baseline.metrics)

            verify = make_l2_verifier(config, baseline.metrics, pre_run_check=manager.verify_frozen)
            seen = []
            ctx = ToolContext(ws, l1_verifier=lambda w, n: (True, {}),
                              l2_verifier=lambda w, n: seen.append(verify(w, n)) or seen[-1])
            reg = ToolRegistry(ctx)
            for path, old, new in ((self.YAML, "d_model: 16", "d_model: 32"),
                                   (self.YAML, "learning_rate: 0.0001", "learning_rate: 0.002"),
                                   (self.MODEL, "import numpy as np", "import numpy as np\nprint('PATCHED-M6-RAN')")):
                response = reg.dispatch("apply_patch", {
                    "file_path": path, "mode": "replace_block", "action_type": "Follow-up", "target_block": old,
                    "hypothesis": "Wider model for the smoke test.", "replacement": new})
                self.assertTrue(response.ok, response.error)
            self.assertTrue(reg.dispatch("verify_and_run", {"mode": "l1"}).ok)
            response = reg.dispatch("verify_and_run", {"mode": "l2"})
            self.assertTrue(response.ok, response.error)
            details = seen[0][1]
            print("patched ", details["duration_s"], details["metrics"], details["delta_gain"])

            def artifact(run_dir: Path, name: str) -> Any:
                return json.loads((run_dir / "train/trials/trial_00000" / name).read_text())

            run_dir = Path(details["run_dir"])
            self.assertNotIn("PATCHED-M6-RAN", baseline.log_path.read_text())
            self.assertIn("PATCHED-M6-RAN", Path(details["log_path"]).read_text())
            small, wide = (artifact(d, "initialization.json")["trainable_parameters"] for d in (baseline.run_dir, run_dir))
            print("trainable parameters", small, "->", wide)
            self.assertGreater(wide, small)
            trained = artifact(run_dir, "config.json")
            self.assertEqual((trained["train"]["lr"], trained["train"]["batch_size"]), (0.002, 8))
            self.assertEqual((trained["train"]["max_steps"], trained["runtime"]["seed"]), (2, 42))
            self.assertEqual(details["checkpoint_step"], 2)
            self.assertEqual([p.name for p in (run_dir / "train/trials/trial_00000/hf").glob("checkpoint-*")], ["checkpoint-2"])
            self.assertTrue(all(isinstance(v, float) for v in details["metrics"].values()), details["metrics"])
            predictions = pd.read_parquet(details["pred_parquet_path"])
            self.assertEqual(len(predictions), 4 * 96)
            print("predictions", list(predictions.columns))
            print("artifacts", *sorted(str(p.relative_to(run_dir)) for p in run_dir.rglob("*") if p.is_file()), sep="\n  ")

            # Same seed and code give the same scores; without 09:00 issues only ods_short has no score.
            partial = run_l2_proxy(ws, dataclasses.replace(
                config, valid_dir=self._write_split("valid_no_nine", "2026-06-01", 4, drop_nine=True)), "exp_partial")
            print("partial ", partial.duration_s, partial.metrics, partial.message)
            self.assertTrue(partial.ok, partial.message)
            self.assertEqual([k for k, v in partial.metrics.items() if v is None], ["ods_short"])
        self.assertEqual(self._source_state(), before)


if __name__ == "__main__":
    unittest.main()
