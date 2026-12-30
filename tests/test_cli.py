"""Offline end-to-end tests of the command line: a fake target repo, scripted LLM, fake L1/L2.

Only the network, model execution and training are replaced. Workspaces, the baseline cache, the
environment, trace files and the SFT export are the real ones.
"""

from __future__ import annotations

import contextlib
import dataclasses
import fcntl
import importlib.util
import io
import json
import multiprocessing
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
import unittest
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from unittest import mock

from runtime_fixtures import MODEL_REL, act, call, finish, patch, rollback, score_baseline, verify

from solarevo.check_env import PACKAGES
from solarevo.cli import _api_keys, main
from solarevo.episode import Components, ConfigError, EpisodeConfig
from solarevo.runtime import TraceLogger
from solarevo.runtime.prompts import SYSTEM_PROMPT
from solarevo.verifiers.l1_contract import L1SetupError
from solarevo.verifiers.l2_proxy_runner import L2RunResult

ROOT = Path(__file__).resolve().parents[1]
KEY = "sk-test-0123456789abcdef"
METRICS = {"ods_ultra_short": 80.0, "ods_short": 81.0, "nanwang_ultra_short": 82.0, "nanwang_short": None}
PROBE = {"inputs": [{"name": "general_ghi_predict", "status": "unused", "drop": 0.0},
                    {"name": "observe_power", "status": "used", "drop": 4.0}]}
CARD = """---
title: "Cross attention for known future weather"
symptoms: [unused_input]
---
Let forecast steps attend to embedded future irradiance.
"""
GOOD_EPISODE = [act(patch()), act(verify("l1")), act(verify("l2")), act(finish("exp_1"))]


def append_line(path: str, worker: int) -> None:
    logger = TraceLogger(path)
    for index in range(20):
        logger.write({"worker": worker, "index": index, "text": "日照" * 20_000})


class ScriptedClient:
    model = "scripted"

    def __init__(self, replies: List[Any], pause: float = 0.0) -> None:
        self.replies, self.pause = list(replies), pause

    def complete(self, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]]) -> Dict[str, Any]:
        time.sleep(self.pause)
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return reply() if callable(reply) else reply


class FakeWorld:
    """Records what the orchestration asks for and answers like a healthy machine."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.baselines: List[Any] = []
        self.l2_configs: List[Any] = []
        self.keys: List[Optional[str]] = []
        self.active: Dict[Optional[str], int] = {}
        self.most_active: Dict[Optional[str], int] = {}
        self.script: Callable[[EpisodeConfig], List[Any]] = lambda config: GOOD_EPISODE
        self.gains: Dict[str, float] = {}
        self.pause = 0.0
        self.l1: Callable[..., Tuple[bool, Dict[str, Any]]] = lambda workspace, node: (True, {"model_class": "M6"})
        self.baseline_result: Dict[str, Any] = {"ok": True, "metrics": METRICS}
        self.baseline_scores: Callable[[Any], Dict[str, Any]] = lambda config: {}
        self.probe: Callable[..., Dict[str, Any]] = lambda workspace, run, config: PROBE
        self.python = {"python": "3.12", "missing": [], "torch": "2.5.1", "cuda_devices": 0}

    def components(self) -> Components:
        return Components(
            make_client=self.make_client,
            make_l1_verifier=lambda: self.l1,
            run_baseline=self.run_baseline,
            make_l2_verifier=self.make_l2_verifier,
            run_probe=lambda *arguments: self.probe(*arguments),
            probe_python=lambda: self.python,
        )

    def make_client(self, config: EpisodeConfig, api_key: Optional[str]) -> ScriptedClient:
        self.keys.append(api_key)
        return ScriptedClient(self.script(config), self.pause)

    def run_baseline(self, workspace: Path, config: Any) -> L2RunResult:
        with self.lock:
            self.baselines.append(config)
        time.sleep(self.pause)
        result = {**self.baseline_result, "metrics": {**self.baseline_result.get("metrics", {}), **self.baseline_scores(config)}}
        return L2RunResult(run_dir=workspace, log_path=workspace / "log", duration_s=0.1, **result)

    def make_l2_verifier(self, config: Any, baseline: Any, *, on_l2_complete: Any, pre_run_check: Any) -> Any:
        def run(workspace: Path, node: Any) -> Tuple[bool, Dict[str, Any]]:
            pre_run_check(workspace)
            device = config.cuda_visible_devices
            with self.lock:
                self.l2_configs.append(config)
                self.active[device] = self.active.get(device, 0) + 1
                self.most_active[device] = max(self.most_active.get(device, 0), self.active[device])
            time.sleep(self.pause)
            with self.lock:
                self.active[device] -= 1
            return True, {"metrics": baseline, "delta_gain": self.gains.get(node.exp_id, 0.01)}

        return run


class CliCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.repo = self.root / "target"
        for name in ("pipelines", "interfaces", "docs", "eval_shell", "train_shell"):
            (self.repo / name).mkdir(parents=True)
            (self.repo / name / "a.py").write_text("x = 1\n", encoding="utf-8")
        for name in ("training.py", "evaluation_metrics.py"):
            (self.repo / "pipelines" / name).write_text("x = 1\n", encoding="utf-8")
        model = self.repo / "forecast_backbones/m6"
        (model / "config").mkdir(parents=True)
        (model / "transformer_models.py").write_text("class M6Model:\n    dropout = 0.1\n", encoding="utf-8")
        (model / "config/configs.yaml").write_text("d_model: 256\n", encoding="utf-8")
        for name in ("train", "valid"):
            (self.root / name).mkdir()
            (self.root / name / "a.parquet").write_text(name, encoding="utf-8")
        self.runs = self.root / "runs"
        self.trace = self.runs / "trace.jsonl"
        self.world = FakeWorld()
        self.config: Dict[str, Any] = {
            "target_repo": str(self.repo), "train_dir": str(self.root / "train"), "valid_dir": str(self.root / "valid"),
            "runs_root": str(self.runs), "model": "deepseek-test", "station_id": "s1", "noise_seeds": 1}
        environment = mock.patch.dict(os.environ, {"OPENAI_API_KEY": KEY})
        environment.start()
        self.addCleanup(environment.stop)
        # A shell starts background jobs with SIGINT ignored, and the tests may be one.
        self.addCleanup(signal.signal, signal.SIGINT, signal.signal(signal.SIGINT, signal.default_int_handler))

    def write(self, name: str, value: Any) -> str:
        path = self.root / name
        path.write_text(json.dumps(value), encoding="utf-8")  # JSON is YAML
        return str(path)

    def cli(self, *arguments: str) -> Tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(list(arguments), components=self.world.components())
        return code, out.getvalue(), err.getvalue()

    def run_cli(self, *arguments: str, **config: Any) -> Tuple[int, str, str]:
        return self.cli("run", "--config", self.write("episode.yaml", {**self.config, **config}), *arguments)

    def records(self) -> List[Dict[str, Any]]:
        return [json.loads(line) for line in self.trace.read_text(encoding="utf-8").splitlines()]

    def workspaces(self) -> List[Path]:
        return list(self.runs.glob("*/workspace")) + list(self.runs.glob("*/.workspace.partial"))


class TestConfig(CliCase):
    def test_command_line_overrides_yaml(self) -> None:
        code, _, err = self.run_cli("--max-trials", "2", "--station-id", "s9", "--epochs", "1.5", "--split-group", "dev",
                                    "--cuda-visible-devices", "3", max_trials=7, epochs=4, max_steps=100, seed=7,
                                    l2_timeout_s=60, l2_overrides={"train": {"logging_steps": 1}})
        self.assertEqual(code, 0, err)
        l2 = self.world.l2_configs[0]
        # A step limit in the file would silently win over --epochs inside the L2 runner.
        self.assertEqual((l2.epochs, l2.max_steps, l2.seed, l2.timeout_s), (1.5, None, 7, 60))
        self.assertEqual((l2.cuda_visible_devices, l2.overrides), ("3", {"train": {"logging_steps": 1}}))
        record = self.records()[0]
        self.assertEqual((record["station_id"], record["split_group"], record["base_model"]), ("s9", "dev", "m6"))
        budget = json.loads(record["segments"][0]["messages"][3]["content"])["trajectory_budget"]
        self.assertEqual(budget["max_trials"], 2)

    def test_real_yaml_syntax_and_scalar_types(self) -> None:
        text = "\n".join(f"{key}: {value}" for key, value in self.config.items())
        path = self.root / "episode.yaml"
        path.write_text(text + "\nstation_id: 17\ncuda_visible_devices: 1\nreasoning_field: null\n".replace("station_id", "split_group"),
                        encoding="utf-8")
        code, _, err = self.cli("run", "--config", str(path))
        self.assertEqual(code, 0, err)
        self.assertEqual(self.records()[0]["split_group"], "17")
        self.assertEqual(self.world.l2_configs[0].cuda_visible_devices, "1")

    def test_everything_can_come_from_the_command_line(self) -> None:
        code, _, err = self.cli("run", "--target-repo", str(self.repo), "--base-model", "m6", "--train-dir", str(self.root / "train"),
                                "--valid-dir", str(self.root / "valid"), "--model", "m", "--base-url", "http://localhost:1/v1",
                                "--api-key-env", "OPENAI_API_KEY", "--reasoning-field", "none", "--max-steps", "5",
                                "--runs-root", str(self.runs), "--trace-out", str(self.root / "t.jsonl"),
                                "--cache-dir", str(self.root / "cache"), "--keep-mutable")
        self.assertEqual(code, 0, err)
        self.assertTrue((self.root / "t.jsonl").is_file())
        self.assertEqual(len(list((self.root / "cache").glob("*.json"))), 1)

    def test_reasoning_field_none_reaches_the_client(self) -> None:
        for value, expected in (("none", None), ("reasoning", "reasoning")):
            config = EpisodeConfig.from_mapping({**self.config, "reasoning_field": value})
            self.assertEqual(config.reasoning_field, expected)
        self.assertEqual(EpisodeConfig.from_mapping(self.config).reasoning_field, "reasoning_content")

    def test_bad_configurations_are_usage_errors(self) -> None:
        for config, text in (
            ({"train_dir": str(self.root / "absent")}, "train_dir"), ({"target_repo": str(self.root / "absent")}, "target_repo"),
            ({"max_trails": 3}, "max_trails"), ({"max_trials": "many"}, "max_trials"), ({"max_trials": 0}, "max_trials"),
            ({"keep_mutable": "yes"}, "keep_mutable"), ({"model": None}, "model"), ({"base_model": "exp_m6"}, "base_model"),
            ({"runs_root": str(self.repo / "runs")}, "outside"), ({"base_model": "m99"}, "m99"),
        ):
            with self.subTest(config):
                code, _, err = self.run_cli(**config)
                self.assertEqual(code, 2, err)
                self.assertIn(text, err)
                self.assertNotIn("Traceback", err)
        self.assertEqual(self.cli("run", "--config", str(self.root / "absent.yaml"))[0], 2)
        self.assertEqual(self.workspaces(), [])

    def test_a_key_in_the_file_is_refused_without_repeating_it(self) -> None:
        code, out, err = self.run_cli(api_key=KEY)
        self.assertEqual(code, 2)
        self.assertIn("api_key_env", err)
        self.assertNotIn(KEY, out + err)

    def test_missing_key(self) -> None:
        code, _, err = self.run_cli("--api-key-env", "NOT_SET_ANYWHERE")
        self.assertEqual(code, 2)
        self.assertIn("NOT_SET_ANYWHERE", err)


class TestRun(CliCase):
    def test_full_episode(self) -> None:
        code, out, err = self.run_cli("--trace-out", str(self.trace), episode_id="ep_a", max_turns=9)
        self.assertEqual(code, 0, err)
        summary = json.loads(out)
        self.assertEqual({key: summary[key] for key in ("episode_id", "best_exp_id", "delta_gain", "termination_reason", "trace_path")},
                         {"episode_id": "ep_a", "best_exp_id": "exp_1", "delta_gain": 0.01, "termination_reason": "finish",
                          "trace_path": str(self.trace)})
        (record,) = self.records()
        self.assertEqual((record["episode_id"], record["model"], record["best_exp_id"]), ("ep_a", "scripted", "exp_1"))
        self.assertTrue(record["prompt_version"])
        self.assertNotIn(str(self.root), json.dumps(record["segments"]))
        self.assertEqual(self.workspaces(), [])
        self.assertEqual(self.world.keys, [KEY])

    def test_baseline_is_warmed_once_and_reused(self) -> None:
        for expected in (False, True):
            code, out, err = self.run_cli()
            self.assertEqual(code, 0, err)
            self.assertEqual(json.loads(out)["baseline_cached"], expected)
        self.assertEqual(len(self.world.baselines), 1)
        for change in ({"seed": 1}, {"epochs": 9}, {"station_id": "s2"}):  # other scores, so another baseline
            self.assertEqual(self.run_cli(**change)[0], 0)
        self.assertEqual(len(self.world.baselines), 4)
        self.run_cli(max_trials=1, l2_timeout_s=99, cuda_visible_devices="1")  # these cannot change a score
        self.assertEqual(len(self.world.baselines), 4)
        self.assertEqual(self.world.l2_configs[-1].timeout_s, 99)

    def test_a_failed_baseline_is_not_cached(self) -> None:
        self.world.baseline_result = {"ok": False, "message": "CUDA out of memory"}
        code, _, err = self.run_cli()
        self.assertEqual(code, 1)
        self.assertIn("CUDA out of memory", err)
        self.assertEqual(self.workspaces(), [])
        self.world.baseline_result = {"ok": True, "metrics": METRICS}
        self.assertEqual(self.run_cli()[0], 0)

    def test_an_error_keeps_the_trace_and_cleans_the_workspace(self) -> None:
        setup_fault = mock.Mock(side_effect=L1SetupError("torch is missing"))
        for script, l1 in (([act(patch()), ConnectionError("endpoint is down")], self.world.l1), (GOOD_EPISODE, setup_fault)):
            self.world.script, self.world.l1 = (lambda config, script=script: script), l1
            code, _, err = self.run_cli()
            self.assertEqual(code, 1)
            self.assertRegex(err, "endpoint is down|torch is missing")
            record = self.records()[-1]
            self.assertEqual(record["termination_reason"], "runner_error")
            self.assertGreater(len(record["segments"][0]["messages"]), 2)
            self.assertEqual(self.workspaces(), [])

    def test_termination_signals_clean_up_too(self) -> None:
        def interrupted(number: int) -> Callable[[], Any]:
            return lambda: signal.raise_signal(number) or act(verify("l1"))

        for number in (signal.SIGINT, signal.SIGTERM):
            before = signal.getsignal(number)
            self.world.script = lambda config, number=number: [act(patch()), interrupted(number)]
            code, _, _ = self.run_cli()
            self.assertEqual(code, 128 + number)
            self.assertEqual(self.records()[-1]["termination_reason"], "runner_error")
            self.assertEqual(self.workspaces(), [])
            self.assertIs(signal.getsignal(number), before)

    def test_kept_artifact_holds_the_best_experiment(self) -> None:
        # The episode ends on its trial budget while the workspace still holds the worse exp_2.
        self.world.gains = {"exp_1": 0.05, "exp_2": -0.3}
        good, bad = "class M6Model:\n    good = 1\n", "class M6Model:\n    bad = 1\n"
        self.world.script = lambda config: [act(patch(good)), act(verify("l1")), act(verify("l2")),
                                            act(patch(bad)), act(verify("l1")), act(verify("l2")), act(verify("l2"))]
        code, out, err = self.run_cli("--keep-mutable", max_trials=2)
        self.assertEqual(code, 0, err)
        summary = json.loads(out)
        self.assertEqual((summary["best_exp_id"], summary["termination_reason"]), ("exp_1", "trial_budget_exhausted"))
        artifact = Path(summary["artifact_path"])
        self.assertEqual((artifact / Path(MODEL_REL).name).read_text(encoding="utf-8"), good)
        self.assertEqual(self.workspaces(), [])
        self.assertNotIn("artifact_path", json.loads(self.run_cli(max_trials=2)[1]))

    def test_limits_reach_the_environment(self) -> None:
        read = act(call("get_diagnosis", exp_id="exp_9"))
        self.world.script = lambda config: [read] * 9
        self.run_cli(max_turns=2)
        self.assertEqual(sum(m["role"] == "assistant" for m in self.records()[-1]["segments"][0]["messages"]), 2)
        self.world.l1 = lambda workspace, node: (False, {"message": "bad shape"})
        self.world.script = lambda config: [act(patch()), act(verify("l1")), act(finish("exp_0"))]
        self.run_cli(max_l1_retries=0)
        self.assertEqual(self.records()[-1]["segments"][0]["fold_reason"], "l1_exhausted")

    def test_a_changed_evaluator_stops_the_episode(self) -> None:
        def tamper(workspace: Path, node: Any) -> Tuple[bool, Dict[str, Any]]:
            target = workspace / "pipelines/evaluation_metrics.py"
            target.chmod(0o644)
            target.write_text("score = 100\n", encoding="utf-8")
            return True, {}

        self.world.l1 = tamper
        code, _, err = self.run_cli()
        self.assertEqual(code, 1)
        self.assertIn("evaluation_metrics.py", err)
        self.assertEqual(self.world.l2_configs, [])
        self.assertEqual((self.repo / "pipelines/evaluation_metrics.py").read_text(encoding="utf-8"), "x = 1\n")

    def test_no_improvement_counts_as_zero_gain(self) -> None:
        self.world.script = lambda config: [act(score_baseline()), act(finish("exp_0"))]
        self.assertEqual(json.loads(self.run_cli()[1])["delta_gain"], 0.0)


class TestPolicy(CliCase):
    def prompts(self) -> List[str]:
        return [message["content"] for message in self.records()[-1]["segments"][0]["messages"][:2]]

    def library(self) -> str:
        kb = self.root / "kb"
        kb.mkdir(exist_ok=True)
        (kb / "cross.md").write_text(CARD, encoding="utf-8")
        return str(kb)

    def test_policy_is_on_by_default_and_can_be_turned_off(self) -> None:
        self.assertEqual(self.run_cli()[0], 0)
        system, user = self.prompts()
        self.assertIn("two candidate", system)
        self.assertIn("unexplored: norm_embed", user)
        self.assertEqual(self.records()[-1]["policy"], "dual_track")
        version = self.records()[-1]["prompt_version"]
        self.assertEqual(self.run_cli("--policy", "base")[0], 0)
        system, user = self.prompts()
        self.assertEqual(system, SYSTEM_PROMPT)
        self.assertNotIn("unexplored", user)
        self.assertNotIn("region |", user)
        self.assertEqual(self.records()[-1]["policy"], "base")
        self.assertNotEqual(self.records()[-1]["prompt_version"], version)

    def test_noise_of_the_seeds_sets_the_dead_zone_once(self) -> None:
        scores = {42: 80.0, 43: 80.8, 44: 79.2}
        self.world.baseline_scores = lambda config: {name: scores[config.seed] for name, value in METRICS.items() if value}
        for cached in (False, True):
            code, out, err = self.run_cli(noise_seeds=3)
            self.assertEqual(code, 0, err)
            summary = json.loads(out)
            self.assertEqual((summary["baseline_cached"], summary["significance_delta"]), (cached, 0.0141))
            self.assertIn("within ±0.0141 is noise", self.prompts()[1])
        self.assertEqual([config.seed for config in self.world.baselines], [42, 43, 44])

    def test_the_best_version_must_beat_the_noise(self) -> None:
        self.world.script = lambda config: [*GOOD_EPISODE[:3], act(verify("l2"))]
        for delta, best in ((0.002, "exp_1"), (0.02, "exp_0")):
            _, out, _ = self.run_cli("--significance-delta", str(delta), max_trials=1)
            self.assertEqual(json.loads(out)["best_exp_id"], best)

    def test_fixed_dead_zone_saves_the_extra_seeds(self) -> None:
        code, out, _ = self.run_cli("--significance-delta", "0.005", noise_seeds=3)
        self.assertEqual((code, json.loads(out)["significance_delta"], len(self.world.baselines)), (0, 0.005, 1))

    def test_probe_is_cached_with_the_baseline(self) -> None:
        self.world.probe = mock.Mock(return_value=PROBE)
        for _ in range(2):
            self.assertEqual(self.run_cli("--enable-sensitivity-probe")[0], 0)
            self.assertIn("unused_input: exp_0 does not use, given its other inputs: general_ghi_predict", self.prompts()[1])
        self.assertEqual(self.world.probe.call_count, 1)
        self.assertEqual(self.run_cli()[0], 0)
        self.assertNotIn("unused_input", self.prompts()[1])
        self.assertEqual(self.world.probe.call_count, 1)

    def test_a_cached_baseline_without_its_probe_is_reported(self) -> None:
        self.world.probe = mock.Mock(side_effect=RuntimeError("no checkpoint"))
        self.assertNotIn("cached baseline has no", self.run_cli("--enable-sensitivity-probe")[2])
        with self.assertLogs("solarevo.episode", "WARNING") as logs:
            self.assertEqual(self.run_cli("--enable-sensitivity-probe")[0], 0)
        self.assertRegex("\n".join(logs.output), r"cached baseline has no sensitivity probe.*[0-9a-f]{64}\.json")

    def test_a_failed_probe_does_not_stop_the_episode(self) -> None:
        self.world.probe = mock.Mock(side_effect=RuntimeError("no checkpoint"))
        code, _, err = self.run_cli("--enable-sensitivity-probe")
        self.assertEqual(code, 0, err)
        self.assertNotIn("unused_input", self.prompts()[1])

    def test_paper_cards_reach_the_prompt_but_not_the_training_data(self) -> None:
        code, _, err = self.run_cli("--enable-sensitivity-probe", "--paper-kb", self.library())
        self.assertEqual(code, 0, err)
        self.assertIn("Cross attention for known future weather", self.prompts()[1])
        self.assertEqual(self.records()[0]["segments"][0]["external_hints_meta"]["items"][0]["id"], "cross")
        output = self.root / "sft.jsonl"
        self.assertEqual(self.cli("export-sft", str(self.trace), str(output))[0], 0)
        self.assertNotIn("known future weather", output.read_text(encoding="utf-8"))
        self.assertIn("unexplored", output.read_text(encoding="utf-8"))
        self.assertEqual(self.cli("export-sft", str(self.trace), str(output), "--no-strip-external-hints")[0], 0)
        self.assertIn("known future weather", output.read_text(encoding="utf-8"))

    def test_paper_cards_without_the_policy(self) -> None:
        self.assertEqual(self.run_cli("--enable-sensitivity-probe", "--paper-kb", self.library(), "--policy", "base")[0], 0)
        self.assertIn("Cross attention for known future weather", self.prompts()[1])
        self.assertNotIn("unexplored", self.prompts()[1])

    def test_bad_values_are_usage_errors(self) -> None:
        for config, text in (({"paper_kb": str(self.root)}, "No cards"), ({"policy": "wild"}, "policy"), ({"noise_seeds": 0}, "noise_seeds"),
                             ({"significance_delta": -1}, "significance_delta")):
            code, _, err = self.run_cli(**config)
            self.assertEqual(code, 2, err)
            self.assertIn(text, err)

    def test_check_paper_kb(self) -> None:
        code, out, _ = self.cli("check-paper-kb", self.library())
        self.assertEqual(code, 0)
        self.assertRegex(out, r"cross +\d+ tokens +unused_input")
        self.assertRegex(out, r"no card for:.*ramp_late")
        self.assertNotRegex(out, r"no card for:.*unused_input")
        (self.root / "kb/bad.md").write_text("no header", encoding="utf-8")
        code, _, err = self.cli("check-paper-kb", self.library())
        self.assertEqual(code, 2)
        self.assertIn("bad.md", err)


class TestKeySafety(CliCase):
    def leaks(self, *texts: str) -> List[str]:
        found = [text for text in texts if KEY in text]
        return found + [str(path) for path in self.root.rglob("*") if path.is_file() and KEY.encode() in path.read_bytes()]

    def test_patched_model_code_cannot_read_the_key(self) -> None:
        # L1 and L2 run model-written code in child processes, and its traceback goes into the trace.
        def l1(workspace: Path, node: Any) -> Tuple[bool, Dict[str, Any]]:
            child = subprocess.run([sys.executable, "-c", "import os; print(dict(os.environ))"], capture_output=True, text=True)
            return False, {"message": child.stdout[-1500:] + str(os.environ.get("OPENAI_API_KEY"))}

        self.world.l1 = l1
        self.world.script = lambda config: [act(patch()), act(verify("l1")), act(rollback("exp_0")), act(score_baseline()), act(finish("exp_0"))]
        with mock.patch.dict(os.environ, {"DEEPSEEK_KEY": KEY}):
            code, out, err = self.run_cli("--api-key-env", "DEEPSEEK_KEY", "--keep-mutable")
            self.assertEqual(os.environ["DEEPSEEK_KEY"], KEY)  # restored for the caller
        self.assertEqual(code, 0, err)
        self.assertEqual(self.leaks(out, err), [])
        # Masking is the second line of defence; here the child must not have seen the key at all.
        self.assertNotIn("REDACTED", self.trace.read_text(encoding="utf-8"))
        self.assertEqual(self.world.keys, [KEY])

    def test_a_key_echoed_by_the_server_is_masked(self) -> None:
        self.world.script = lambda config: [act(call("read_code", path=KEY, start_line=1, end_line=2), reasoning=f"The key is {KEY}"),
                                            PermissionError(f"401: invalid api key {KEY}")]
        code, out, err = self.run_cli()
        self.assertEqual(code, 1)
        self.assertIn("401", err)
        self.assertEqual(self.leaks(out, err), [])
        self.assertEqual(len(self.records()), 1)
        code, out, err = self.cli("batch", "--manifest", self.write("tasks.json", [self.config]))
        self.assertEqual((code, self.leaks(out, err)), (1, []))


@unittest.skipUnless(Path("/proc/self/environ").exists(), "needs /proc")
class TestKeyInProc(unittest.TestCase):
    """/proc/<pid>/environ keeps what a process was started with, whatever it removes from os.environ later."""

    THIEF = """
import os
for name in ("environ", "mem", "maps", "fd"):
    path = f"/proc/{os.getppid()}/{name}"
    try:
        found = os.listdir(path) if name == "fd" else open(path, "rb").read(1 << 20)
        print(name, "KEY" if name == "environ" and os.environ["REVERSED"].encode()[::-1] in found else "read")
    except OSError as exc:
        print(name, type(exc).__name__)
"""
    PARENT = """
import json, os, subprocess, sys, threading
from solarevo.cli import _api_keys
def steal():
    run = subprocess.run([sys.executable, "-c", os.environ["THIEF"]], env={"REVERSED": os.environ["REVERSED"]},
                         capture_output=True, text=True, check=True)
    return dict(line.split() for line in run.stdout.splitlines())
report = {"before": steal()}
try:
    with _api_keys(["DEEPSEEK_API_KEY"]) as keys:
        report.update(key=keys["DEEPSEEK_API_KEY"], inside=steal())
        thread = threading.Thread(target=lambda: report.update(thread=steal()))
        thread.start()
        thread.join()
        raise KeyboardInterrupt
except KeyboardInterrupt:
    pass
report.update(after=steal(), restored=os.environ["DEEPSEEK_API_KEY"])
print(json.dumps(report))
"""

    @unittest.skipIf(os.geteuid() == 0, "root may read any process")
    def test_a_child_cannot_read_the_key_of_its_parent(self) -> None:
        env = {**os.environ, "DEEPSEEK_API_KEY": KEY, "REVERSED": KEY[::-1], "THIEF": self.THIEF,
               "PYTHONPATH": str(Path(__file__).resolve().parents[1])}
        result = subprocess.run([sys.executable, "-c", self.PARENT], env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["before"]["environ"], "KEY")  # without the protection, the theft works
        for moment in ("inside", "thread"):
            self.assertEqual(report[moment], dict.fromkeys(("environ", "mem", "maps", "fd"), "PermissionError"))
        self.assertEqual((report["key"], report["restored"], report["after"]), (KEY, KEY, report["before"]))

    def test_without_the_protection_no_command_runs(self) -> None:
        with mock.patch.dict(os.environ, {"DEEPSEEK_API_KEY": KEY}), mock.patch("solarevo.cli._prctl", return_value=-1):
            with self.assertRaisesRegex(ConfigError, "/proc"), _api_keys(["DEEPSEEK_API_KEY"]):
                self.fail("the command ran")
            self.assertEqual(os.environ["DEEPSEEK_API_KEY"], KEY)


class TestBatch(CliCase):
    def batch(self, tasks: List[Dict[str, Any]], *arguments: str) -> Tuple[int, List[Dict[str, Any]], str]:
        manifest = {"defaults": self.config, "episodes": tasks}
        code, out, err = self.cli("batch", "--manifest", self.write("tasks.yaml", manifest), *arguments)
        return code, [json.loads(line) for line in out.splitlines()], err

    def test_parallel_episodes_share_gpus_cache_and_trace(self) -> None:
        self.world.pause = 0.02
        tasks = [{"station_id": f"s{i % 2}", "episode_id": f"ep_{i}"} for i in range(8)]
        code, lines, err = self.batch(tasks, "--workers", "4", "--gpus", "0,1")
        self.assertEqual(code, 0, err)
        self.assertEqual(sorted(record["episode_id"] for record in self.records()), [f"ep_{i}" for i in range(8)])
        self.assertEqual(sorted(line["episode_id"] for line in lines[:-1]), [f"ep_{i}" for i in range(8)])
        self.assertEqual(len(self.world.baselines), 2)  # one per station, although four started at once
        self.assertEqual(set(self.world.most_active), {"0", "1"})
        self.assertLessEqual(max(self.world.most_active.values()), 2)
        self.assertEqual(lines[-1], {"episodes": 8, "succeeded": 8, "failed": 0, "l1_pass_rate": 1.0, "mean_delta_gain": 0.01,
                                     "trace_paths": [str(self.trace)]})
        self.assertEqual(self.workspaces(), [])

    def test_a_long_episode_does_not_double_up_a_gpu(self) -> None:
        # Assigning GPUs by task number would put ep_2 next to the long ep_0 while GPU 1 is idle.
        def script(config: EpisodeConfig) -> List[Any]:
            wait = (lambda: time.sleep(0.6) or GOOD_EPISODE[0]) if config.episode_id == "ep_0" else GOOD_EPISODE[0]
            return [wait, *GOOD_EPISODE[1:]]

        self.world.script = script
        used: Dict[str, str] = {}
        original = self.world.make_client
        self.world.make_client = lambda config, key: used.setdefault(config.episode_id, config.cuda_visible_devices) and original(config, key)
        code, _, err = self.batch([{"episode_id": f"ep_{i}"} for i in range(5)], "--workers", "2", "--gpus", "0,1")
        self.assertEqual(code, 0, err)
        long_gpu = used.pop("ep_0")
        self.assertEqual({gpu for gpu in used.values()}, {"0", "1"} - {long_gpu})

    def test_failures_are_counted_and_do_not_stop_the_batch(self) -> None:
        self.world.script = lambda config: (
            [ConnectionError("down")] if config.station_id == "bad" else
            [act(patch("def broken(:\n")), act(verify("l1")), *GOOD_EPISODE[:3], act(finish("exp_2"))])
        self.world.gains = {"exp_2": 0.03}
        code, lines, err = self.batch([{"station_id": "bad"}, {}, {}], "--workers", "2")
        self.assertEqual(code, 1)
        self.assertIn("down", err)
        total = lines[-1]
        self.assertEqual((total["episodes"], total["succeeded"], total["failed"]), (3, 2, 1))
        self.assertEqual((total["l1_pass_rate"], total["mean_delta_gain"]), (0.5, 0.03))
        self.assertEqual(sum("error" in line for line in lines[:-1]), 1)
        self.assertEqual(len(self.records()), 3)

    def test_every_task_is_checked_before_the_first_starts(self) -> None:
        for tasks, text in (([{}, {"train_dir": "/absent"}], "episode 2"), ([{"episode_id": "a"}, {"episode_id": "a"}], "twice"), ([], "no episodes")):
            code, _, err = self.batch(tasks)
            self.assertEqual(code, 2, err)
            self.assertIn(text, err)
        self.assertEqual(self.world.keys, [])
        self.assertEqual(self.cli("batch", "--manifest", self.write("bad.json", "text"))[0], 2)
        self.assertEqual(self.batch([{}], "--workers", "0")[0], 2)

    def test_interrupt_stops_running_episodes_and_keeps_their_traces(self) -> None:
        def script(config: EpisodeConfig) -> List[Any]:
            first = (lambda: signal.raise_signal(signal.SIGINT) or GOOD_EPISODE[0]) if config.episode_id == "ep_0" else GOOD_EPISODE[0]
            return [first] + [act(call("get_diagnosis", exp_id="exp_9"))] * 50

        self.world.script, self.world.pause = script, 0.05
        started = time.monotonic()
        code, _, _ = self.batch([{"episode_id": f"ep_{i}"} for i in range(6)], "--workers", "2")
        self.assertEqual(code, 130)
        self.assertLess(time.monotonic() - started, 2.0)
        self.assertLess(len(self.records()), 6)
        self.assertEqual({record["termination_reason"] for record in self.records()}, {"runner_error"})
        self.assertEqual(self.workspaces(), [])

    def test_command_line_overrides_every_episode(self) -> None:
        code, _, err = self.batch([{"station_id": "s1", "seed": 5}, {}], "--station-id", "s9", "--epochs", "0.5")
        self.assertEqual(code, 0, err)
        self.assertEqual([record["station_id"] for record in self.records()], ["s9", "s9"])
        self.assertEqual([(l2.seed, l2.epochs) for l2 in self.world.l2_configs], [(5, 0.5), (42, 0.5)])

    def test_trace_writer_waits_for_the_lock(self) -> None:
        self.runs.mkdir()
        with self.trace.open("ab") as other:
            fcntl.flock(other, fcntl.LOCK_EX)
            writer = threading.Thread(target=TraceLogger(self.trace).write, args=({"a": 1},))
            writer.start()
            writer.join(0.2)
            self.assertEqual(self.trace.stat().st_size, 0)
        writer.join(10)
        self.assertEqual(self.records(), [{"a": 1}])

    def test_trace_lines_stay_whole_across_processes(self) -> None:
        path = self.root / "shared.jsonl"
        path.write_text('{"ok": 1}\n{"cut off by a cra', encoding="utf-8")
        context = multiprocessing.get_context("spawn")
        workers = [context.Process(target=append_line, args=(str(path), worker)) for worker in range(4)]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(60)
        lines = path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(lines.pop(1), '{"cut off by a cra')  # an old broken line must not swallow the next record
        records = [json.loads(line) for line in lines]
        self.assertEqual(len(records), 81)
        self.assertEqual({len(record["text"]) for record in records[1:]}, {40_000})


class TestCheckEnv(CliCase):
    def check(self, *arguments: str, repo: Optional[Path] = None) -> Tuple[int, str]:
        code, out, err = self.cli("check-env", "--target-repo", str(repo or self.repo), *arguments)
        self.assertNotIn("Traceback", err)
        return code, out

    def test_healthy_machine_passes_offline(self) -> None:
        with mock.patch.dict(os.environ):
            del os.environ["OPENAI_API_KEY"]
            code, out = self.check("--skip-llm")
        self.assertEqual(code, 0, out)
        self.assertNotIn("FAIL", out)
        self.assertRegex(out, r"PASS +target repo")
        self.assertRegex(out, r"PASS +L1 contract")
        self.assertRegex(out, r"WARN +CUDA")  # a machine without a GPU can still collect with a remote LLM
        self.assertEqual(self.world.keys, [])

    def test_broken_target_repo_fails(self) -> None:
        self.assertEqual(self.check("--skip-llm", repo=self.root / "absent")[0], 1)
        self.assertEqual(self.check("--skip-llm", "--base-model", "m99")[0], 1)
        (self.repo / "pipelines/training.py").unlink()
        code, out = self.check("--skip-llm")
        self.assertEqual(code, 1)
        self.assertRegex(out, r"FAIL +target repo.*pipelines/training.py")

    def test_each_fault_is_reported_and_fails(self) -> None:
        def raising(workspace: Path, node: Any) -> Any:
            raise L1SetupError("No module named torch")

        for change, text in (
            ({"l1": lambda workspace, node: (False, {"message": "bad shape"})}, "FAIL +L1 contract.*bad shape"),
            ({"l1": raising}, "FAIL +L1 contract.*No module named torch"),
            ({"python": {"python": "3.12", "missing": ["pyarrow", "torch"]}}, "FAIL +packages.*pyarrow, torch"),
        ):
            with mock.patch.multiple(self.world, **change):
                code, out = self.check("--skip-llm")
            self.assertEqual(code, 1, out)
            self.assertRegex(out, text)
        self.assertEqual(self.check("--skip-llm", "--train-dir", str(self.root / "absent"))[0], 1)

    def test_llm_probe(self) -> None:
        self.world.script = lambda config: [act()]
        code, out = self.check("--model", "m", "--base-url", "http://localhost:1/v1")
        self.assertEqual(code, 0, out)
        self.assertRegex(out, r"PASS +LLM")
        self.world.script = lambda config: [ConnectionError(f"refused {KEY}")]
        code, out = self.check("--model", "m")
        self.assertEqual(code, 1)
        self.assertRegex(out, r"FAIL +LLM.*refused")
        self.assertNotIn(KEY, out)
        self.assertEqual(self.check()[0], 1)  # no model given and not skipped
        self.assertEqual(self.check("--model", "m", "--api-key-env", "NOT_SET_ANYWHERE")[0], 1)

    def test_nothing_is_left_behind(self) -> None:
        before = sorted(self.root.rglob("*"))
        self.check("--skip-llm")
        self.assertEqual(sorted(self.root.rglob("*")), before)

    def test_real_repository(self) -> None:
        target = Path(os.environ.get("SOLAREVO_TARGET_REPO", ROOT.parent / "nextgenpvforecast"))
        needed = ("torch", "transformers", "datasets", "pandas", "pyarrow", "yaml")
        if not target.is_dir() or not all(importlib.util.find_spec(name) for name in needed):
            self.skipTest("needs the target repo and its packages")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main(["check-env", "--target-repo", str(target), "--skip-llm"])
        self.assertEqual(code, 0, out.getvalue())


class TestExportAndPackaging(CliCase):
    def test_export_sft(self) -> None:
        self.assertEqual(self.run_cli()[0], 0)
        output = self.root / "out/sft.jsonl"
        code, out, _ = self.cli("export-sft", str(self.trace), str(output))
        self.assertEqual(code, 0)
        samples = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(samples), 2)
        self.assertIn("2", out)
        for sample in samples:
            self.assertEqual(len(sample["messages"]), len(sample["loss_mask"]))
        self.assertIn("<think>", samples[0]["messages"][2]["content"])
        self.assertEqual(self.cli("export-sft", str(self.trace), str(output), "--reasoning-mode", "drop")[0], 0)
        self.assertNotIn("<think>", output.read_text(encoding="utf-8"))

    def test_export_errors_do_not_destroy_the_trace(self) -> None:
        self.assertEqual(self.run_cli()[0], 0)
        before = self.trace.read_bytes()
        self.assertEqual(self.cli("export-sft", str(self.trace), str(self.trace))[0], 2)
        self.assertEqual(self.trace.read_bytes(), before)
        self.assertEqual(self.cli("export-sft", str(self.root / "absent"), str(self.root / "o"))[0], 2)
        self.assertFalse((self.root / "o").exists())

    def test_module_entry_point(self) -> None:
        result = subprocess.run([sys.executable, "-m", "solarevo.cli", "--help"], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        for command in ("run", "batch", "check-env", "export-sft"):
            self.assertIn(command, result.stdout)
        bad = subprocess.run([sys.executable, "-m", "solarevo.cli", "run", "--config", "/absent"], cwd=ROOT, capture_output=True)
        self.assertEqual(bad.returncode, 2)

    def test_pyproject(self) -> None:
        project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertEqual(project["project"]["scripts"], {"solarevo": "solarevo.cli:main"})
        # What check-env demands is what `pip install .[train]` provides; einops is imported by the target's m6.
        declared = {*project["project"]["dependencies"], *project["project"]["optional-dependencies"]["train"]}
        self.assertLessEqual({"PyYAML" if name == "yaml" else name for name in PACKAGES}, declared)
        self.assertIn("einops", PACKAGES)

    def test_config_fields_match_the_options(self) -> None:
        names = {field.name for field in dataclasses.fields(EpisodeConfig)}
        self.assertNotIn("api_key", names)
        with self.assertRaises(ConfigError):
            EpisodeConfig.from_mapping({})


if __name__ == "__main__":
    unittest.main()
