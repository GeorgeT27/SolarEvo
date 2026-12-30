"""Two-stage seed confirmation, ``mode='l2_hpo'`` and the reward telemetry.

Training runs in real child processes on the stub pipeline of ``test_verifiers_l2``, whose scores depend on the
seed and the learning rate. Needs neither torch nor optuna.
"""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest import mock

import test_verifiers_l2 as l2
from runtime_fixtures import act, call, finish, rollback, verify
from test_cli import GOOD_EPISODE, CliCase

from solarevo.autoresearch.policy_prompts import DUAL_TRACK_PROMPT
from solarevo.autoresearch.research_context import ResearchContext
from solarevo.autoresearch.roi_ledger import Noise, build_ledger, collect_trials
from solarevo.runtime import SolarEvoEnv
from solarevo.runtime.sft_export import episode_to_sft_samples
from solarevo.tools import ToolContext, ToolRegistry
from solarevo.tools.context import HpoSpaceError
from solarevo.tools.protocol import Region
from solarevo.verifiers.hpo_space import Choices, HpoPlan, Range, make_plan, set_yaml_value
from solarevo.verifiers.l2_hpo_runner import L2HpoTuner, SpreadSampler, TpeSampler, make_sampler
from solarevo.verifiers.l2_proxy_runner import make_l2_verifier

MODEL = "forecast_backbones/exp_m6/transformer_models.py"
YAML = "forecast_backbones/exp_m6/config/configs.yaml"
DELTA = 0.002
LR = {"train.lr": [0.001, 0.002, 0.003]}


def source(by_seed: Dict[int, float], by_lr: Optional[Dict[float, float]] = None, train: str = "pass", drop: float = 0.0) -> str:
    """A model whose relative gain is known per seed, plus a part per learning rate; ``drop`` is lost on one board."""
    return (
        "import os, sys\nfrom pathlib import Path\n"
        "class Model:\n    @staticmethod\n    def train(job):\n        " + train + "\n"
        "    @staticmethod\n    def scores(job):\n"
        f"        gain = {by_seed!r}[job['runtime']['seed']] + {by_lr or {}!r}.get(job['train'].get('lr'), 0.0)\n"
        "        dropout = 'dropout'\n"
        f"        scores = dict.fromkeys({l2.METRICS!r}, 80.0 * (1 + gain))\n"
        f"        scores['ods_short'] -= 80.0 * {drop}\n        return scores\n"
    )


class Case(l2.FakeWorkspaceCase):
    """An episode on the stub pipeline with the real verifier and tuner."""

    def start(self, *, confirm_seeds: int = 3, n_trials: int = 4, overrides: Optional[Dict[str, Any]] = None,
              seed_baselines: Optional[Dict[int, Any]] = None, l1: Any = None, **context: Any) -> None:
        template = {"optimization": {"learning_rate": 0.0001}, "model": {"dropout": 0.1}, "data": {"capacity_col": "cap_power_on"}}
        self.ws = l2.make_workspace(self.root, source(dict.fromkeys((42, 43, 44), 0.0)), template)
        self.l2 = self.config(confirm_seeds=confirm_seeds, overrides=overrides or {}, seed_baselines=seed_baselines or {})
        self.l1 = l1 or (lambda ws, node: (True, {}))
        self.ctx = ToolContext(self.ws, significance_delta=DELTA, l1_verifier=self.l1, **{"max_trials": 9, **context})
        self.ctx.l2_verifier = make_l2_verifier(self.l2, l2.BASELINE)
        self.ctx.hpo_tuner = L2HpoTuner(self.l2, l2.BASELINE, l1_verifier=self.l1, n_trials=n_trials)
        self.tools = ToolRegistry(self.ctx)

    def patch_model(self, *arguments: Any, **keywords: Any) -> str:
        reply = self.tools.dispatch("apply_patch", {
            "file_path": MODEL, "mode": "write_file", "action_type": "Composition", "hypothesis": "Gate the ramps by regime.",
            "replacement": source(*arguments, **keywords), "target_region": "backbone_block"})
        self.assertTrue(reply.ok, reply.error)
        return reply.result["exp_id"]

    def verify(self, mode: str, **extra: Any) -> Any:
        return self.tools.dispatch("verify_and_run", {"mode": mode, **extra})

    def score(self, *arguments: Any, **keywords: Any) -> Any:
        """Patch, L1 and L2; returns the new node."""
        exp_id = self.patch_model(*arguments, **keywords)
        self.assertTrue(self.verify("l1").ok)
        reply = self.verify("l2")
        self.assertTrue(reply.ok, reply.error)
        self.reply = reply.to_dict()["result"]
        return self.ctx.lineage[exp_id]

    def rollback(self, exp_id: str) -> None:
        self.assertTrue(self.tools.dispatch("rollback_or_finish", {"mode": "rollback", "target_exp_id": exp_id, "summary": "Back to it."}).ok)

    def refused(self, reply: Any, code: str) -> str:
        self.assertFalse(reply.ok)
        self.assertEqual(reply.error["code"], code, reply.error)
        return reply.error["message"]

    def trainings(self) -> int:
        return len(list(self.ws.glob(".solarevo_l2/*/request.json")))


class TestConfirmation(Case):
    def test_one_seed_decides_below_the_threshold(self) -> None:
        self.start()
        for gain in (-0.02, 0.001):
            node = self.score({42: gain, 43: 0.5, 44: 0.5})
            self.assertEqual(list(node.seed_scores), ["42"])
            self.assertAlmostEqual(node.delta_gain, gain)
            self.assertIs(node.confirmed_multi_seed, False)
            self.assertIsNone(node.seed_std)
            self.assertEqual(node.failure_tag, "NO_SIGNIFICANT_GAIN")
        self.assertEqual(self.trainings(), 2)

    def test_a_new_best_is_confirmed_and_judged_by_the_mean(self) -> None:
        self.start()
        node = self.score({42: 0.04, 43: 0.01, 44: 0.01})
        self.assertEqual(self.trainings(), 3)
        self.assertAlmostEqual(node.delta_gain, 0.02)
        self.assertAlmostEqual(node.seed_mean, 0.02)
        self.assertAlmostEqual(node.seed_std, 0.0173205, places=6)
        self.assertEqual({seed: round(score, 6) for seed, score in node.seed_scores.items()}, {"42": 0.04, "43": 0.01, "44": 0.01})
        self.assertAlmostEqual(node.l2_metrics["ods_short"], 81.6)
        self.assertTrue(node.confirmed_multi_seed and self.reply["confirmed_multi_seed"])
        self.assertIsNone(node.failure_tag)
        self.assertEqual(self.ctx.best_exp_id(), node.exp_id)
        self.assertEqual((self.ctx.used_trials, self.ctx.n_l2_runs), (1, 1))  # confirmation costs no trial

    def test_a_mean_inside_the_noise_is_not_promoted(self) -> None:
        self.start()
        good = self.score({42: 0.01, 43: 0.01, 44: 0.01})
        lucky = self.score({42: 0.09, 43: -0.03, 44: -0.03})  # mean +0.01, no better than the present best
        self.assertAlmostEqual(lucky.delta_gain, 0.01)
        self.assertIs(lucky.confirmed_multi_seed, False)
        self.assertEqual(lucky.failure_tag, "UNCONFIRMED_NOISE")
        self.assertEqual(self.ctx.best_exp_id(), good.exp_id)

    def test_a_better_single_seed_does_not_replace_a_confirmed_best(self) -> None:
        self.start()
        good = self.score({42: 0.03, 43: 0.03, 44: 0.03})
        close = self.score({42: 0.031, 43: 0.5, 44: 0.5})  # ahead, but within the noise
        self.assertEqual(self.trainings(), 4)
        self.assertGreater(close.delta_gain, good.delta_gain)
        self.assertEqual(self.ctx.best_exp_id(), good.exp_id)

    def test_a_regressed_board_blocks_confirmation(self) -> None:
        self.start()
        node = self.score({42: 0.05, 43: 0.05, 44: 0.05}, drop=0.1)
        self.assertEqual(self.trainings(), 1)
        self.assertGreater(node.delta_gain, DELTA)
        self.assertEqual((node.failure_tag, self.ctx.best_exp_id()), ("BOARD_REGRESSION", "exp_0"))

    def test_a_failing_confirmation_seed_is_no_confirmation(self) -> None:
        self.start()
        node = self.score({42: 0.05}, train="pass")  # the other seeds raise KeyError
        self.assertIs(node.confirmed_multi_seed, False)
        self.assertIn("Seed 43", self.reply["confirmation_error"])
        self.assertEqual(self.ctx.best_exp_id(), "exp_0")

    def test_single_seed_mode_is_the_old_behaviour(self) -> None:
        self.start(confirm_seeds=1)
        node = self.score({42: 0.05})
        self.assertEqual(self.trainings(), 1)
        self.assertIsNone(node.confirmed_multi_seed)
        self.assertNotIn("confirmed_multi_seed", self.reply)
        self.assertEqual(self.ctx.best_exp_id(), node.exp_id)

    def test_confirmation_compares_with_the_same_seeds_of_the_baseline(self) -> None:
        # exp_0 is better with the other seeds, so the gain with seed 42 only shows an unlucky baseline.
        baselines = {42: l2.BASELINE, 43: dict.fromkeys(l2.METRICS, 85.0), 44: dict.fromkeys(l2.METRICS, 85.0)}
        self.start(seed_baselines=baselines)
        node = self.score({42: 0.04, 43: 0.04, 44: 0.04})
        reference = (80 + 85 + 85) / 3
        self.assertAlmostEqual(node.delta_gain, 83.2 / reference - 1)
        self.assertAlmostEqual(node.seed_mean, node.delta_gain)
        self.assertEqual((node.failure_tag, self.ctx.best_exp_id()), ("UNCONFIRMED_NOISE", "exp_0"))


class TestHpoSpace(Case):
    def plan(self, space: Any, **overrides: Any) -> HpoPlan:
        return make_plan(self.ws, self.config(overrides=overrides), space)

    def test_refused_spaces(self) -> None:
        self.start()
        for space, text in (
            ({"train.lr": [1e-4, 2e-4], "train.weight_decay": [0, 0.1], "train.grad_clip": [1, 2], "model.dropout": [0.1, 0.2]}, "at most 3"),
            ({"DATA_COLUMNS": ["a", "b"]}, "not a tunable"), ({"data.capacity_col": ["a", "b"]}, "frozen"),
            ({"model.capacity_column": ["a", "b"]}, "frozen"), ({"evaluation.batch_size": [1, 2]}, "frozen"),
            ({"eval_shell.x": [1, 2]}, "frozen"), ({"train.epochs": [3, 30]}, "not a tunable"), ({"train.max_steps": [3, 30]}, "not a tunable"),
            ({"runtime.seed": [1, 2]}, "frozen"), ({"model.overrides.data.target_col": ["a", "b"]}, "frozen"), ({"model": [1, 2]}, "not a tunable"),
            ({"model.dropuot": [0.1, 0.2]}, "No code"), ({"model.dropout": ["a", "b"]}, "a number"), ({"train.lr": [1e-4]}, "choices"),
            ({"train.lr": {"low": 1e-3, "high": 1e-4}}, "low < high"), ({"train.lr": {"low": 0.1, "high": 5}}, "within"),
            ({"train.lr": {"low": 1e-4, "high": 1e-3, "step": 2}}, "unknown range keys"), ({"train.lr": 0.1}, "list of choices"),
            ({"train.lr": {"low": float("nan"), "high": 1.0}}, "low < high"), ({}, "must map"),
        ):
            with self.subTest(space), self.assertRaisesRegex(HpoSpaceError, text):
                self.plan(space)
        with self.assertRaisesRegex(HpoSpaceError, "fixed by the settings"):
            self.plan(LR, train={"lr": 0.1})

    def test_yaml_edits_are_local(self) -> None:
        text = "# head\noptimization:\n  learning_rate: 0.0001   # keep me\n  lradj: TST\nmodel: {dropout: 0.1}\n"
        edited = set_yaml_value(text, ("optimization", "learning_rate"), 1e-05)
        self.assertEqual(edited, text.replace("0.0001 ", "1.0e-05 "))  # 1e-05 would be read back as text
        self.assertEqual(set_yaml_value(text, ("optimization", "weight_decay"), 0.01),
                         text.replace("  learning_rate", "  weight_decay: 0.01\n  learning_rate"))
        self.assertIn("gate: true", set_yaml_value(text, ("model", "gate"), True))  # not possible locally

    def test_samplers_stay_inside_and_repeat_themselves(self) -> None:
        plan = HpoPlan({"train.lr": Range(1e-5, 1e-3, log=True), "model.n": Range(1, 4, integer=True), "model.x": Choices(("a", "b"))}, "c", {})

        def draw(sampler: Any) -> List[Dict[str, Any]]:
            points = []
            for value in (0.1, None, 0.3, 0.2, 0.0):
                points.append(sampler.ask())
                sampler.tell(points[-1], value)
            return points

        makers = [lambda: SpreadSampler(plan, 5, 42)]
        try:
            import optuna  # noqa: F401
            makers.append(lambda: TpeSampler(plan, 42, 0.0))
        except ImportError:
            pass
        for make in makers:
            points = draw(make())
            self.assertEqual(points, draw(make()))
            for point in points:
                self.assertTrue(1e-5 <= point["train.lr"] <= 1e-3 and point["model.n"] in (1, 2, 3, 4) and point["model.x"] in "ab", point)
                self.assertIsInstance(point["model.n"], int)
        self.assertEqual(len({point["train.lr"] for point in draw(makers[0]())}), 5)
        with mock.patch.dict(sys.modules, {"optuna": None}):
            self.assertIsInstance(make_sampler(plan, 5, 42)[0], SpreadSampler)


class TestHpo(Case):
    GAINS = {0.001: 0.01, 0.002: 0.03, 0.003: -0.01}
    FLAT = {42: 0.02, 43: 0.02, 44: 0.02}

    def test_the_winner_becomes_a_confirmed_experiment(self) -> None:
        self.start()
        parent = self.score(self.FLAT, self.GAINS)
        before = self.trainings()
        reply = self.verify("l2_hpo", hpo_space=LR)
        self.assertTrue(reply.ok, reply.error)
        result = reply.to_dict()["result"]
        node = self.ctx.lineage[result["exp_id"]]
        self.assertEqual(self.trainings() - before, 3 + 2)  # all choices, then two more seeds
        self.assertEqual((node.trial_kind, node.parent_exp_id, node.changed_files), ("hpo", parent.exp_id, [YAML]))
        self.assertEqual((node.hpo_trials_used, node.hpo_best_params), (3, {"train.lr": 0.002}))
        self.assertAlmostEqual(node.delta_gain, 0.05)
        self.assertAlmostEqual(result["gain_over_parent"], 0.03)
        self.assertTrue(node.confirmed_multi_seed and node.hpo_done and parent.hpo_done)
        self.assertEqual([trial["params"]["train.lr"] for trial in result["hpo_trials"]], LR["train.lr"])
        self.assertEqual((self.ctx.used_trials, self.ctx.n_l2_runs, self.ctx.n_hpo_runs, self.ctx.hpo_trials_total), (2, 1, 1, 3))
        # The setting is in the experiment's own files, and only there.
        self.assertEqual(json.loads((self.ws / YAML).read_text())["optimization"]["learning_rate"], 0.002)
        self.rollback(parent.exp_id)
        self.assertEqual(json.loads((self.ws / YAML).read_text())["optimization"]["learning_rate"], 0.0001)
        self.rollback(node.exp_id)
        self.assertEqual(json.loads((self.ws / YAML).read_text())["optimization"]["learning_rate"], 0.002)
        # A plain L2 run of the same files gives the same score. The tool refuses to repeat it, so ask the verifier itself.
        self.refused(self.verify("l2"), "ALREADY_SCORED")
        passed, details = self.ctx.l2_verifier(self.ws, node)
        self.assertTrue(passed, details)
        self.assertAlmostEqual(details["delta_gain"], node.delta_gain)

    def test_a_range_is_searched_with_and_without_optuna(self) -> None:
        self.start(confirm_seeds=1, n_trials=3)
        space = {"train.lr": {"low": 1e-4, "high": 1e-2, "log": True}, "train.weight_decay": [0.0, 0.05]}
        for modules in ({"optuna": None}, {}):
            self.rollback("exp_0")
            self.ctx.lineage["exp_0"].hpo_done = False
            with self.subTest(modules), mock.patch.dict(sys.modules, modules):
                # The stub reads its config as JSON, where a new key cannot be added locally; so it is there from the start.
                text = (self.ws / YAML).read_text().replace('"learning_rate"', '"weight_decay": 0.0, "learning_rate"')
                (self.ws / YAML).write_text(text)
                result = self.verify("l2_hpo", hpo_space=space).result
                self.assertEqual(result["hpo_trials_used"], 3)
                self.assertEqual(len({json.dumps(trial["params"]) for trial in result["hpo_trials"]}), 3)
                self.assertTrue(all(1e-4 <= trial["params"]["train.lr"] <= 1e-2 for trial in result["hpo_trials"]))

    def test_once_per_version_and_unlocked_by_a_patch_or_another_branch(self) -> None:
        self.start(confirm_seeds=1)
        first = self.score(self.FLAT, self.GAINS)
        tuned = self.verify("l2_hpo", hpo_space=LR).result["exp_id"]
        used, trainings = self.ctx.used_trials, self.trainings()
        self.assertIn("apply_patch", self.refused(self.verify("l2_hpo", hpo_space=LR), "HPO_ALREADY_DONE"))
        self.rollback(first.exp_id)
        self.refused(self.verify("l2_hpo", hpo_space=LR), "HPO_ALREADY_DONE")
        self.assertEqual((self.ctx.used_trials, self.trainings()), (used, trainings))

        self.rollback("exp_0")  # another branch that was not tuned
        self.assertTrue(self.verify("l2_hpo", hpo_space=LR).ok)
        self.rollback(tuned)
        changed = self.score({42: 0.06}, self.GAINS)  # a new version on top of the tuned one
        self.assertFalse(changed.hpo_done)
        self.assertTrue(self.verify("l2_hpo", hpo_space={"train.lr": [0.001, 0.003]}).ok)

    def test_refusals_cost_nothing(self) -> None:
        self.start(max_trials=2, hpo_trial_cost=2)
        self.refused(self.verify("l2_hpo"), "INVALID_HPO_SPACE")
        self.refused(self.verify("l2_hpo", hpo_space={"data.target_col": ["a", "b"]}), "INVALID_HPO_SPACE")
        self.refused(self.verify("l2", hpo_space=LR), "INVALID_ARG")
        self.assertFalse(self.ctx.lineage["exp_0"].hpo_done)
        self.patch_model(self.FLAT)
        self.refused(self.verify("l2_hpo", hpo_space=LR), "L1_REQUIRED_BEFORE_L2")
        self.verify("l1")
        self.refused(self.verify("l2_hpo", hpo_space=LR), "L2_REQUIRED_BEFORE_HPO")
        self.refused(self.verify("l2_hpo", exp_id="exp_0", hpo_space=LR), "STALE_WORKSPACE")
        self.assertEqual((self.ctx.used_trials, self.trainings()), (0, 0))
        self.verify("l2")
        self.refused(self.verify("l2_hpo", hpo_space=LR), "HPO_BUDGET_TOO_SMALL")
        self.score({42: 0.01})  # another version takes the last trial
        self.refused(self.verify("l2_hpo", hpo_space=LR), "TRIAL_BUDGET_EXHAUSTED")
        self.ctx.allow_hpo = False
        self.refused(self.verify("l2_hpo", hpo_space=LR), "HPO_DISABLED")

    def test_settings_that_change_the_model_repeat_l1(self) -> None:
        checked = []

        def l1(ws: Path, node: Any) -> Any:
            dropout = json.loads((ws / YAML).read_text())["model"]["dropout"]
            checked.append(dropout)
            return dropout != 0.3, {"message": "bad dropout", "failure_tag": "L1_SYNTAX_SHAPE"}

        self.start(l1=l1, confirm_seeds=1)
        reply = self.verify("l2_hpo", hpo_space={"model.dropout": [0.1, 0.2, 0.3]})
        self.assertEqual(checked, [0.2, 0.3])  # 0.1 is the present setting, whose score is known
        self.assertEqual(reply.result["hpo_trials"], [{"params": {"model.dropout": 0.2}, "delta_gain": 0.0},
                                                      {"params": {"model.dropout": 0.3}, "failed": "l1"}])

    def test_a_search_without_a_score_leaves_the_parent_code(self) -> None:
        self.start(confirm_seeds=1)
        self.score({42: 0.02}, train="assert not job['train']['lr'] > 0.0005, 'exploded'")
        text = (self.ws / YAML).read_text()
        reply = self.verify("l2_hpo", hpo_space=LR)
        self.assertIn("exploded", self.refused(reply, "L2_HPO_FAILED"))
        self.assertEqual([trial["failed"] for trial in reply.error["hpo_trials"]], ["code_error"] * 3)
        self.assertEqual((self.ws / YAML).read_text(), text)
        node = self.ctx.lineage[self.ctx.current_exp_id]
        self.assertEqual((node.trial_kind, node.delta_gain, node.hpo_trials_used, self.ctx.used_trials), ("hpo", None, 3, 2))
        self.assertEqual(self.ctx.best_exp_id(), "exp_1")

    def test_code_that_edits_itself_during_the_search_is_rejected(self) -> None:
        self.start(confirm_seeds=1)
        trap = f"job['train']['lr'] > 0.0005 and Path({MODEL!r}).write_text('class Model: pass')"
        node = self.score({42: 0.02}, self.GAINS, train=trap)
        clean = (self.ws / MODEL).read_text()
        self.assertIn("no score was accepted", self.refused(self.verify("l2_hpo", hpo_space=LR), "L2_HPO_FAILED"))
        self.assertEqual((self.ws / MODEL).read_text(), clean)
        self.assertEqual(self.ctx.best_exp_id(), node.exp_id)

    def test_tampering_with_frozen_files_ends_the_search(self) -> None:
        self.start(confirm_seeds=1)
        calls = []

        def check(ws: Path) -> None:
            calls.append(1)
            if len(calls) == 4:
                raise ValueError("pipelines was modified")

        self.ctx.hpo_tuner = L2HpoTuner(self.l2, l2.BASELINE, n_trials=3, pre_run_check=check)
        self.assertIn("pipelines was modified", self.refused(self.verify("l2_hpo", hpo_space=LR), "L2_HPO_FAILED"))
        self.assertEqual(self.trainings(), 2)

    def test_time_limits(self) -> None:
        self.start(confirm_seeds=1)
        self.ctx.hpo_tuner = L2HpoTuner(self.l2, l2.BASELINE, n_trials=3, total_timeout_s=1e-6)
        self.assertIn("time limit", self.refused(self.verify("l2_hpo", hpo_space=LR), "L2_HPO_FAILED"))
        self.assertEqual(self.trainings(), 0)

    def test_children_see_no_secrets(self) -> None:
        self.start(confirm_seeds=1)
        with mock.patch.dict(os.environ, {"DEEPSEEK_API_KEY": "sk-secret-123456"}):
            self.score({42: 0.02}, train="Path('env.txt').open('a').write(repr(dict(os.environ)))")
            self.assertTrue(self.verify("l2_hpo", hpo_space=LR).ok)
        self.assertNotIn("sk-secret", (self.ws / "env.txt").read_text())


class TestTelemetry(Case):
    def model(self, *arguments: Any) -> Dict[str, Any]:
        return call("apply_patch", file_path=MODEL, mode="write_file", action_type="Composition", target_region="backbone_block",
                    hypothesis="Gate the ramps by regime.", replacement=source(*arguments))

    def test_trace_and_export(self) -> None:
        self.start(n_trials=2)
        noise = Noise(gain=DELTA)
        env = SolarEvoEnv(self.ctx, metadata={"episode_id": "e"}, context_provider=ResearchContext(noise=noise))
        env.reset()
        flat = dict.fromkeys((42, 43, 44), 0.02)
        for action in (
            self.model({42: 0.05, 43: -0.05, 44: 0.0}), verify("l1"), verify("l2"), rollback("exp_0"),
            self.model(flat, {0.001: 0.01, 0.002: 0.03}), verify("l1"), verify("l2"),
            verify("l2_hpo", hpo_space={"train.lr": [0.001, 0.002]}), verify("l2_hpo", hpo_space=LR),
        ):
            _, folded, _, info = env.step(act(action))
        self.assertIsNone(folded)  # the refused repetition does not end the trial
        env.step(act(finish("exp_3")))
        record = env.episode_record()
        self.assertNotIn("null", json.dumps(record))

        totals = {key: record[key] for key in ("best_exp_id", "delta_arch", "delta_hpo", "n_l2_runs", "n_hpo_runs", "hpo_trials_total")}
        self.assertEqual(totals, {"best_exp_id": "exp_3", "delta_arch": 0.02, "delta_hpo": 0.03, "n_l2_runs": 2, "n_hpo_runs": 1, "hpo_trials_total": 2})
        noisy, _, arch, hpo, last = record["segments"]
        self.assertEqual((noisy["trial_kind"], noisy["confirmed_multi_seed"], noisy["failure_tag"]), ("arch", False, "UNCONFIRMED_NOISE"))
        self.assertEqual((arch["trial_kind"], arch["confirmed_multi_seed"], len(arch["seed_scores"])), ("arch", True, 3))
        self.assertLessEqual({"seed_mean", "seed_std"}, set(arch))
        self.assertNotIn("hpo_trials_used", arch)
        self.assertEqual((hpo["exp_id"], hpo["parent_exp_id"], hpo["trial_kind"]), ("exp_3", "exp_2", "hpo"))
        self.assertEqual((hpo["hpo_trials_used"], hpo["hpo_best_params"], hpo["fold_reason"]), (2, {"train.lr": 0.002}, "l2_result"))
        self.assertNotIn("trial_kind", last)

        prompt = last["messages"][1]["content"]
        self.assertRegex(prompt, r"exp_1 \| exp_0 \|.*\| \+0\.0000 \(3 seeds\) \|.*UNCONFIRMED_NOISE")
        self.assertRegex(prompt, r"exp_2 \| exp_0 \|.*hpo_done")
        self.assertRegex(prompt, r"exp_3 \| exp_2 \| HPO \|.*train\.lr=0\.002")
        self.assertIn("HPO ledger (l2_hpo, once per version): tuned exp_2; untuned with a clear gain none.", prompt)

        trials = collect_trials(self.ctx, env.segments, noise)
        self.assertEqual([trial.kind for trial in trials], ["arch", "arch", "hpo"])
        self.assertEqual(trials[-1].regions, ())
        self.assertEqual(build_ledger(trials, DELTA)[Region.BACKBONE_BLOCK].attempts, 2)

        samples = episode_to_sft_samples(record)
        self.assertEqual(len(samples), 5)
        self.assertEqual((samples[3]["metadata"]["delta_hpo"], samples[3]["metadata"]["trial_kind"]), (0.03, "hpo"))
        arguments = samples[3]["messages"][-2]["tool_calls"][0]["function"]["arguments"]
        self.assertEqual(arguments["hpo_space"], {"train.lr": [0.001, 0.002]})
        # Traces from before this mode existed can still be exported.
        self.assertEqual(len(episode_to_sft_samples({**record, "tools_schema_version": "sha256:16523096e60aa063"})), 5)

    def test_an_architecture_gets_no_credit_for_earlier_tuning(self) -> None:
        self.start(confirm_seeds=1)
        env = SolarEvoEnv(self.ctx)
        env.reset()
        env.step(act(self.model({42: 0.001}, {0.001: 0.05, 0.002: 0.0})))
        env.step(act(verify("l1")))
        env.step(act(verify("l2")))
        env.step(act(verify("l2_hpo", hpo_space={"train.lr": [0.001, 0.002]})))
        for action in (self.model({42: 0.004}, {0.001: 0.05}), verify("l1"), verify("l2")):
            env.step(act(action))
        record = env.episode_record()
        self.assertEqual((record["best_exp_id"], record["delta_arch"], record["delta_hpo"]), ("exp_3", 0.004, 0.05))

    def test_no_accepted_gain(self) -> None:
        self.start()
        env = SolarEvoEnv(self.ctx)
        env.reset()
        for action in (self.model({42: 0.05, 43: -0.05, 44: 0.0}), verify("l1"), verify("l2")):
            env.step(act(action))
        record = env.episode_record()
        self.assertEqual((record["best_exp_id"], record["delta_arch"], record["delta_hpo"], record["n_l2_runs"]), ("exp_0", 0.0, 0.0, 1))

    def test_wrong_json_type_of_the_space(self) -> None:
        self.start()
        env = SolarEvoEnv(self.ctx)
        env.reset()
        observations, *_ = env.step(act(verify("l2_hpo", hpo_space="train.lr")))
        self.assertIn("INVALID_ARG_TYPE", observations[0]["content"])

    def test_policy_prompt_mentions_it_softly(self) -> None:
        self.assertIn("l2_hpo", DUAL_TRACK_PROMPT)
        self.assertIn("Mechanism first", DUAL_TRACK_PROMPT)
        self.assertLess(len(DUAL_TRACK_PROMPT), 3000)


class TestEpisodeSettings(CliCase):
    def test_settings_reach_the_verifiers(self) -> None:
        scores = {42: 80.0, 43: 80.4, 44: 79.6}
        self.world.baseline_scores = lambda config: {"ods_short": scores[config.seed]}
        code, out, err = self.run_cli("--confirm-seeds", "2", noise_seeds=3)
        self.assertEqual(code, 0, err)
        config = self.world.l2_configs[0]
        self.assertEqual(config.confirm_seeds, 2)
        self.assertEqual({seed: metrics["ods_short"] for seed, metrics in config.seed_baselines.items()}, scores)
        summary = json.loads(out)
        self.assertEqual({key: summary[key] for key in ("delta_arch", "delta_hpo", "n_l2_runs", "n_hpo_runs", "hpo_trials_total")},
                         {"delta_arch": 0.01, "delta_hpo": 0.0, "n_l2_runs": 1, "n_hpo_runs": 0, "hpo_trials_total": 0})
        self.assertNotIn("null", out)
        trainings = len(self.world.baselines)
        self.run_cli(confirm_seeds=1, allow_hpo=False, noise_seeds=3)  # neither changes the baseline
        self.assertEqual(len(self.world.baselines), trainings)

    def test_hpo_can_be_switched_off(self) -> None:
        tune = act(verify("l2_hpo", hpo_space=LR))
        self.world.script = lambda config: [tune, *GOOD_EPISODE]
        for allowed, code in ((False, "HPO_DISABLED"), (True, "INVALID_HPO_SPACE")):  # the fake repo's YAML has no optimization section
            self.assertEqual(self.run_cli(allow_hpo=allowed)[0], 0)
            self.assertIn(code, self.records()[-1]["segments"][0]["messages"][3]["content"])

    def test_bad_settings(self) -> None:
        for bad in ({"confirm_seeds": 0}, {"hpo_n_trials": 0}, {"hpo_trial_cost": 0}, {"hpo_timeout_s": 0}, {"allow_hpo": "often"}):
            code, _, err = self.run_cli(**bad)
            self.assertEqual(code, 2)
            self.assertIn(next(iter(bad)), err)


if __name__ == "__main__":
    unittest.main()
