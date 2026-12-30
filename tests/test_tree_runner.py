"""Tree search with a fake target repo, scripted LLM and fake L1/L2: offline, without torch or a GPU."""

from __future__ import annotations

import dataclasses
import json
import os
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple
from unittest import mock

from runtime_fixtures import BROKEN, MODEL_REL, act, call, patch, rollback, verify
from test_autoresearch import with_regime
from test_cli import KEY, CliCase, FakeWorld, ScriptedClient

from solarevo.diagnose import __file__ as DIAGNOSE_FILE
from solarevo.episode import Components, ConfigError
from solarevo.paper_rag import OutcomeLedger, build_kb
from solarevo.tree import TREE_SCHEMA_VERSION, TreeSearchConfig, run_tree

PAPERS = [
    {"paper_id": f"p{i}", "title": f"Exogenous Variable Transformer {i}", "symptoms": ["ramp_late"],
     "abstract": "Known future covariates are exogenous variables; temporal alignment corrects the phase shift.",
     "method_text": "We propose exogenous cross attention: patch tokens attend to one token per future covariate."}
    for i in range(8)
]


def code(name: str) -> str:
    return f"class M6Model:\n    name = '{name}'\n"


def edit(name: str, *, region: Optional[str] = None, action_type: str = "Composition") -> Dict[str, Any]:
    extra = {"target_region": region} if region else {}
    return call("apply_patch", file_path=MODEL_REL, mode="write_file", action_type=action_type,
                hypothesis=f"Variant {name} should reduce the ramp error.", replacement=code(name), **extra)


def trial(name: str, **options: Any) -> List[Dict[str, Any]]:
    return [act(edit(name, **options)), act(verify("l1")), act(verify("l2"))]


# With max_l1_retries=1 the second failure ends the trial.
BAD = [act(patch(BROKEN)), act(verify("l1")), act(patch(BROKEN + "# again\n")), act(verify("l1"))]


class FakeTuner:
    def __init__(self, world: "TreeWorld", config: Any) -> None:
        self.world, self.config = world, config

    def plan(self, workspace: Path, node: Any, space: Any) -> Any:
        return dict(space)

    def run(self, workspace: Path, node: Any, plan: Any) -> Tuple[bool, Dict[str, Any]]:
        self.world.hpo_configs.append(self.config)
        return True, {"metrics": {}, "delta_gain": 0.03, "hpo_best_params": {"train.lr": 1e-4}, "hpo_trials_used": 2, "changed_files": []}


class TreeWorld(FakeWorld):
    """The n-th client plays the n-th script; gains belong to the code, because siblings use the same exp_ids."""

    def __init__(self) -> None:
        super().__init__()
        self.scripts: List[List[Any]] = []
        self.by_code: Dict[str, Any] = {}
        self.trained: List[str] = []
        self.hpo_configs: List[Any] = []
        self.client_configs: List[Any] = []
        self.requests: List[List[Dict[str, Any]]] = []
        self.on_l2: Callable[[Path], None] = lambda workspace: None

    def components(self) -> Components:
        return dataclasses.replace(super().components(), make_hpo_tuner=lambda config, l2, metrics, **parts: FakeTuner(self, l2))

    def make_client(self, config: Any, api_key: Optional[str]) -> ScriptedClient:
        self.keys.append(api_key)
        self.client_configs.append(config)
        index = len(self.client_configs) - 1
        client = ScriptedClient(self.scripts[index] if index < len(self.scripts) else [], self.pause)
        complete = client.complete

        def record(messages: Any, tools: Any) -> Any:
            self.requests.append(messages)
            return complete(messages, tools)

        client.complete = record  # type: ignore[method-assign]
        return client

    def make_l2_verifier(self, config: Any, baseline: Any, *, on_l2_complete: Any, pre_run_check: Any) -> Any:
        run = super().make_l2_verifier(config, baseline, on_l2_complete=on_l2_complete, pre_run_check=pre_run_check)

        def verify_code(workspace: Path, node: Any) -> Tuple[bool, Dict[str, Any]]:
            self.on_l2(workspace)
            _, info = run(workspace, node)
            name = (workspace / MODEL_REL).read_text().split("'")[1]
            self.trained.append(name)
            result = self.by_code.get(name, 0.0)
            info.update(result if isinstance(result, dict) else {"delta_gain": result})
            if on_l2_complete:
                on_l2_complete(node, info)
            return True, info

        return verify_code


class TreeCase(CliCase):
    def setUp(self) -> None:
        super().setUp()
        self.world: TreeWorld = TreeWorld()
        self.world.l1 = lambda workspace, node: (True, {})
        self.config.update(max_l1_retries=1, significance_delta=0.002, confirm_seeds=1, tree_id="t")
        self.out = self.runs / "tree_trace.jsonl"

    def tree(self, **settings: Any) -> Dict[str, Any]:
        config = TreeSearchConfig.from_mapping({**self.config, **settings})
        config.validate()
        return run_tree(config, self.world.components(), api_key=KEY)

    def record(self) -> Dict[str, Any]:
        return dict(json.loads(self.out.read_text(encoding="utf-8").splitlines()[-1]))

    def nodes(self) -> Dict[str, Dict[str, Any]]:
        return {node["node_id"]: node for node in self.record()["nodes"]}

    def assert_clean(self) -> None:
        self.assertEqual(self.workspaces(), [])


class TestConfig(TreeCase):
    def test_flat_and_nested_settings_are_equal(self) -> None:
        tree = {"mode": "inference_funnel", "max_depth": 3, "gpus": "0,1", "branch_temperature": 1, "tree_out": "x.jsonl", "tree_id": "t"}
        episode = {name: value for name, value in self.config.items() if name != "tree_id"}
        flat = TreeSearchConfig.from_mapping({**episode, **tree})
        self.assertEqual(flat, TreeSearchConfig.from_mapping({"episode": episode, **tree, "gpus": [0, 1]}))
        self.assertEqual((flat.gpus, flat.branch_temperature, flat.episode.station_id), (("0", "1"), 1.0, "s1"))
        self.assertEqual(flat.tree_path, Path("x.jsonl").absolute())
        defaults = TreeSearchConfig.from_mapping({**self.config, "beam_width": None})
        self.assertEqual((defaults.mode, defaults.beam_width, defaults.tree_path), ("rollout_tree", 1, self.out))

    def test_wrong_settings_are_refused(self) -> None:
        nested = {"episode": dict(self.config)}
        nested["episode"].pop("tree_id")
        for values, message in (
            ({**self.config, "branches": 2}, "branches"), ({**nested, "station_id": "s2"}, "station_id"),
            ({**self.config, "api_key": KEY}, "api_key_env"), ({**nested, "api_key": KEY}, "api_key_env"),
            ({"episode": {**nested["episode"], "api_key": KEY}}, "api_key_env"), ({"episode": 3}, "episode"),
            ({**self.config, "max_depth": "deep"}, "max_depth"), ({**self.config, "expand_on_no_gain": 1}, "expand_on_no_gain"),
            ({**self.config, "gpus": "0;rm"}, "gpus"), ({**self.config, "mode": ["rollout_tree"]}, "mode"), ([1], "mapping"),
        ):
            with self.subTest(message), self.assertRaisesRegex(ConfigError, message) as caught:
                TreeSearchConfig.from_mapping(values)  # type: ignore[arg-type]
            self.assertNotIn(KEY, str(caught.exception))

    def test_limits(self) -> None:
        for settings in ({"mode": "best_of_n"}, {"max_depth": 0}, {"max_total_l2_runs": 0}, {"branch_workers": 0}, {"candidate_patches": 0},
                         {"eval_top_k": 0}, {"eval_top_k": 4}, {"beam_width": 0}, {"branch_factor": 1}, {"beam_width": 5},
                         {"branch_temperature": -1}, {"tree_id": "../x"}, {"train_dir": "/nowhere"}):
            with self.subTest(settings), self.assertRaises(ConfigError):
                TreeSearchConfig.from_mapping({**self.config, **settings}).validate()
        TreeSearchConfig.from_mapping({**self.config, "mode": "inference_funnel", "branch_factor": 1}).validate()


class TestRolloutTree(TreeCase):
    def test_two_levels_of_four(self) -> None:
        self.world.scripts = [trial("a"), trial("b"), BAD, trial("c"), *(trial(f"b{i}") for i in range(4))]
        self.world.by_code = {"a": 0.01, "b": 0.02, "c": -0.01, "b0": 0.015, "b1": 0.05, "b2": 0.02, "b3": 0.03}
        summary = self.tree()
        self.assertEqual((summary["best_node_id"], summary["best_exp_id"], summary["best_delta_gain"]), ("n_2_1", "exp_2", 0.05))
        record, nodes = self.record(), self.nodes()
        self.assertEqual((record["trace_schema_version"], record["mode"], record["tree_id"]), (TREE_SCHEMA_VERSION, "rollout_tree", "t"))
        self.assertEqual((record["model"], record["base_model"], record["policy"]), ("scripted", "m6", "dual_track"))
        self.assertEqual((record["max_depth"], record["branch_factor"], record["beam_width"]), (2, 4, 1))
        self.assertNotIn("candidate_patches", record)
        self.assertEqual((record["root_node_id"], record["best_node_id"], record["total_l2_runs"], record["total_hpo_runs"]), ("root", "n_2_1", 7, 0))
        self.assertEqual(sorted(nodes), [f"n_{depth}_{i}" for depth in (1, 2) for i in range(4)])
        self.assertEqual({node["parent_node_id"] for node in nodes.values() if node["depth"] == 2}, {"n_1_1"})
        for depth, group in ((1, "root:d1"), (2, "n_1_1:d2")):
            layer = [node for node in nodes.values() if node["depth"] == depth]
            self.assertEqual({node["sibling_group_id"] for node in layer}, {group})
            self.assertEqual(len({node["prompt_sha256"] for node in layer}), 1)
        self.assertEqual([name for name, node in nodes.items() if node.get("selected_for_expand")], ["n_1_1"])
        self.assertEqual((nodes["n_2_1"]["parent_exp_id"], nodes["n_2_1"]["exp_id"]), ("exp_1", "exp_2"))
        self.assertAlmostEqual(nodes["n_2_1"]["marginal_gain"], 0.03)
        self.assertAlmostEqual(nodes["n_2_0"]["marginal_gain"], -0.005)
        self.assertTrue(nodes["n_1_0"]["target_region"])
        self.assertEqual(nodes["n_2_1"]["segment"]["fold_reason"], "l2_result")
        self.assertEqual(nodes["n_2_1"]["segment"]["target_region"], nodes["n_2_1"]["target_region"])
        self.assertIn("b", self.world.trained)
        self.assert_clean()
        self.assertEqual(sorted(os.listdir(self.runs)), ["baseline_cache", "tree_trace.jsonl"])

    def prompts(self) -> Dict[str, str]:
        return {name: node["segment"]["messages"][1]["content"] for name, node in self.nodes().items()}

    def test_prompts_fit_the_depth(self) -> None:
        self.world.scripts = [trial(name) for name in "abcd"]
        self.world.by_code = {"a": 0.01}
        for number, policy in enumerate(("dual_track", "base")):
            with self.subTest(policy):
                self.world.client_configs.clear()
                self.tree(branch_factor=2, policy=policy, tree_id=f"t{number}")
                prompts = self.prompts()
                self.assertEqual(len(prompts), 4)
                for name, text in prompts.items():
                    depth, parent = int(name[2]), f"exp_{int(name[2]) - 1}"
                    self.assertIn(f"Trials remaining: {3 - depth}/{3 - depth}.", text)
                    self.assertIn(f"(depth {depth}/2)", text)
                    self.assertIn(f"on top of {parent}", text)
                    self.assertIn("verify_and_run(mode='l2_hpo', ...)", text)
                    self.assertNotIn("last trial", text)
                    self.assertNotIn("or finish with it", text)
                self.assertEqual(len({node["prompt_sha256"] for node in self.nodes().values()}), 2)

    def test_the_prompt_does_not_suggest_tuning_that_would_be_refused(self) -> None:
        tune = [act(verify("l2_hpo", hpo_space={"train.lr": [1e-4, 2e-4]}))]
        self.world.scripts = [tune, trial("a"), trial("b"), trial("c")]
        self.tree(branch_factor=2)
        self.assertEqual(self.nodes()["n_2_0"]["parent_node_id"], "n_1_0")  # a tuned version
        self.assertIn("(depth 2/2)", self.prompts()["n_2_0"])
        self.assertNotIn("verify_and_run(mode='l2_hpo'", self.prompts()["n_2_0"])
        self.world.client_configs.clear()
        self.world.scripts = [trial("a"), trial("b")]
        self.tree(branch_factor=2, max_depth=1, allow_hpo=False, tree_id="u")
        self.assertNotIn("verify_and_run(mode='l2_hpo'", self.prompts()["n_1_0"])

    def test_a_branch_has_one_trial_although_more_are_shown(self) -> None:
        self.world.scripts = [[*trial("a"), *trial("x")], [act(edit("b"), verify("l1"), verify("l2"), edit("y"), verify("l1"), verify("l2"))]]
        self.tree(branch_factor=2, max_depth=3)
        self.assertEqual(sorted(self.world.trained), ["a", "b"])
        self.assertEqual([node["segment"]["fold_reason"] for node in self.nodes().values()], ["l2_result"] * 2)

    def test_a_retest_is_refused_and_the_branch_goes_on(self) -> None:
        self.world.scripts = [trial("a"), trial("b"), [act(verify("l2")), *trial("c")], [act(verify("l2", exp_id="exp_1"))] * 3]
        self.world.by_code = {"a": 0.01, "c": 0.02}
        self.tree(branch_factor=2, max_turns=4)
        nodes = self.nodes()
        self.assertEqual(sorted(self.world.trained), ["a", "b", "c"])
        self.assertIn("ALREADY_SCORED", nodes["n_2_0"]["segment"]["messages"][3]["content"])
        self.assertEqual((nodes["n_2_0"]["exp_id"], nodes["n_2_0"]["delta_gain"]), ("exp_2", 0.02))

    def test_a_node_without_a_new_experiment_is_marked(self) -> None:
        self.world.scripts = [[act(verify("l2", exp_id="exp_0"))], trial("a"), BAD]
        with mock.patch.object(self.world, "make_l2_verifier", FakeWorld.make_l2_verifier.__get__(self.world)):  # gain 0.01 for anything
            self.tree(branch_factor=3, max_depth=1)
        nodes = self.nodes()
        self.assertIs(nodes["n_1_0"]["is_retest"], True)
        self.assertNotIn("marginal_gain", nodes["n_1_0"])
        self.assertFalse(any("is_retest" in nodes[name] for name in ("n_1_1", "n_1_2")))
        self.assertNotIn("null", self.out.read_text())

    def test_failed_l1_is_kept_as_a_node_without_l2(self) -> None:
        self.world.scripts = [BAD, trial("a")]
        self.tree(branch_factor=2, max_depth=1)
        bad = self.nodes()["n_1_0"]
        self.assertEqual((bad["l1_passed"], bad["segment"]["fold_reason"], bad["exp_id"]), (False, "l1_exhausted", "exp_2"))
        self.assertFalse({"delta_gain", "marginal_gain", "error"} & set(bad))
        self.assertEqual((self.world.trained, self.record()["total_l2_runs"]), (["a"], 1))

    def test_l2_limit_holds_and_costs_no_gpu(self) -> None:
        self.world.scripts = [trial(name) for name in "abcd"]
        self.world.by_code = dict.fromkeys("abcd", 0.01)
        self.tree(max_total_l2_runs=2)
        self.assertEqual((len(self.world.trained), self.record()["total_l2_runs"]), (2, 2))
        refused = [node for node in self.nodes().values() if "delta_gain" not in node]
        self.assertEqual([node["segment"]["failure_tag"] for node in refused], ["BUDGET_EXHAUSTED"] * 2)
        self.assertEqual(len(self.nodes()), 4)  # nothing is left for a second level

    def test_hpo_counts_against_the_same_limit(self) -> None:
        tune = [act(verify("l2_hpo", hpo_space={"train.lr": [1e-4, 2e-4]}))]
        self.world.scripts = [trial("a"), trial("b"), tune, tune]
        self.world.by_code = {"a": 0.02}
        self.tree(branch_factor=2, max_total_l2_runs=3, hpo_trial_cost=2, gpus="5")
        self.assertEqual((self.record()["total_l2_runs"], self.record()["total_hpo_runs"], len(self.world.hpo_configs)), (2, 1, 1))
        self.assertEqual(self.world.hpo_configs[0].cuda_visible_devices, "5")
        tuned = [node for node in self.nodes().values() if node["depth"] == 2]
        self.assertEqual(sorted(node.get("delta_gain", -1) for node in tuned), [-1, 0.03])
        self.assertEqual(self.record()["best_delta_gain"], 0.03)

    def test_beam_prefers_different_regions_and_drops_the_rest(self) -> None:
        alive: List[List[str]] = []
        self.world.on_l2 = lambda workspace: alive.append(sorted(path.parent.name for path in self.workspaces()))
        self.world.scripts = [trial("a", region="loss_head"), trial("b", region="loss_head"), trial("c", region="norm_embed"), trial("d"),
                              *(trial(f"x{i}") for i in range(8))]
        self.world.by_code = {"a": 0.05, "b": 0.04, "c": 0.01, "d": 0.0}
        self.tree(beam_width=2, max_total_l2_runs=20)
        self.assertEqual({name for name, node in self.nodes().items() if node.get("selected_for_expand")}, {"n_1_0", "n_1_2"})
        self.assertEqual(sorted({node["sibling_group_id"] for node in self.nodes().values()}), ["n_1_0:d2", "n_1_2:d2", "root:d1"])
        second = {name for names in alive[4:] for name in names}
        self.assertLessEqual({"t.n_1_0", "t.n_1_2"}, second)
        self.assertFalse({"t", "t.n_1_1", "t.n_1_3"} & second)
        self.assert_clean()

    def test_without_a_gain_the_tree_stops(self) -> None:
        self.world.scripts = [trial("a"), trial("b"), trial("c"), trial("d")]
        self.world.by_code = {"a": 0.001, "b": -0.1, "c": 0.0005, "d": 0.0015}
        summary = self.tree(branch_factor=2)
        self.assertEqual((len(self.nodes()), summary["best_node_id"], summary["best_exp_id"], summary["best_delta_gain"]), (2, "root", "exp_0", 0.0))
        self.world.client_configs.clear()
        self.tree(branch_factor=2, expand_on_no_gain=True, tree_id="u")
        self.assertEqual({node["parent_node_id"] for node in self.nodes().values()}, {"root", "n_1_0"})
        self.assertEqual(self.record()["best_node_id"], "root")

    def test_unreliable_gains_are_not_expanded(self) -> None:
        self.world.scripts = [trial(name) for name in "abcd"]
        self.world.by_code = {"a": {"delta_gain": 0.9, "regression_guard_triggered": True, "regressed_boards": ["ods_short"]},
                              "b": {"delta_gain": 0.8, "confirmed_multi_seed": False, "seed_scores": {"1": 1.0, "2": 0.6}}, "c": 0.01}
        self.tree(max_total_l2_runs=4)
        nodes = self.nodes()
        self.assertEqual(self.record()["best_node_id"], "n_1_2")
        self.assertIs(nodes["n_1_0"]["regression_guard_triggered"], True)
        self.assertNotIn("regression_guard_triggered", nodes["n_1_2"])

    def test_unconfirmed_noise_is_not_expanded_even_without_a_gain(self) -> None:
        self.world.scripts = [trial("a"), trial("b"), trial("c"), trial("d")]
        self.world.by_code = {"a": {"delta_gain": 0.8, "confirmed_multi_seed": False, "seed_scores": {"1": 1.0, "2": 0.6}}, "b": 0.0}
        self.tree(branch_factor=2, expand_on_no_gain=True)
        self.assertEqual(self.nodes()["n_1_0"]["segment"]["failure_tag"], "UNCONFIRMED_NOISE")
        self.assertEqual({node["parent_node_id"] for node in self.nodes().values()}, {"root", "n_1_1"})

    def test_a_score_without_new_code_is_no_result(self) -> None:
        same = act(call("apply_patch", file_path=MODEL_REL, mode="write_file", action_type="Follow-up",
                        hypothesis="The same code once more.", replacement="class M6Model:\n    dropout = 0.1\n"))
        self.world.scripts = [[act(verify("l2", exp_id="exp_0"))], [same, act(verify("l1")), act(verify("l2"))]]
        with mock.patch.object(self.world, "make_l2_verifier", FakeWorld.make_l2_verifier.__get__(self.world)):  # gain 0.01 for anything
            self.tree(branch_factor=2)
        self.assertEqual((self.record()["best_node_id"], len(self.nodes())), ("root", 2))

    def test_result_on_the_last_turn_can_be_expanded(self) -> None:
        self.world.scripts = [trial(name) for name in "abcd"]
        self.world.by_code = {"a": 0.01}
        self.tree(branch_factor=2, max_turns=3)
        self.assertEqual(len(self.nodes()), 4)

    def test_turns_are_limited(self) -> None:
        self.world.scripts = [[act(edit("a")), act(verify("l1")), act(verify("l2"))], [act(edit("b"))] * 9]
        self.tree(branch_factor=2, max_turns=2, max_depth=1)
        self.assertEqual([node["segment"]["fold_reason"] for node in self.nodes().values()], ["max_steps"] * 2)
        self.assertEqual(self.world.trained, [])

    def test_one_failing_branch_does_not_stop_the_others(self) -> None:
        self.world.scripts = [[act(edit("a")), RuntimeError(f"HTTP 500 for {KEY}")], trial("b"), [act(rollback("exp_0"))], trial("c")]
        self.world.by_code = {"b": 0.01}
        summary = self.tree(max_depth=1)
        nodes = self.nodes()
        self.assertEqual(nodes["n_1_0"]["error"], "RuntimeError: HTTP 500 for [REDACTED]")
        self.assertEqual(nodes["n_1_0"]["segment"]["fold_reason"], "runner_error")
        self.assertEqual(nodes["n_1_2"]["segment"]["fold_reason"], "rollback")
        self.assertEqual((summary["best_node_id"], summary["failed_branches"]), ("n_1_1", 1))
        self.assert_clean()

    def test_a_fork_that_fails_is_recorded(self) -> None:
        self.world.scripts = [trial("a"), trial("b")]
        from solarevo.verifiers.workspace import WorkspaceManager

        fork = WorkspaceManager.fork_workspace

        def no_space(manager: Any, source: Any, episode_id: str, **options: Any) -> Path:
            if episode_id.endswith("n_1_0"):
                raise OSError("No space left on device")
            return fork(manager, source, episode_id, **options)

        with mock.patch.object(WorkspaceManager, "fork_workspace", no_space):
            self.tree(branch_factor=2, max_depth=1)
        self.assertEqual(self.nodes()["n_1_0"]["error"], "OSError: No space left on device")
        self.assertNotIn("segment", self.nodes()["n_1_0"])

    def test_a_tree_of_failures_is_a_failure(self) -> None:
        self.world.scripts = [[ConnectionError("refused")]] * 2
        with self.assertRaisesRegex(RuntimeError, "refused"):
            self.tree(branch_factor=2)
        self.assertEqual(len(self.nodes()), 2)
        self.assert_clean()

    def test_only_the_best_code_is_kept(self) -> None:
        self.world.scripts = [trial(name) for name in "abcd"]
        self.world.by_code = {"a": 0.01, "b": 0.05, "c": 0.02, "d": 0.03}  # the second level is worse than n_1_1
        summary = self.tree(branch_factor=2, keep_mutable=True)
        kept = self.runs / "t/artifacts/exp_m6"
        self.assertEqual((summary["best_node_id"], summary["artifact_path"]), ("n_1_1", str(kept.resolve())))
        self.assertEqual((kept / "transformer_models.py").read_text(), code("b"))
        self.assertEqual(sorted(os.listdir(self.runs)), ["baseline_cache", "t", "tree_trace.jsonl"])
        self.assertEqual(os.listdir(self.runs / "t"), ["artifacts"])

    def test_the_original_code_is_kept_if_nothing_is_better(self) -> None:
        self.world.scripts = [trial("a"), trial("b")]
        self.tree(branch_factor=2, keep_mutable=True)
        self.assertIn("dropout = 0.1", (self.runs / "t/artifacts/exp_m6/transformer_models.py").read_text())

    def test_one_training_per_gpu(self) -> None:
        self.world.pause = 0.03
        for gpus, devices in (((), {None}), (("0", "1"), {"0", "1"})):
            with self.subTest(gpus):
                self.world.client_configs.clear()
                self.world.l2_configs.clear()
                self.world.most_active.clear()
                self.world.scripts = [trial(name) for name in "abcd"]
                self.tree(max_depth=1, gpus=list(gpus), tree_id=f"t{len(gpus)}")
                self.assertEqual({config.cuda_visible_devices for config in self.world.l2_configs}, devices)
                self.assertEqual(set(self.world.most_active.values()), {1})

    def test_temperature_and_request_view_of_the_branches(self) -> None:
        reads = [act(call("read_code", path=MODEL_REL, start_line=1, end_line=1))] * 3
        self.world.scripts = [[*reads, *trial("a")], trial("b")]
        self.tree(branch_factor=2, max_depth=1, branch_temperature=0.8, request_params={"max_tokens": 9}, compact_tool_history=True)
        self.assertEqual([config.request_params for config in self.world.client_configs], [{"max_tokens": 9, "temperature": 0.8}] * 2)
        self.assertTrue(any('"compacted":true' in message["content"] for messages in self.world.requests for message in messages))
        self.assertNotIn("compacted", self.out.read_text())
        self.assertIs(self.record()["compact_tool_history"], True)

    def test_interrupt_leaves_a_trace_and_no_workspace(self) -> None:
        stop = threading.Event()
        self.world.scripts = [trial("a"), trial("b")]
        self.world.on_l2 = lambda workspace: stop.set()
        config = TreeSearchConfig.from_mapping({**self.config, "branch_factor": 2, "branch_workers": 1})
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            run_tree(config, self.world.components(), api_key=KEY, stop=stop)
        self.assertEqual(self.nodes()["n_1_0"]["delta_gain"], 0.0)
        self.assert_clean()


    def test_a_branch_that_waits_for_the_gpu_does_not_train_after_an_interrupt(self) -> None:
        stop = threading.Event()

        def interrupt(workspace: Path) -> None:
            time.sleep(0.3)  # the other branch reaches the queue meanwhile
            stop.set()

        self.world.scripts, self.world.on_l2 = [trial("a"), trial("b")], interrupt
        config = TreeSearchConfig.from_mapping({**self.config, "branch_factor": 2, "max_depth": 1})
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            run_tree(config, self.world.components(), api_key=KEY, stop=stop)
        self.assertEqual(len(self.world.trained), 1)
        self.assert_clean()


class TestHints(TreeCase):
    """With diagnoses and a knowledge base, as in a real episode."""

    def setUp(self) -> None:
        super().setUp()
        source = self.root / "papers.jsonl"
        source.write_text("".join(json.dumps(paper) + "\n" for paper in PAPERS), encoding="utf-8")
        self.kb = self.root / "kb"
        build_kb([source], self.kb)
        summary = with_regime("cloudy_ramp", ramp_lag_steps=3, shift_share_pct=40)

        def callback(ctx: Any, **options: Any) -> Any:
            after = {"summary": with_regime("cloudy_ramp", nrmse_pct=11.0, ramp_lag_steps=3, shift_share_pct=40)}
            return lambda node, details: ctx.diagnoses.__setitem__(node.exp_id, after)

        module = SimpleNamespace(build_diagnosis=lambda *a, **k: {"summary": summary}, make_l2_diagnosis_callback=callback, __file__=DIAGNOSE_FILE)
        patcher = mock.patch("solarevo.tree.runner._diagnosis_module", return_value=module)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.world.baseline_result["pred_parquet_path"] = self.root / "predictions.parquet"
        self.world.scripts = [trial(name) for name in "abcdefgh"]
        self.world.by_code = {"a": 0.02, "b": 0.01, "c": 0.04, "d": 0.03}

    def items(self, node: Dict[str, Any]) -> List[str]:
        return [item["id"] for item in node["segment"]["external_hints_meta"]["items"]]

    def test_siblings_get_the_same_papers_and_the_best_path_is_credited(self) -> None:
        self.tree(branch_factor=2, paper_kb=str(self.kb), paper_outcomes="write")
        nodes = self.nodes()
        for depth in (1, 2):
            layer = [node for node in nodes.values() if node["depth"] == depth]
            self.assertEqual(len({node["prompt_sha256"] for node in layer}), 1)
            self.assertEqual(len({tuple(self.items(node)) for node in layer}), 1)
        self.assertIn("ramp:-1.00", nodes["n_1_0"]["slice_effect"])
        self.assertEqual(self.record()["best_node_id"], "n_2_0")
        outcomes = [json.loads(line) for line in (self.kb / "paper_outcomes.jsonl").read_text().splitlines()]
        self.assertEqual({outcome["exp_id"] for outcome in outcomes}, {"exp_1", "exp_2"})
        self.assertAlmostEqual(sum(outcome["delta_gain"] for outcome in outcomes), 0.04, places=5)
        self.assertTrue(OutcomeLedger(self.kb / "paper_outcomes.jsonl").summary())

    def test_outcomes_are_written_only_when_asked_for(self) -> None:
        for number, settings in enumerate(({"paper_outcomes": "read"}, {"paper_outcomes": "write", "split_group": "dev"},
                                           {"paper_outcomes": "write", "mode": "inference_funnel"})):
            self.world.client_configs.clear()
            self.tree(branch_factor=2, paper_kb=str(self.kb), tree_id=f"t{number}", **settings)
            self.assertFalse((self.kb / "paper_outcomes.jsonl").exists())

    def test_paths_of_a_beam_do_not_share_the_state_of_the_hints(self) -> None:
        """Only the setback asks for new papers; the other path, which is prepared first, must not use up its turn."""
        self.world.by_code = {"a": 0.001, "b": -0.03}
        self.tree(branch_factor=2, beam_width=2, expand_on_no_gain=True, paper_kb=str(self.kb), max_total_l2_runs=9)
        nodes = self.nodes()
        first, left, right = (self.items(nodes[name]) for name in ("n_1_0", "n_2_0", "n_2_2"))
        self.assertEqual((nodes["n_2_0"]["parent_node_id"], nodes["n_2_2"]["parent_node_id"]), ("n_1_0", "n_1_1"))
        self.assertEqual(first, left)
        self.assertFalse(set(first) & set(right))


class TestInferenceFunnel(TreeCase):
    def funnel(self, **settings: Any) -> Dict[str, Any]:
        return self.tree(mode="inference_funnel", **{"max_depth": 1, **settings})

    def test_only_the_best_candidates_are_trained(self) -> None:
        self.world.scripts = [BAD, *(trial(name, region="loss_head") for name in "aab"), trial("c", region="norm_embed")]
        self.world.by_code = {"a": 0.01, "c": 0.02}
        alive: List[List[str]] = []
        self.world.on_l2 = lambda workspace: alive.append(sorted(path.parent.name for path in self.workspaces()))
        summary = self.funnel(candidate_patches=5, eval_top_k=2)
        self.assertEqual(sorted(self.world.trained), ["a", "c"])  # not the broken one, the copy, or the second for the same region
        self.assertEqual(alive[0], ["t", "t.n_1_1", "t.n_1_4"])
        record, nodes = self.record(), self.nodes()
        self.assertEqual((record["mode"], record["candidate_patches"], record["eval_top_k"], record["total_l2_runs"]), ("inference_funnel", 5, 2, 2))
        self.assertFalse({"branch_factor", "beam_width"} & set(record))
        self.assertEqual({name: node["segment"]["fold_reason"] for name, node in nodes.items()},
                         {"n_1_0": "l1_exhausted", "n_1_1": "l2_result", "n_1_2": "not_selected", "n_1_3": "not_selected", "n_1_4": "l2_result"})
        self.assertIs(nodes["n_1_2"]["l1_passed"], True)
        self.assertEqual(summary["best_node_id"], "n_1_4")
        self.assert_clean()

    def test_the_winner_starts_the_next_level(self) -> None:
        self.world.scripts = [trial(name) for name in "abcd"]
        self.world.by_code = {"a": 0.01, "b": 0.02, "c": 0.05, "d": 0.04}
        self.funnel(max_depth=2, candidate_patches=2, eval_top_k=2)
        self.assertEqual({node["parent_node_id"] for node in self.nodes().values() if node["depth"] == 2}, {"n_1_1"})
        self.assertEqual(self.record()["best_node_id"], "n_2_0")

    def test_action_types_differ_before_regions_repeat(self) -> None:
        self.world.scripts = [trial("a", region="loss_head"), trial("b", region="loss_head"), trial("c", region="loss_head", action_type="Follow-up")]
        self.funnel(eval_top_k=2)
        self.assertEqual(sorted(self.world.trained), ["a", "c"])

    def test_l2_in_the_same_turn_as_l1_waits_too(self) -> None:
        self.world.scripts = [[act(edit("a"), verify("l1"), verify("l2"))], [act(edit("b"), verify("l2"), verify("l1"), verify("l2"))]]
        self.world.by_code = {"a": 0.01, "b": 0.02}
        self.funnel(candidate_patches=2, eval_top_k=1)
        self.assertEqual(self.world.trained, ["a"])
        self.assertEqual([node["segment"]["fold_reason"] for node in self.nodes().values()], ["l2_result", "not_selected"])

    def test_candidates_without_a_change_are_not_trained(self) -> None:
        self.world.scripts = [[act(verify("l2", exp_id="exp_0"))], [act(edit("a")), RuntimeError("down")], trial("b")]
        self.funnel(eval_top_k=3)
        self.assertEqual((self.world.trained, self.record()["total_l2_runs"]), (["b"], 1))

    def test_a_retest_does_not_wait_for_the_selection(self) -> None:
        self.world.scripts = [trial("a"), trial("b"), [act(verify("l2")), *trial("c")], [act(verify("l2"), edit("d"), verify("l1"), verify("l2"))]]
        self.world.by_code = {"a": 0.01, "c": 0.02, "d": 0.03}
        self.funnel(max_depth=2, candidate_patches=2, eval_top_k=2)
        self.assertEqual(sorted(self.world.trained), ["a", "b", "c", "d"])
        nodes = self.nodes()
        for name in ("n_2_0", "n_2_1"):
            self.assertIn("ALREADY_SCORED", nodes[name]["segment"]["messages"][3]["content"])
            self.assertEqual(nodes[name]["segment"]["fold_reason"], "l2_result")

    def test_tuning_is_a_candidate(self) -> None:
        tune = [act(verify("l2_hpo", hpo_space={"train.lr": [1e-4, 2e-4]}))]
        self.world.scripts = [tune, tune, trial("a")]
        self.funnel(eval_top_k=3)
        self.assertEqual((len(self.world.hpo_configs), self.world.trained), (1, ["a"]))
        self.assertEqual(self.record()["total_hpo_runs"], 1)

    def test_l2_limit(self) -> None:
        self.world.scripts = [trial(name) for name in "abc"]
        self.funnel(eval_top_k=3, max_total_l2_runs=1)
        self.assertEqual(len(self.world.trained), 1)


class TestCommandLine(TreeCase):
    def test_run_tree(self) -> None:
        self.world.scripts = [trial("a"), trial("b"), [act(edit("c")), RuntimeError(f"key {KEY}")], trial("d")]
        self.world.by_code = {"b": 0.02}
        seen: List[Optional[str]] = []
        self.world.on_l2 = lambda workspace: seen.append(os.environ.get("OPENAI_API_KEY"))
        self.config.pop("tree_id")
        config = {"episode": self.config, "max_depth": 5, "tree_id": "t"}
        out = self.root / "elsewhere/tree.jsonl"
        code_, stdout, err = self.cli(
            "run-tree", "--config", self.write("tree.yaml", config), "--max-depth", "1", "--branch-factor", "4", "--beam-width", "2",
            "--max-total-l2", "3", "--workers", "2", "--gpus", "0,1", "--branch-temperature", "0.7", "--tree-out", str(out),
            "--station-id", "s9", "--no-include-code-outline", "--keep-mutable")
        self.assertEqual(code_, 0, err)
        (line,) = stdout.splitlines()
        summary = json.loads(line)
        self.assertEqual((summary["tree_id"], summary["best_node_id"], summary["tree_path"]), ("t", "n_1_1", str(out)))
        text = out.read_text()
        self.assertNotIn("null", text)
        self.assertNotIn(KEY, text + stdout + err)
        self.assertNotIn("Code outline", text)
        record = json.loads(text)
        self.assertEqual((record["station_id"], record["max_depth"], record["beam_width"], len(record["nodes"])), ("s9", 1, 2, 4))
        self.assertEqual((seen, os.environ["OPENAI_API_KEY"]), ([None] * 3, KEY))
        self.assertEqual(self.world.client_configs[0].request_params, {"temperature": 0.7})

    def test_funnel_options_override_a_flat_file(self) -> None:
        self.world.scripts = [trial("a"), trial("b")]
        code_, _, err = self.cli("run-tree", "--config", self.write("tree.yaml", self.config), "--tree-mode", "inference_funnel",
                                 "--candidate-patches", "2", "--eval-top-k", "1", "--max-depth", "1", "--compact-tool-history")
        self.assertEqual(code_, 0, err)
        self.assertEqual((self.record()["mode"], len(self.world.trained)), ("inference_funnel", 1))

    def test_exit_codes(self) -> None:
        path = self.write("tree.yaml", self.config)
        for arguments, message in ((["--branch-factor", "1"], "branch_factor"), (["--gpus", ";"], "gpus")):
            code_, _, err = self.cli("run-tree", "--config", path, *arguments)
            self.assertEqual(code_, 2)
            self.assertIn(message, err)
        self.world.scripts = [[RuntimeError(f"bad {KEY}")]] * 4
        code_, stdout, err = self.cli("run-tree", "--config", path)
        self.assertEqual((code_, stdout), (1, ""))
        self.assertIn("bad [REDACTED]", err)
        self.assertNotIn(KEY, err)

    def test_new_switches_of_a_single_episode(self) -> None:
        code_, _, err = self.cli("run", "--config", self.write("e.yaml", {k: v for k, v in self.config.items() if k != "tree_id"}),
                                 "--no-include-code-outline", "--compact-tool-history")
        self.assertEqual(code_, 1)  # this world has no script, so the first request fails; the trace is written nevertheless
        self.assertNotIn("Code outline", self.trace.read_text())
        self.assertIs(self.records()[0]["compact_tool_history"], True)


if __name__ == "__main__":
    unittest.main()
