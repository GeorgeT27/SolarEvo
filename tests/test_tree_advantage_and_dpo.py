"""Training data from tree traces: advantages, preference pairs and SFT samples. Offline, without a GPU."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional

from runtime_fixtures import call
from test_cli import CliCase
from test_tree_runner import BAD, TreeCase, trial

from solarevo.autoresearch.research_context import ResearchContext
from solarevo.runtime.external_hints import wrap_block
from solarevo.runtime.messages import prompt_sha256, tools_schema_version
from solarevo.runtime.sft_export import convert_trace_file
from solarevo.tools import OPENAI_TOOL_SCHEMAS
from solarevo.tree import (
    TreeNode,
    TreeRecord,
    compute_tree_advantages,
    convert_tree_file,
    default_leaf_reward,
    pair_score,
    tree_to_dpo_pairs,
)

HINTS = {"items": [{"id": "p1", "title": "Exogenous Variable Transformer"}]}


def turn(name: str, *, why: str = "because", arguments: Optional[str] = None) -> List[Dict[str, Any]]:
    tool_call = call("apply_patch", hypothesis=f"Variant {name}.")
    if arguments is not None:
        tool_call["function"]["arguments"] = arguments
    return [
        {"role": "assistant", "reasoning": why, "content": "", "tool_calls": [tool_call], "loss_mask": 1},
        {"role": "tool", "tool_call_id": tool_call["id"], "content": '{"ok":true}', "loss_mask": 0},
    ]


def make_node(name: str, gain: Optional[float] = None, *, parent: str = "root", l1: Optional[bool] = True, tag: Optional[str] = None,
              kind: str = "arch", fold: str = "l2_result", total: Optional[float] = None, hints: Optional[Dict[str, Any]] = None,
              why: str = "because", turns: Optional[List[Dict[str, Any]]] = None, **extra: Any) -> Dict[str, Any]:
    """A node as in the trace. All siblings have the exp_id ``exp_1``, as they do in reality."""
    depth = int(name.split("_")[1])
    user = (wrap_block("Exogenous Variable Transformer: attend to covariates.") + "\n\n" if hints else "") + f"Children of {parent}."
    messages = [{"role": "system", "content": "sys", "loss_mask": 0}, {"role": "user", "content": user, "loss_mask": 0},
                *(turn(name, why=why) if turns is None else turns)]
    total = gain if total is None else total
    segment = {"trial_index": depth, "exp_id": f"exp_{depth}", "fold_reason": fold, "messages": messages, "failure_tag": tag,
               "delta_gain": total, "trial_kind": kind, "external_hints_meta": hints}
    node = {"node_id": name, "parent_node_id": parent, "depth": depth, "sibling_group_id": f"{parent}:d{depth}",
            "prompt_sha256": prompt_sha256(messages), "parent_exp_id": f"exp_{depth - 1}", "exp_id": f"exp_{depth}", "l1_passed": l1,
            "delta_gain": total, "marginal_gain": gain, "segment": {k: v for k, v in segment.items() if v is not None}, **extra}
    return {k: v for k, v in node.items() if v is not None}


def l1_failure(name: str, **options: Any) -> Dict[str, Any]:
    return make_node(name, l1=False, tag="L1_SYNTAX_SHAPE", fold="l1_exhausted", **options)


def make_tree(*nodes: Dict[str, Any], tree_id: str = "t", **extra: Any) -> Dict[str, Any]:
    return {"trace_schema_version": "solarevo-tree/1", "tools_schema_version": tools_schema_version(OPENAI_TOOL_SCHEMAS), "tree_id": tree_id,
            "mode": "rollout_tree", "station_id": "s1", "split_group": "held_in", "model": "teacher", "significance_delta": 0.002,
            "best_node_id": "root", "best_exp_id": "exp_0", "total_l2_runs": len(nodes), "total_hpo_runs": 0, "nodes": list(nodes), **extra}


EXCLUDED = [
    {"node_id": "n_1_7", "parent_node_id": "root", "depth": 1, "sibling_group_id": "root:d1", "parent_exp_id": "exp_0"},
    make_node("n_1_8", tag="BUDGET_EXHAUSTED"),
    make_node("n_1_9", fold="not_selected"),
    make_node("n_1_10", 0.5, error="RuntimeError: down"),
]


class TestAdvantage(unittest.TestCase):
    def rewards(self, **values: float) -> Any:
        return lambda node, path, tree: values[node["node_id"]]

    def by_id(self, trees: List[Any], **options: Any) -> Dict[str, Any]:
        return {item.node_id: item for item in compute_tree_advantages(trees, **options).items}

    def test_values_and_advantages_match_a_calculation_by_hand(self) -> None:
        tree = make_tree(make_node("n_1_0", 0.01), make_node("n_1_1", 0.0), make_node("n_2_0", 0.01, parent="n_1_0"),
                         make_node("n_2_1", 0.02, parent="n_1_0"), make_node("n_2_2", 0.0, parent="n_1_0"))
        reward = self.rewards(n_1_1=0.0, n_2_0=1.0, n_2_1=5.0, n_2_2=0.0)
        batch = compute_tree_advantages([tree], leaf_reward_fn=reward, parent_backup="child_mean")
        items = {item.node_id: item for item in batch.items}
        self.assertEqual([item.node_id for item in batch.items], ["n_1_0", "n_1_1", "n_2_0", "n_2_1", "n_2_2"])  # the parent only once
        self.assertEqual({item.weight for item in batch.items}, {1.0})
        self.assertFalse(batch.is_zero_variance_group)
        # V = 2, 0, 1, 5, 0; mean 1.6. Sibling means: 1 and 2.
        for name, value, everywhere, local in (("n_1_0", 2, 0.4, 1), ("n_1_1", 0, -1.6, -1), ("n_2_0", 1, -0.6, -1), ("n_2_1", 5, 3.4, 3),
                                               ("n_2_2", 0, -1.6, -2)):
            item = items[name]
            for found, wanted in ((item.value, value), (item.global_advantage, everywhere), (item.local_advantage, local),
                                  (item.advantage, everywhere + 0.5 * local)):
                self.assertAlmostEqual(found, wanted)
        by_depth = self.by_id([tree], leaf_reward_fn=reward, parent_backup="child_mean", global_scope="depth", local_weight=0)
        self.assertAlmostEqual(by_depth["n_1_0"].advantage, 1.0)
        self.assertAlmostEqual(by_depth["n_2_1"].advantage, 3.0)
        scaled = self.by_id([tree], leaf_reward_fn=reward, parent_backup="child_mean", normalize_std=True)
        self.assertAlmostEqual(scaled["n_1_0"].local_advantage, 1.0, places=6)
        self.assertAlmostEqual(scaled["n_1_0"].global_advantage, 0.4 / 3.44 ** 0.5, places=6)

    def test_a_parent_keeps_what_it_earned_and_shares_in_better_children(self) -> None:
        def values(**options: Any) -> List[float]:
            tree = make_tree(make_node("n_1_0", 0.01), make_node("n_1_1", 0.01), make_node("n_2_0", 0.01, parent="n_1_0"),
                             make_node("n_2_1", 0.01, parent="n_1_0"), make_node("n_2_2", 0.01, parent="n_1_1"))
            items = self.by_id([tree], leaf_reward_fn=self.rewards(n_1_0=2.0, n_1_1=2.0, n_2_0=3.0, n_2_1=5.0, n_2_2=-2.0), **options)
            return [items[name].value for name in ("n_1_0", "n_1_1")]

        self.assertEqual(values(), [3.0, 2.0])  # 2 + 0.5 * (4 - 2); a failed child takes nothing away
        self.assertEqual(values(child_weight=0.25), [2.5, 2.0])
        self.assertEqual(values(child_weight=0), [2.0, 2.0])
        self.assertEqual(values(child_weight=1), [4.0, 2.0])
        self.assertEqual(values(parent_backup="child_mean"), [4.0, -2.0])

    def test_values_are_passed_up_through_several_levels(self) -> None:
        tree = make_tree(make_node("n_1_0", 0.01), make_node("n_2_0", 0.01, parent="n_1_0"), make_node("n_3_0", 0.01, parent="n_2_0"))
        items = self.by_id([tree], leaf_reward_fn=self.rewards(n_1_0=0.0, n_2_0=1.0, n_3_0=5.0))
        self.assertEqual([items[name].value for name in ("n_1_0", "n_2_0", "n_3_0")], [1.5, 3.0, 5.0])

    def test_no_inversion_in_the_tree_of_the_end_to_end_run(self) -> None:
        """The winner of level 1 was expanded into a retest and a failure, the loser was not expanded."""
        retest = make_node("n_2_0", parent="n_1_0", total=0.055)
        retest["exp_id"] = retest["segment"]["exp_id"] = "exp_1"
        self.assertNotIn("marginal_gain", retest)
        for mark in ({}, {"is_retest": True}):  # traces from before the mark are recognised by their exp_id
            tree = make_tree(make_node("n_1_0", 0.055), make_node("n_1_1", 0.0), {**retest, **mark}, l1_failure("n_2_1", parent="n_1_0"))
            items = self.by_id([tree])
            self.assertAlmostEqual(items["n_1_0"].value, 4.95)
            for part in ("advantage", "global_advantage", "local_advantage"):
                self.assertGreater(getattr(items["n_1_0"], part), 0.0)
                self.assertLess(getattr(items["n_1_1"], part), 0.0)
            self.assertEqual(items["n_2_0"].value, -2.0)  # the retest itself is punished
            self.assertLess(items["n_2_0"].advantage, 0.0)

    def test_retests_do_not_count_for_the_parent(self) -> None:
        tree = make_tree(make_node("n_1_0", 0.01), make_node("n_2_0", 0.01, parent="n_1_0"),
                         make_node("n_2_1", parent="n_1_0", is_retest=True), make_node("n_1_1", 0.01),
                         make_node("n_2_2", parent="n_1_1", is_retest=True))
        reward = self.rewards(n_1_0=1.0, n_2_0=3.0, n_2_1=9.0, n_1_1=1.0, n_2_2=9.0)
        for backup, expected in (("floored_blend", 2.0), ("child_mean", 3.0)):
            items = self.by_id([tree], leaf_reward_fn=reward, parent_backup=backup)
            self.assertEqual((items["n_1_0"].value, items["n_1_1"].value, items["n_2_1"].value), (expected, 1.0, 9.0))

    def test_nodes_are_told_apart_by_tree_and_node(self) -> None:
        trees = [make_tree(make_node("n_1_0", 0.01), make_node("n_1_1", 0.0), tree_id=name) for name in "ab"]
        reward = lambda node, path, tree: float(tree["tree_id"] == "a") * 4 + float(node["node_id"] == "n_1_0")  # noqa: E731
        items = {(item.tree_id, item.node_id): item for item in compute_tree_advantages(trees, leaf_reward_fn=reward).items}
        self.assertEqual(len(items), 4)
        self.assertAlmostEqual(items["a", "n_1_0"].global_advantage, 2.5)
        self.assertAlmostEqual(items["a", "n_1_0"].local_advantage, 0.5)  # siblings of its own tree only
        with self.assertRaisesRegex(ValueError, "tree_id"):
            compute_tree_advantages([trees[0], trees[0]])

    def test_no_variance(self) -> None:
        same = make_tree(make_node("n_1_0", 0.01), make_node("n_1_1", 0.01))
        for normalize in (False, True):
            batch = compute_tree_advantages([same], normalize_std=normalize)
            self.assertTrue(batch.is_zero_variance_group)
            self.assertEqual([item.advantage for item in batch.items], [0.0, 0.0])
        close = make_tree(make_node("n_1_0", 0.001), make_node("n_1_1", 0.001 + 1e-9))
        self.assertEqual([item.advantage for item in compute_tree_advantages([close], normalize_std=True).items], [0.0, 0.0])
        only = compute_tree_advantages([make_tree(make_node("n_1_0", 0.01))], normalize_std=True)
        self.assertEqual((only.items[0].advantage, only.is_zero_variance_group), (0.0, True))
        self.assertTrue(compute_tree_advantages([]).is_zero_variance_group)

    def test_truncated_nodes_are_no_negative_examples(self) -> None:
        batch = compute_tree_advantages([make_tree(make_node("n_1_0", 0.01), make_node("n_1_1", 0.0), *EXCLUDED)])
        self.assertEqual([item.node_id for item in batch.items], ["n_1_0", "n_1_1"])
        self.assertEqual(batch.excluded_nodes, [("t", "n_1_7"), ("t", "n_1_8"), ("t", "n_1_9"), ("t", "n_1_10")])

    def test_a_parent_whose_children_are_all_excluded_is_a_leaf(self) -> None:
        tree = make_tree(make_node("n_1_0", 0.01), make_node("n_1_1", 0.0), make_node("n_2_0", parent="n_1_0", tag="BUDGET_EXHAUSTED"))
        items = self.by_id([tree], leaf_reward_fn=self.rewards(n_1_0=3.0, n_1_1=1.0))
        self.assertEqual(items["n_1_0"].value, 3.0)

    def test_marginal_gain_as_local_signal(self) -> None:
        tree = make_tree(make_node("n_1_0", 0.01), make_node("n_1_1", 0.03), l1_failure("n_1_2"),
                         make_node("n_1_3", 0.5, regression_guard_triggered=True))
        items = self.by_id([tree], local_signal="marginal_gain")
        self.assertAlmostEqual(items["n_1_1"].local_advantage, 0.03 - 0.04 / 3)
        self.assertAlmostEqual(items["n_1_3"].local_advantage, -0.04 / 3)
        self.assertEqual(items["n_1_2"].local_advantage, 0.0)  # it has no gain to compare; the global advantage punishes it
        self.assertLess(items["n_1_2"].global_advantage, 0.0)

    def test_what_is_refused(self) -> None:
        node, other = make_node("n_1_0", 0.01), make_node("n_1_1", 0.0)
        for tree, message in (
            (make_tree(node, mode="inference_funnel"), "inference_funnel"),
            (make_tree(node, trace_schema_version="solarevo-trace/1"), "solarevo-trace/1"),
            (make_tree(node, compact_tool_history=True), "allow_compacted"), (make_tree(node, {**other, "prompt_sha256": "x"}), "prompt_sha256"),
            (make_tree(node, node), "n_1_0"), (make_tree(make_node("n_2_0", 0.1, parent="n_1_5")), "n_1_5"),
            (make_tree({**node, "parent_node_id": "n_1_0"}), "n_1_0"),
        ):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                compute_tree_advantages([tree])
        self.assertEqual(len(compute_tree_advantages([make_tree(node, compact_tool_history=True)], allow_compacted=True).items), 1)
        excluded = {**EXCLUDED[1], "prompt_sha256": "x"}
        self.assertEqual(len(compute_tree_advantages([make_tree(node, other, excluded)]).items), 2)
        for options in ({"global_scope": "tree"}, {"local_signal": "delta"}, {"leaf_reward_fn": lambda *_: float("nan")},
                        {"parent_backup": "max"}, {"child_weight": -0.1}, {"child_weight": 1.1}, {"child_weight": float("nan")}):
            with self.subTest(options), self.assertRaises(ValueError):
                compute_tree_advantages([make_tree(node)], **options)

    def test_records_of_the_runner_are_accepted(self) -> None:
        raw = make_node("n_1_0", 0.01)
        node = TreeNode(**{k: v for k, v in raw.items() if k != "sibling_group_id"})
        record = TreeRecord(tools_schema_version="x", tree_id="t", mode="rollout_tree", base_model="m6", station_id="s", split_group="held_in",
                            model="m", policy="base", prompt_version="p", significance_delta=0.002, max_depth=1, best_node_id="n_1_0",
                            best_exp_id="exp_1", best_delta_gain=0.01, total_l2_runs=1, total_hpo_runs=0, nodes=[node])
        self.assertEqual(compute_tree_advantages([record]).items, compute_tree_advantages([make_tree(raw)]).items)

    def test_no_training_framework_is_imported(self) -> None:
        script = "import sys, solarevo.tree.advantage; print(sorted({'torch', 'verl', 'numpy'} & set(sys.modules)))"
        done = subprocess.run([sys.executable, "-c", script], cwd=Path(__file__).parents[1], capture_output=True, text=True, check=True)
        self.assertNotIn("torch", done.stdout)
        self.assertNotIn("verl", done.stdout)


class TestLeafReward(unittest.TestCase):
    def reward(self, *path: Dict[str, Any], **tree: Any) -> float:
        return default_leaf_reward(path[-1], list(path), make_tree(*path, **tree))

    def test_mechanism_before_tuning(self) -> None:
        first = make_node("n_1_0", 0.004)  # 2 significance thresholds
        tuned = make_node("n_2_0", 0.002, parent="n_1_0", kind="hpo")
        self.assertAlmostEqual(self.reward(first), 2 - 0.05)
        self.assertAlmostEqual(self.reward(first, tuned), 2 + 0.65 * 1 - 0.05 - 0.1)
        only = make_node("n_1_0", 0.002, kind="hpo")
        self.assertAlmostEqual(self.reward(only), 0.20 * 1 - 0.1)
        self.assertGreater(self.reward(first), self.reward(make_node("n_1_0", 0.004, kind="hpo")))

    def test_repeated_tuning_gets_more_expensive(self) -> None:
        path = [make_node(f"n_{depth}_0", 0.0, parent=f"n_{depth - 1}_0", kind="hpo") for depth in (1, 2, 3)]
        self.assertAlmostEqual(self.reward(*path), -0.1 * (1 + 1.5 + 1.5 ** 2))

    def test_gains_are_clipped(self) -> None:
        self.assertAlmostEqual(self.reward(make_node("n_1_0", 9.0)), 5 - 0.05)
        self.assertAlmostEqual(self.reward(make_node("n_1_0", -9.0)), -1 - 0.05)

    def test_doubtful_gains_count_as_none(self) -> None:
        for doubtful in (make_node("n_1_0", 0.5, regression_guard_triggered=True), make_node("n_1_0", 0.5, tag="UNCONFIRMED_NOISE")):
            self.assertAlmostEqual(self.reward(doubtful), -0.05)

    def test_failures_are_worse_than_any_score(self) -> None:
        for failed in (l1_failure("n_1_0"), make_node("n_1_0", tag="L1_NAN_BUDGET"), make_node("n_1_0", l1=None, fold="no_tool_call"),
                       make_node("n_1_0", 0.05, l1=False)):
            self.assertEqual(self.reward(failed), -2.0)
        self.assertLess(-2.0, self.reward(make_node("n_1_0", -9.0)))
        self.assertEqual(self.reward(make_node("n_1_0", 0.05), l1_failure("n_2_0", parent="n_1_0")), -2.0)


class TestPairs(unittest.TestCase):
    def pairs(self, *nodes: Dict[str, Any], **options: Any) -> List[tuple[str, str]]:
        found = tree_to_dpo_pairs(make_tree(*nodes), **options)
        return [(pair["metadata"]["chosen_node_id"], pair["metadata"]["rejected_node_id"]) for pair in found]

    def test_scores(self) -> None:
        for node, score in (
            (make_node("n_1_0", 0.01), 0.01), (l1_failure("n_1_0"), -1.0), (make_node("n_1_0", tag="L1_NAN_BUDGET"), -0.5),
            (make_node("n_1_0", 0.01, regression_guard_triggered=True), -0.01), (make_node("n_1_0", 0.01, tag="UNCONFIRMED_NOISE"), -0.01),
            (make_node("n_1_0", -0.02, tag="BOARD_REGRESSION"), -0.03), (make_node("n_1_0", fold="rollback"), None),
            *((node, None) for node in EXCLUDED),
        ):
            with self.subTest(node["node_id"], score=score):
                self.assertEqual(pair_score(node), score)

    def test_best_against_worst_score_and_against_a_broken_patch(self) -> None:
        nodes = [make_node("n_1_0", 0.01), make_node("n_1_1", 0.03), make_node("n_1_2", -0.02), l1_failure("n_1_3"), l1_failure("n_1_4"), *EXCLUDED]
        self.assertEqual(self.pairs(*nodes), [("n_1_1", "n_1_2"), ("n_1_1", "n_1_3")])
        self.assertEqual(self.pairs(*nodes, max_pairs_per_group=1), [("n_1_1", "n_1_2")])
        self.assertEqual(self.pairs(*nodes, max_pairs_per_group=9), [("n_1_1", name) for name in ("n_1_2", "n_1_3", "n_1_0", "n_1_4")])
        self.assertEqual(self.pairs(nodes[0], nodes[1]), [("n_1_1", "n_1_0")])
        self.assertEqual(self.pairs(nodes[0], nodes[3], nodes[4]), [("n_1_0", "n_1_3"), ("n_1_0", "n_1_4")])

    def test_margin(self) -> None:
        close = [make_node("n_1_0", 0.010), make_node("n_1_1", 0.0085)]
        self.assertEqual(self.pairs(*close), [])
        self.assertEqual(self.pairs(*close, min_margin=0.001), [("n_1_0", "n_1_1")])
        self.assertEqual(self.pairs(make_node("n_1_0", 0.009), make_node("n_1_1", 0.007)), [("n_1_0", "n_1_1")])  # 0.002 despite rounding
        noisy = make_tree(make_node("n_1_0", 0.012), make_node("n_1_1", 0.01), significance_delta=0.005)
        self.assertEqual(tree_to_dpo_pairs(noisy), [])

    def test_doubtful_results_are_never_chosen(self) -> None:
        for extra in ({"regression_guard_triggered": True}, {"tag": "UNCONFIRMED_NOISE"}, {"tag": "BOARD_REGRESSION"}):
            self.assertEqual(self.pairs(make_node("n_1_0", 0.5, **extra), l1_failure("n_1_1")), [])
            self.assertEqual(self.pairs(make_node("n_1_0", 0.5, **extra), make_node("n_1_1", 0.01)), [("n_1_1", "n_1_0")])

    def test_only_siblings_with_the_same_prompt(self) -> None:
        cousins = [make_node("n_1_0", 0.03), make_node("n_1_1", 0.0),
                   make_node("n_2_0", 0.05, parent="n_1_0"), make_node("n_2_1", -0.05, parent="n_1_1")]
        self.assertEqual(self.pairs(*cousins), [("n_1_0", "n_1_1")])
        other_text = {**make_node("n_1_1", 0.0, parent="n_1_9"), "sibling_group_id": "root:d1", "parent_node_id": "root",
                      "prompt_sha256": make_node("n_1_0")["prompt_sha256"]}
        with self.assertLogs("solarevo.tree.dpo_export", "WARNING") as logs:
            self.assertEqual(self.pairs(make_node("n_1_0", 0.03), {**make_node("n_1_1", 0.0), "prompt_sha256": "x"}), [])
            self.assertEqual(self.pairs(make_node("n_1_0", 0.03), other_text), [])
        self.assertIn("root:d1", logs.output[0])

    def test_format(self) -> None:
        nodes = [make_node("n_1_0", 0.01, turns=turn("bad", arguments="{") + turn("n_1_0")), l1_failure("n_1_1")]
        (pair,) = tree_to_dpo_pairs(make_tree(*nodes))
        self.assertEqual([message["role"] for message in pair["prompt"]], ["system", "user"])
        self.assertEqual([message["role"] for message in pair["chosen"]], ["assistant", "tool"])
        self.assertEqual(pair["chosen"][0]["content"], "<think>\nbecause\n</think>\n\n")
        self.assertEqual(pair["rejected"][0]["tool_calls"][0]["function"]["arguments"], {"hypothesis": "Variant n_1_1."})
        self.assertEqual(pair["tools"], OPENAI_TOOL_SCHEMAS)
        metadata = pair["metadata"]
        self.assertEqual((metadata["tree_id"], metadata["station_id"], metadata["sibling_group_id"]), ("t", "s1", "root:d1"))
        self.assertEqual((metadata["chosen_score"], metadata["rejected_score"], metadata["margin"]), (0.01, -1.0, 1.01))
        self.assertNotIn("loss_mask", json.dumps(pair))
        self.assertNotIn("null", json.dumps(pair))
        (field,) = tree_to_dpo_pairs(make_tree(*nodes), reasoning_mode="field")
        self.assertEqual(field["chosen"][0]["reasoning_content"], "because")
        (dropped,) = tree_to_dpo_pairs(make_tree(*nodes), reasoning_mode="drop")
        self.assertNotIn("because", json.dumps(dropped))

    def test_a_side_without_a_usable_turn_is_replaced(self) -> None:
        empty = l1_failure("n_1_1", turns=turn("x", arguments="{"))
        self.assertEqual(self.pairs(make_node("n_1_0", 0.01), empty, l1_failure("n_1_2")), [("n_1_0", "n_1_2")])

    def test_hints_are_removed_and_references_to_them_left_out(self) -> None:
        nodes = [make_node("n_1_0", 0.03, hints=HINTS, why="The cited paper says so."), make_node("n_1_1", 0.02, hints=HINTS),
                 make_node("n_1_2", -0.02, hints=HINTS)]
        with self.assertLogs("solarevo.tree.dpo_export", "WARNING"):
            (pair,) = tree_to_dpo_pairs(make_tree(*nodes))
        self.assertEqual((pair["metadata"]["chosen_node_id"], pair["metadata"]["rejected_node_id"]), ("n_1_1", "n_1_2"))
        self.assertEqual(pair["prompt"][1]["content"], "Children of root.")
        kept = tree_to_dpo_pairs(make_tree(*nodes), hint_leaks="keep")[0]
        self.assertEqual((kept["metadata"]["chosen_node_id"], kept["metadata"]["hint_leaks"]), ("n_1_0", ["cited paper"]))
        shown = tree_to_dpo_pairs(make_tree(*nodes), strip_external_hints=False)[0]
        self.assertIn("<external_hints>", shown["prompt"][1]["content"])
        self.assertEqual(shown["metadata"]["chosen_node_id"], "n_1_0")

    def test_references_to_hints_of_an_ancestor_are_found(self) -> None:
        why = "Exogenous Variable Transformer attends to covariates."
        nodes = [make_node("n_1_0", 0.03, hints=HINTS), make_node("n_2_0", 0.02, parent="n_1_0", why=why), make_node("n_2_1", 0.0, parent="n_1_0")]
        self.assertEqual(self.pairs(*nodes), [])

    def test_other_options_and_trees_are_refused(self) -> None:
        nodes = [make_node("n_1_0", 0.01), l1_failure("n_1_1")]
        for options in ({"reasoning_mode": "x"}, {"hint_leaks": "x"}, {"max_pairs_per_group": 0}, {"min_margin": -1.0}, {"min_margin": float("nan")}):
            with self.subTest(options), self.assertRaises(ValueError):
                tree_to_dpo_pairs(make_tree(*nodes), **options)
        for extra in ({"mode": "inference_funnel"}, {"compact_tool_history": True}, {"trace_schema_version": "solarevo-trace/1"},
                      {"tools_schema_version": "sha256:other"}):
            with self.subTest(extra), self.assertRaises(ValueError):
                tree_to_dpo_pairs(make_tree(*nodes, **extra))


class FileCase(CliCase):
    def setUp(self) -> None:
        super().setUp()
        self.source, self.output = self.root / "trees.jsonl", self.root / "out" / "samples.jsonl"

    def save(self, *trees: Dict[str, Any]) -> None:
        self.source.write_text("".join(json.dumps(tree) + "\n" for tree in trees), encoding="utf-8")

    def samples(self) -> List[Dict[str, Any]]:
        return [json.loads(line) for line in self.output.read_text(encoding="utf-8").splitlines()]


class TestExportDpo(FileCase):
    NODES = (make_node("n_1_0", 0.01), make_node("n_1_1", 0.0), l1_failure("n_1_2"))

    def test_file(self) -> None:
        self.save(make_tree(*self.NODES), make_tree(*self.NODES, tree_id="f", mode="inference_funnel"),
                  make_tree(*self.NODES, tree_id="c", compact_tool_history=True))
        with self.assertLogs("solarevo.tree.dpo_export", "WARNING") as logs:
            self.assertEqual(convert_tree_file(self.source, self.output), 2)
        self.assertIn("1 trees that are not rollout_tree", "\n".join(logs.output))
        self.assertIn("1 trees with compact_tool_history", "\n".join(logs.output))
        self.assertEqual({pair["metadata"]["tree_id"] for pair in self.samples()}, {"t"})
        self.assertEqual(convert_tree_file(self.source, self.output, allow_compacted=True), 4)

    def test_command(self) -> None:
        self.save(make_tree(*self.NODES))
        code, out, err = self.cli("export-dpo", str(self.source), str(self.output))
        self.assertEqual((code, out.strip()), (0, f"Wrote 2 pairs to {self.output}"), err)
        options = ["--min-margin", "0.5", "--max-pairs-per-group", "1", "--reasoning-mode", "drop", "--no-strip-external-hints", "--hint-leaks",
                   "keep", "--allow-compacted"]
        self.assertEqual(self.cli("export-dpo", str(self.source), str(self.output), *options)[0], 0)
        (pair,) = self.samples()
        self.assertEqual((pair["metadata"]["rejected_node_id"], pair["chosen"][0]["content"]), ("n_1_2", ""))

    def test_command_errors(self) -> None:
        self.save(make_tree(*self.NODES))
        before = self.source.read_text()
        link = self.root / "link.jsonl"
        link.symlink_to(self.source)
        good = [str(self.source), str(self.output)]
        for arguments in ([str(self.source), str(self.source)], [str(self.source), str(link)], [str(self.root / "absent"), str(self.output)],
                          [*good, "--max-pairs-per-group", "0"], [*good, "--min-margin", "-1"]):
            with self.subTest(arguments):
                self.assertEqual(self.cli("export-dpo", *arguments)[0], 2)
        self.assertEqual(self.source.read_text(), before)
        self.assertFalse(self.output.exists())
        self.save(make_tree(*self.NODES, trace_schema_version="solarevo-trace/1"))
        self.assertEqual(self.cli("export-dpo", str(self.source), str(self.output))[0], 1)


class TestSftOfTrees(FileCase):
    def nodes(self) -> List[Dict[str, Any]]:
        return [make_node("n_1_0", 0.01), make_node("n_1_1", 0.03, hints=HINTS), make_node("n_1_2", 0.001),
                make_node("n_1_3", 0.5, regression_guard_triggered=True), make_node("n_1_4", 0.5, tag="UNCONFIRMED_NOISE"), l1_failure("n_1_5"),
                EXCLUDED[3],
                make_node("n_2_1", -0.01, parent="n_1_1", total=0.02), make_node("n_2_0", 0.02, parent="n_1_1", total=0.05)]

    def exported(self, **options: Any) -> List[str]:
        convert_trace_file(self.source, self.output, **options)
        return [sample["metadata"]["node_id"] for sample in self.samples()]

    def test_the_best_path_in_order(self) -> None:
        self.save(make_tree(*reversed(self.nodes()), best_node_id="n_2_0", best_exp_id="exp_2"))
        self.assertEqual(self.exported(), ["n_1_1", "n_2_0"])
        first = self.samples()[0]
        self.assertNotIn("external_hints", json.dumps(first))
        self.assertEqual((first["metadata"]["episode_id"], first["metadata"]["best_exp_id"], first["loss_mask"]), ("t", "exp_2", [0, 0, 1, 0]))
        self.assertNotIn("null", json.dumps(self.samples()))

    def test_all_winning_branches(self) -> None:
        self.save(make_tree(*self.nodes(), best_node_id="n_2_0"))
        self.assertEqual(self.exported(all_winning_branches=True), ["n_1_0", "n_1_1", "n_2_1", "n_2_0"])
        code, out, err = self.cli("export-sft", str(self.source), str(self.output), "--all-winning-branches")
        self.assertEqual((code, out.strip()), (0, f"Wrote 4 samples to {self.output}"), err)

    def test_a_winner_that_cites_the_hints_of_its_parent_is_left_out(self) -> None:
        cites = make_node("n_2_0", 0.05, parent="n_1_0", why="As in the Exogenous Variable Transformer.")
        self.save(make_tree(make_node("n_1_0", 0.0, hints=HINTS), cites, best_node_id="n_2_0"))
        self.assertEqual(self.exported(all_winning_branches=True), [])
        self.assertEqual(self.exported(), ["n_1_0"])
        self.assertEqual(self.exported(all_winning_branches=True, hint_leaks="keep"), ["n_2_0"])

    def test_a_tree_without_a_gain_or_a_run_gives_nothing(self) -> None:
        self.save(make_tree(make_node("n_1_0", 0.001)))
        self.assertEqual(self.exported(), [])
        self.save(make_tree(make_node("n_1_0", 0.01), best_node_id="n_1_0", total_l2_runs=0))
        with self.assertLogs("solarevo.runtime.sft_export", "WARNING"):
            self.assertEqual(self.exported(), [])
        self.assertEqual(self.exported(drop_idle=False), ["n_1_0"])

    def test_compacted_trees_warn(self) -> None:
        self.save(make_tree(make_node("n_1_0", 0.01), best_node_id="n_1_0", compact_tool_history=True))
        with self.assertLogs("solarevo.runtime.sft_export", "WARNING") as logs:
            self.assertEqual(self.exported(), ["n_1_0"])
        self.assertIn("compact_tool_history", logs.output[0])


class TestRealTree(TreeCase):
    """The trace of the real runner goes through all three consumers."""

    def test_from_run_tree(self) -> None:
        self.world.scripts = [trial("a"), trial("b"), BAD, trial("c")]
        self.world.by_code = {"a": 0.01, "b": 0.02}
        self.tree(max_depth=1, branch_workers=1)
        self.assertEqual(len(compute_tree_advantages([self.record()]).items), 4)
        output = self.root / "out.jsonl"
        self.assertEqual(convert_tree_file(self.out, output), 2)
        pairs = [json.loads(line)["metadata"] for line in output.read_text().splitlines()]
        self.assertEqual([(pair["chosen_node_id"], pair["rejected_node_id"]) for pair in pairs], [("n_1_1", "n_1_3"), ("n_1_1", "n_1_2")])
        self.assertEqual(convert_trace_file(self.out, output), 1)
        self.assertEqual(json.loads(output.read_text())["metadata"]["node_id"], "n_1_1")


class TestClone(unittest.TestCase):
    class Source:
        def __init__(self) -> None:
            self.shown: List[str] = []
            self.index = object()

        def reset(self) -> None:
            self.shown = []

        def request(self, trigger: str, symptoms: Any) -> None:
            self.shown.append(trigger)

    def test_a_clone_has_its_own_hint_state(self) -> None:
        source = self.Source()
        context = ResearchContext(hints=source)
        source.shown.append("p1")
        clone = context.clone()
        self.assertIsInstance(clone, ResearchContext)
        clone._source.request("setback", [])
        clone._trials_seen = 3
        self.assertEqual((source.shown, clone._source.shown, context._trials_seen), (["p1"], ["p1", "setback"], 0))
        self.assertIs(clone._source.index, source.index)  # what is only read stays shared

    def test_without_hints(self) -> None:
        self.assertIsNone(ResearchContext().clone()._source)


if __name__ == "__main__":
    unittest.main()
