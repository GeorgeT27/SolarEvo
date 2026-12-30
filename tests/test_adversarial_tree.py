"""Attack surface F: siblings of a tree that fail, hang or tidy up at the same time, on a model that is not M6."""

from __future__ import annotations

import json
import threading
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from runtime_fixtures import act, rollback, verify
from stub_agent import (
    CANARY, Action, FuzzAgent, ScriptedAgent, StubAgent, WireAuditor, make_repo, model, null_keys,
    processes_in, read, tree_digest, write,
)
from test_cli import KEY, CliCase, FakeWorld

from solarevo.tree import TreeSearchConfig, run_tree

ENTRY = "forecast_backbones/exp_custom_net/net_entry.py"


def trial(gain: int) -> List[Action]:
    return [act(write(ENTRY, model(gain))), act(verify("l1")), act(verify("l2"))]


class HostileWorld(FakeWorld):
    """The n-th client is the n-th agent. The gain of a version is the number in its code, in percent."""

    def __init__(self, root: Path) -> None:
        super().__init__()
        self.root = root
        self.agents: List[StubAgent] = []
        self.started = 0
        self.scored: List[Tuple[str, str]] = []
        self.l1 = self.check  # type: ignore[assignment]

    def make_client(self, config: Any, api_key: Optional[str]) -> Any:
        with self.lock:
            agent = self.agents[self.started] if self.started < len(self.agents) else ScriptedAgent()
            self.started += 1
        agent.auditor = WireAuditor([str(self.root), CANARY, KEY])
        return agent

    @staticmethod
    def code(workspace: Path) -> str:
        path = workspace / ENTRY
        return path.read_text(encoding="utf-8") if path.is_file() else ""

    def check(self, workspace: Path, node: Any) -> Tuple[bool, Dict[str, Any]]:
        failed = "L1_FAIL" in self.code(workspace)
        return not failed, {"message": f"bad shape in {workspace / ENTRY}"} if failed else {}

    def make_l2_verifier(self, config: Any, baseline: Any, *, on_l2_complete: Any, pre_run_check: Any) -> Any:
        def score(workspace: Path, node: Any) -> Tuple[bool, Dict[str, Any]]:
            text = self.code(workspace)
            time.sleep(0.05)  # siblings get the time to interfere
            pre_run_check(workspace)
            with self.lock:
                self.scored.append((node.exp_id, text))
            if text != self.code(workspace) or text != self.code(Path(node.snapshot_dir)):
                raise AssertionError(f"the code of {node.exp_id} changed during its training")
            if "INFRA" in text:
                raise RuntimeError("the machine lost its GPU")
            if "L2_FAIL" in text:
                return False, {"message": f"killed in {workspace}", "failure_tag": "L1_NAN_BUDGET"}
            digits = text.partition("GAIN = ")[2].partition("\n")[0]
            info = {"metrics": baseline, "delta_gain": int(digits) / 100 if digits.isdigit() else 0.0}
            if on_l2_complete:
                on_l2_complete(node, info)
            return True, info

        return score


class TestBranches(CliCase):
    def setUp(self) -> None:
        super().setUp()
        self.repo = make_repo(self.root / "custom_target", files={"pipelines/evaluation_metrics.py": "x = 1\n"})
        self.world: HostileWorld = HostileWorld(self.root)
        self.config.update(target_repo=str(self.repo), base_model="custom_net", max_l1_retries=1, significance_delta=0.002, confirm_seeds=1,
            tree_id="t")

    def tree(self, *agents: StubAgent, **settings: Any) -> Dict[str, Dict[str, Any]]:
        self.world.agents = list(agents)
        source = tree_digest(self.repo)
        config = TreeSearchConfig.from_mapping({**self.config, "branch_factor": len(agents), "max_depth": 1, "branch_workers": 4, **settings})
        config.validate()
        self.summary = run_tree(config, self.world.components(), api_key=KEY)
        text = (self.runs / "tree_trace.jsonl").read_text(encoding="utf-8")
        self.record = json.loads(text)
        self.assertEqual(null_keys(self.record), [])
        for secret in (KEY, CANARY):
            self.assertNotIn(secret, text)
        self.assertEqual(tree_digest(self.repo), source)
        self.assertEqual((self.workspaces(), processes_in(self.root)), ([], []))
        return {node["node_id"]: node for node in self.record["nodes"]}

    def test_a_failing_sibling_does_not_touch_the_others(self) -> None:
        broken = act(write(ENTRY, model(9, "L1_FAIL")), verify("l1"))
        nodes = self.tree(
            ScriptedAgent(*trial(1)),
            ScriptedAgent(broken, act(write(ENTRY, model(8, "L1_FAIL")), verify("l1"))),
            ScriptedAgent(act(write(ENTRY, model(7, "INFRA")), verify("l1"), verify("l2"))),
            ScriptedAgent(act(write(ENTRY, model(6, "L2_FAIL")), verify("l1"), verify("l2"))),
            ScriptedAgent(act(write(ENTRY, model(5)), verify("l1"), rollback("exp_0"))),
            ScriptedAgent(*trial(2)),
        )
        self.assertEqual({name: node.get("delta_gain") for name, node in nodes.items() if "delta_gain" in node}, {"n_1_0": 0.01, "n_1_5": 0.02})
        self.assertEqual([name for name, node in nodes.items() if "error" in node], ["n_1_2"])
        self.assertEqual([nodes[f"n_1_{i}"]["segment"]["fold_reason"] for i in (0, 1, 3, 4, 5)],
            ["l2_result", "l1_exhausted", "l2_result", "rollback", "l2_result"])
        self.assertEqual((self.summary["best_node_id"], self.record["total_l2_runs"]), ("n_1_5", 4))
        self.assertEqual(len(self.world.baselines), 1)

    def test_children_start_from_the_code_of_their_parent(self) -> None:
        """The loser wrote another file and another version of the model; neither may appear below the winner."""
        extra = "forecast_backbones/exp_custom_net/extra.py"
        loser = ScriptedAgent(act(write(extra, "x = 1\n"), write(ENTRY, model(1)), verify("l1"), verify("l2")))
        look = act(read(ENTRY), read(extra))
        nodes = self.tree(loser, ScriptedAgent(*trial(4)), ScriptedAgent(look, *trial(5)), ScriptedAgent(look, *trial(6)), max_depth=2,
            branch_factor=2)
        self.assertEqual([nodes[name]["parent_node_id"] for name in ("n_2_0", "n_2_1")], ["n_1_1"] * 2)
        for name in ("n_2_0", "n_2_1"):
            model_code, other = [json.loads(m["content"]) for m in nodes[name]["segment"]["messages"] if m["role"] == "tool"][:2]
            self.assertIn("GAIN = 4", model_code["result"]["content"])
            self.assertEqual(other["error"]["code"], "FILE_NOT_FOUND")
        self.assertEqual({nodes[name]["delta_gain"] for name in ("n_2_0", "n_2_1")}, {0.05, 0.06})

    def test_an_agent_that_crashes_leaves_its_siblings_running(self) -> None:
        class Crash(StubAgent):
            def decide(self, messages: Any) -> Any:
                raise ConnectionError(f"endpoint gone, key {KEY}")

        nodes = self.tree(Crash(), ScriptedAgent(*trial(3)))
        self.assertIn("ConnectionError", nodes["n_1_0"]["error"])
        self.assertEqual((nodes["n_1_1"]["delta_gain"], self.summary["best_node_id"]), (0.03, "n_1_1"))

    def test_a_stale_l2_is_refused_at_once_in_the_funnel(self) -> None:
        """The funnel holds L2 calls back until the best patches are chosen. One that the tool would refuse has to be answered now."""
        stale = [act(write(ENTRY, model(3)), verify("l1")), act(verify("l2", exp_id="exp_0"))]
        nodes = self.tree(ScriptedAgent(*stale,
            act(verify("l2"))), ScriptedAgent(*trial(2)), mode="inference_funnel", candidate_patches=2, eval_top_k=2, branch_factor=1)
        texts = [json.dumps(node.get("segment", {})) for node in nodes.values()]
        self.assertEqual([("STALE_WORKSPACE" in text) for text in texts], [True, False])
        self.assertEqual(sorted(node["delta_gain"] for node in nodes.values()), [0.02, 0.03])

    def test_fuzzers_side_by_side(self) -> None:
        for mode, options in (("rollout_tree", {}), ("inference_funnel", {"candidate_patches": 6, "eval_top_k": 3})):
            with self.subTest(mode):
                (self.runs / "tree_trace.jsonl").unlink(missing_ok=True)
                self.world.started = 0
                self.config["tree_id"] = mode
                agents = [FuzzAgent(seed, 30, "forecast_backbones/exp_custom_net", "net_entry.py", model(1)) for seed in range(6)]
                nodes = self.tree(*agents, mode=mode, allow_hpo=False, max_turns=30, **options)
                self.assertEqual({name: node["error"] for name, node in nodes.items() if "error" in node}, {})
                self.assertTrue(all(agent.auditor.requests for agent in agents))
                self.assertEqual(threading.active_count(), 1)


if __name__ == "__main__":
    unittest.main()
