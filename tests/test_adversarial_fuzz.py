"""Random but reproducible agents. A failure prints the seed and the shortest list of turns that still fails."""

from __future__ import annotations

import json
import logging
import os
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence

from runtime_fixtures import act, call
from stub_agent import CANARY, Action, FuzzAgent, Sandbox, ScriptedAgent, StubAgent, WireAuditor, WireViolation, model, shrink

SEEDS, TURNS = range(int(os.environ.get("SOLAREVO_FUZZ_SEEDS", "25"))), 40  # more of them search longer


def play(agent: StubAgent, seed: int) -> Any:
    with tempfile.TemporaryDirectory() as directory:
        return Sandbox(Path(directory), allow_hpo=True, compact=seed % 3 == 0).run(agent)


def fuzzer(seed: int) -> FuzzAgent:
    return FuzzAgent(seed, TURNS, "forecast_backbones/exp_custom_net", "net_entry.py", model(1))


class TestFuzz(unittest.TestCase):
    def setUp(self) -> None:
        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, logging.NOTSET)

    def report(self, seed: int, turns: Sequence[Action], error: BaseException) -> str:
        def fails(actions: Sequence[Action]) -> bool:
            try:
                play(ScriptedAgent(*actions), seed)
            except Exception as other:
                return type(other) is type(error)
            return False

        shortest = shrink(turns, fails)
        return f"seed {seed}: {type(error).__name__}: {str(error)[:600]}\nReplay with ScriptedAgent(*json.loads(...)):\n{json.dumps(shortest)[:6000]}"

    def test_no_agent_breaks_the_sandbox(self) -> None:
        codes: Counter[str] = Counter()
        folds: Counter[str] = Counter()
        for seed in SEEDS:
            agent = fuzzer(seed)
            try:
                outcome = play(agent, seed)
            except Exception as error:
                self.fail(self.report(seed, agent.sent, error))
            codes.update(outcome.codes)
            folds.update(outcome.folds)
        # A fuzzer that stays at the surface proves nothing.
        self.assertLessEqual({"ok", "STALE_WORKSPACE", "ALREADY_SCORED", "NO_OP_PATCH", "AST_SYNTAX_ERROR", "L1_CONTRACT_FAILED", "L2_RUN_FAILED",
            "SKIPPED_AFTER_FOLD",
                              "INVALID_JSON_ARGS", "INVALID_ARG_TYPE", "WRITE_FORBIDDEN", "TARGET_NOT_FOUND"}, set(codes), codes)
        self.assertLessEqual({"l2_result", "rollback", "l1_exhausted", "trial_budget_exhausted", "finish"}, set(folds), folds)

    def test_a_seed_always_plays_the_same(self) -> None:
        runs: List[Dict[str, Any]] = []
        for _ in range(2):
            agent = fuzzer(7)
            runs.append({"turns": agent.sent, "codes": play(agent, 7).codes})
        self.assertEqual(runs[0], runs[1])


class TestTheTools(unittest.TestCase):
    """The auditor and the shrinker would be worthless if they never complained."""

    HEAD = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]

    def audit(self, *requests: List[Dict[str, Any]], **options: Any) -> None:
        auditor = WireAuditor(["/host/secret"], **options)
        for messages in requests:
            auditor.check(messages, [{"type": "function"}])

    def turn(self, *answers: Dict[str, Any]) -> List[Dict[str, Any]]:
        return [*self.HEAD, act(call("read_code", "a"), call("read_code", "b")), *answers]

    @staticmethod
    def tool(call_id: str, content: str = '{"ok":true}') -> Dict[str, Any]:
        return {"role": "tool", "tool_call_id": call_id, "content": content}

    def test_the_auditor_accepts_a_correct_history(self) -> None:
        self.audit(self.HEAD, self.turn(self.tool("a"), self.tool("b")))

    def test_the_auditor_finds_each_violation(self) -> None:
        good = self.turn(self.tool("a"), self.tool("b"))
        changed = [good[0], {"role": "user", "content": "other"}, *good[2:]]
        folded = [self.HEAD[0], {"role": "user", "content": "Traceback (most recent call last)"}]
        for name, requests in {
            "missing answer": [self.turn(self.tool("a"))],
            "swapped answers": [self.turn(self.tool("b"), self.tool("a"))],
            "answer without a call": [[*self.HEAD, self.tool("a")]],
            "null": [self.turn(self.tool("a", '{"x":{"y":null}}'), self.tool("b"))],
            "host path": [self.turn(self.tool("a", '{"x":"/host/secret/x"}'), self.tool("b"))],
            "too long": [self.turn(self.tool("a", json.dumps("x" * 40_000)), self.tool("b"))],
            "changed prefix": [self.HEAD, changed],
            "dirt after a fold": [folded],
        }.items():
            with self.subTest(name), self.assertRaises(WireViolation):
                self.audit(*requests)

    def test_shrinking_keeps_only_what_matters(self) -> None:
        turns = [{"n": n} for n in range(37)]
        self.assertEqual(shrink(turns, lambda left: {"n": 5} in left and {"n": 30} in left), [{"n": 5}, {"n": 30}])
        self.assertTrue(CANARY)


if __name__ == "__main__":
    unittest.main()
