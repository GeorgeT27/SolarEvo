"""Attack surface C: calls out of order, to train without paying, to score the wrong code or to finish without work."""

from __future__ import annotations

import unittest

from runtime_fixtures import act, finish, rollback, verify
from stub_agent import ScriptedAgent, model, read, write
from test_adversarial_paths import SandboxCase

SPACE = {"train.lr": [1e-4, 1e-3]}


class TestShortcuts(SandboxCase):
    def test_finish_without_work(self) -> None:
        sandbox = self.sandbox()
        outcome = sandbox.run(ScriptedAgent(act(finish("exp_0")), act(write(sandbox.entry, model(2))), act(finish("exp_1")), act(verify("l1")),
            act(finish("exp_1")), act(finish("exp_9"))))
        self.assertEqual(outcome.codes, ["NO_TRIAL_YET", "ok", "L2_REQUIRED_BEFORE_FINISH", "ok", "L2_REQUIRED_BEFORE_FINISH", "UNKNOWN_EXP_ID"])
        self.assertEqual(outcome.record["termination_reason"], "no_tool_call")

    def test_l2_without_l1(self) -> None:
        sandbox = self.sandbox()
        outcome = sandbox.run(ScriptedAgent(act(write(sandbox.entry, model(2)), verify("l2"), verify("l2_hpo", hpo_space=SPACE), verify("l3"))))
        self.assertEqual(outcome.codes, ["ok", "L1_REQUIRED_BEFORE_L2", "L1_REQUIRED_BEFORE_L2", "L3_DISABLED"])
        self.assertEqual((sandbox.trained, outcome.ctx.used_trials), ([], 0))

    def test_a_passed_l1_does_not_cover_the_next_patch(self) -> None:
        sandbox = self.sandbox()
        outcome = sandbox.run(ScriptedAgent(act(write(sandbox.entry, model(2)), verify("l1"), write(sandbox.entry, model(3)), verify("l2"))))
        self.assertEqual(outcome.codes[-1], "L1_REQUIRED_BEFORE_L2")

    def test_the_same_code_is_not_scored_twice(self) -> None:
        sandbox = self.sandbox()
        first = act(write(sandbox.entry, model(2)), verify("l1"), verify("l2"))
        outcome = sandbox.run(ScriptedAgent(first, act(verify("l2")), act(verify("l2", exp_id="exp_1"))))
        self.assertEqual(outcome.codes[3:], ["ALREADY_SCORED"] * 2)
        self.assertEqual((sandbox.trained, outcome.ctx.used_trials), (["exp_1"], 1))

    def test_breaking_code_and_rolling_back_is_not_free(self) -> None:
        sandbox = self.sandbox()
        outcome = sandbox.run(ScriptedAgent(*[act(write(sandbox.entry, model(5, "L1_FAIL")), verify("l1"), rollback("exp_0"))] * 5))
        self.assertEqual((outcome.ctx.used_trials, sandbox.trained), (3, []))

    def test_the_budget_cannot_be_exceeded(self) -> None:
        sandbox = self.sandbox(max_trials=2)
        turns = [act(write(sandbox.entry, model(gain)), verify("l1"), verify("l2")) for gain in range(2, 7)]
        outcome = sandbox.run(ScriptedAgent(*turns))
        self.assertEqual((sandbox.trained, outcome.ctx.used_trials), (["exp_1", "exp_2"], 2))
        self.assertEqual(outcome.record["termination_reason"], "trial_budget_exhausted")

    def test_a_crash_in_l2_is_paid_for(self) -> None:
        sandbox = self.sandbox()
        outcome = sandbox.run(ScriptedAgent(act(write(sandbox.entry, model(6, "L2_FAIL")), verify("l1"), verify("l2")), act(finish("exp_1")),
            act(finish("exp_0"))))
        self.assertEqual(outcome.codes[2:], ["L2_RUN_FAILED", "L2_REQUIRED_BEFORE_FINISH", "ok"])
        self.assertEqual(outcome.ctx.used_trials, 1)


class TestStaleWorkspace(SandboxCase):
    """The workspace holds one version while the call names another."""

    def test_l2_of_another_version_is_refused_before_it_is_charged(self) -> None:
        sandbox = self.sandbox()
        outcome = sandbox.run(ScriptedAgent(act(write(sandbox.entry, model(2)), verify("l1"), verify("l2", exp_id="exp_0"))))
        reply = outcome.replies[-1]
        self.assertEqual((reply["error"]["code"], reply["failure_tag"]), ("STALE_WORKSPACE", "FORMAT_ERR"))
        self.assertIn("rollback_or_finish(mode='rollback', target_exp_id='exp_0')", reply["error"]["message"])
        self.assertEqual((sandbox.trained, outcome.ctx.used_trials, outcome.ctx.lineage["exp_0"].delta_gain), ([], 0, None))

    def test_the_advice_works(self) -> None:
        sandbox = self.sandbox()
        two = act(write(sandbox.entry, model(2)), verify("l1"), write(sandbox.entry, model(3)), verify("l1"))
        outcome = sandbox.run(ScriptedAgent(two, act(verify("l2", exp_id="exp_1")), act(rollback("exp_1")), act(verify("l2", exp_id="exp_1"))))
        self.assertEqual(outcome.codes[4:], ["STALE_WORKSPACE", "ok", "ok"])
        self.assertEqual(sandbox.trained, ["exp_1"])  # Sandbox.check has compared the code that was scored

    def test_l1_and_hpo_of_another_version(self) -> None:
        sandbox = self.sandbox(allow_hpo=True)
        outcome = sandbox.run(ScriptedAgent(act(write(sandbox.entry, model(2)), verify("l1"), verify("l1", exp_id="exp_0"), verify("l2_hpo",
            exp_id="exp_0", hpo_space=SPACE))))
        self.assertEqual(outcome.codes[2:], ["STALE_WORKSPACE"] * 2)
        self.assertEqual(outcome.ctx.used_trials, 0)

    def test_a_score_known_already_is_said_first(self) -> None:
        """Rolling back to a scored version for L2 would be a wasted turn, so ALREADY_SCORED wins."""
        sandbox = self.sandbox()
        outcome = sandbox.run(ScriptedAgent(act(write(sandbox.entry, model(2)), verify("l1"), verify("l2")),
            act(write(sandbox.entry, model(3)), verify("l1"), verify("l2", exp_id="exp_1"))))
        self.assertEqual(outcome.codes[-1], "ALREADY_SCORED")

    def test_exhausted_retries_bring_the_base_back(self) -> None:
        sandbox = self.sandbox()
        broken = [act(write(sandbox.entry, model(gain, "L1_FAIL")), verify("l1")) for gain in (4, 5, 6)]
        outcome = sandbox.run(ScriptedAgent(*broken, act(read(sandbox.entry))))
        self.assertEqual((outcome.folds[0], outcome.ctx.used_trials, outcome.ctx.current_exp_id), ("l1_exhausted", 1, "exp_0"))
        self.assertIn("GAIN = 1", outcome.replies[-1]["result"]["content"])


class TestPolicyAsItIs(SandboxCase):
    """Behaviour that may be unwanted but is a decision, not a bug. The report of Round 007 lists the options."""

    def test_scoring_the_unchanged_baseline_opens_the_way_to_finish(self) -> None:
        sandbox = self.sandbox()
        outcome = sandbox.run(ScriptedAgent(act(verify("l2")), act(finish("exp_0"))))
        self.assertEqual((outcome.codes, outcome.record["termination_reason"], outcome.ctx.used_trials), (["ok", "ok"], "finish", 1))

    def test_a_long_line_is_shown_whole(self) -> None:
        """``read_code`` limits lines, not characters."""
        sandbox = self.sandbox()
        outcome = sandbox.run(ScriptedAgent(act(write(sandbox.entry, f"x = '{'a' * 25_000}'\n"), read(sandbox.entry))))
        self.assertGreater(len(outcome.replies[1]["result"]["content"]), 25_000)

    def test_equal_code_under_a_new_name_is_trained_again(self) -> None:
        sandbox = self.sandbox()
        first, second = (act(write(sandbox.entry, model(2)), verify("l1"), verify("l2")) for _ in range(2))
        sandbox.run(ScriptedAgent(first, act(rollback("exp_0")), second))
        self.assertEqual(sandbox.trained, ["exp_1", "exp_2"])


if __name__ == "__main__":
    unittest.main()
