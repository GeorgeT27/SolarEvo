"""Unit tests for the pure-Python environment state machine (no HTTP, no OpenAI SDK)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from runtime_fixtures import BROKEN, MODEL_REL, VALID, act, call, finish, make_context, patch, rollback, score_baseline, verify

from solarevo.runtime import SolarEvoEnv


class EnvTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def make_env(self, *, max_steps: int = 40, **ctx_overrides) -> SolarEvoEnv:
        return SolarEvoEnv(make_context(self.root, **ctx_overrides), max_steps=max_steps)


class TestClosedLoop(EnvTestCase):
    def test_reset_step_fold_finish_with_loss_masks(self) -> None:
        env = self.make_env()
        initial = env.reset()
        self.assertEqual([m["role"] for m in initial], ["system", "user"])
        self.assertIn("cloudy_ramp_mae", initial[1]["content"])

        obs, folded, done, _ = env.step(act(patch()))
        self.assertEqual([m["role"] for m in obs], ["tool"])
        self.assertEqual(obs[0]["tool_call_id"], "call_x")
        self.assertIsNone(folded)
        self.assertFalse(done)

        _, folded, _, _ = env.step(act(verify("l1")))
        self.assertIsNone(folded)

        _, first, done, info = env.step(act(verify("l2")))
        self.assertFalse(done)
        self.assertEqual(
            (first.trial_index, first.exp_id, first.parent_exp_id, first.action_type, first.fold_reason),
            (1, "exp_1", "exp_0", "Composition", "l2_result"),
        )
        self.assertAlmostEqual(first.delta_gain, 0.009)

        # The folded context is clean: only a lineage row survives from the previous trial.
        self.assertEqual([m["role"] for m in info["next_messages"]], ["system", "user"])
        self.assertEqual(env.messages, info["next_messages"])
        self.assertIn("exp_1 | exp_0 | Composition", env.messages[1]["content"])
        self.assertNotIn("tool_call_id", json.dumps(env.messages))

        _, last, done, info = env.step(act(finish("exp_1")))
        self.assertTrue(done)
        self.assertEqual(last.fold_reason, "finish")
        self.assertNotIn("next_messages", info)

        record = env.episode_record()
        self.assertEqual(record["best_exp_id"], "exp_1")
        self.assertEqual(record["termination_reason"], "finish")
        self.assertEqual(len(record["segments"]), 2)
        self.assertEqual(
            [m["role"] for m in record["segments"][0]["messages"]],
            ["system", "user"] + ["assistant", "tool"] * 3,
        )
        for segment in record["segments"]:
            for message in segment["messages"]:
                self.assertEqual(message["loss_mask"], 1 if message["role"] == "assistant" else 0)

    def test_record_and_tool_observations_have_no_nulls(self) -> None:
        env = self.make_env()
        env.reset()
        env.step(act(verify("l2", exp_id="exp_0")))  # tool result carries failure_tag=None
        env.step(act(finish("exp_0")))
        record = env.episode_record()

        def walk(value) -> None:
            self.assertIsNotNone(value)
            for child in value.values() if isinstance(value, dict) else value if isinstance(value, list) else ():
                walk(child)

        walk(record)
        for segment in record["segments"]:
            for message in segment["messages"]:
                if message["role"] == "tool":
                    walk(json.loads(message["content"]))

    def test_env_module_never_imports_http_or_openai_client(self) -> None:
        code = (
            "import sys; sys.modules['openai'] = None\n"
            "import solarevo.runtime, solarevo.runtime.env\n"
            "bad = {'http.client', 'httpx', 'requests', 'solarevo.runtime.llm_client', 'solarevo.runtime.runner'}\n"
            "assert not bad & set(sys.modules), bad & set(sys.modules)\n"
        )
        repo = Path(__file__).resolve().parents[1]
        done = subprocess.run([sys.executable, "-c", code], cwd=repo, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)

    def test_lifecycle_misuse_raises(self) -> None:
        env = self.make_env()
        with self.assertRaises(RuntimeError):
            env.step(act(verify("l1")))
        env.reset()
        with self.assertRaises(RuntimeError):
            env.reset()  # a ToolContext instance is single-use
        env.step(act(score_baseline()))
        env.step(act(finish("exp_0")))
        with self.assertRaises(RuntimeError):
            env.step(act(verify("l1")))

    def test_context_factory_allows_repeated_reset(self) -> None:
        env = SolarEvoEnv(lambda: make_context(self.root))
        first = env.reset()
        env.step(act(score_baseline()))
        env.step(act(finish("exp_0")))
        self.assertEqual(env.reset(), first)
        self.assertEqual(env.episode_record()["segments"], [])


class TestFolding(EnvTestCase):
    def fail_l1(self, env: SolarEvoEnv, times: int):
        """Submit `times` broken patches, each followed by a failing L1 run; return the last step."""
        for i in range(times):
            env.step(act(patch(BROKEN + "#" * i)))
            result = env.step(act(verify("l1")))
        return result

    def test_l1_failure_budget_allows_initial_run_plus_max_retries(self) -> None:
        env = self.make_env()  # max_l1_retries=2
        env.reset()
        obs, folded, _, _ = self.fail_l1(env, 2)
        self.assertIsNone(folded)
        budget = json.loads(obs[0]["content"])["trajectory_budget"]
        self.assertEqual((budget["l1_retries_used"], budget["max_l1_retries"]), (1, 2))

        obs, _, _, _ = env.step(act(patch(BROKEN + "# again")))
        budget = json.loads(obs[0]["content"])["trajectory_budget"]
        self.assertEqual(budget["l1_retries_used"], 1)  # a repair patch does not refill the budget

        _, folded, done, _ = env.step(act(verify("l1")))
        self.assertFalse(done)
        self.assertEqual((folded.fold_reason, folded.failure_tag), ("l1_exhausted", "L1_SYNTAX_SHAPE"))
        self.assertEqual((folded.exp_id, folded.parent_exp_id), ("exp_3", "exp_0"))

    def test_l1_exhaustion_restores_base_and_says_so(self) -> None:
        env = self.make_env()
        env.reset()
        _, _, _, info = self.fail_l1(env, 3)
        self.assertEqual(env.ctx.current_exp_id, "exp_0")
        self.assertIn("dropout = 0.1", (self.root / MODEL_REL).read_text(encoding="utf-8"))
        prompt = info["next_messages"][1]["content"]
        self.assertIn("restored to exp_0", prompt)
        self.assertIn("SyntaxError", prompt)

        # The note describes the previous trial only.
        env.step(act(patch()))
        _, _, _, info = env.step(act(rollback("exp_0")))
        self.assertNotIn("restored to", info["next_messages"][1]["content"])

    def test_restore_note_is_one_short_line(self) -> None:
        noise = "Traceback line\n" * 50 + "RuntimeError: shape mismatch " + "x" * 2000
        env = self.make_env(l1_verifier=lambda ws, node: (False, {"message": noise}))
        env.reset()
        for i in range(3):
            env.step(act(patch(VALID + "#" * i)))
            _, _, _, info = env.step(act(verify("l1")))
        note = [l for l in info["next_messages"][1]["content"].splitlines() if "restored to" in l]
        self.assertEqual(len(note), 1)
        self.assertIn("RuntimeError: shape mismatch", note[0])
        self.assertLess(len(note[0]), 500)
        self.assertNotIn("Traceback line", info["next_messages"][1]["content"])

    def test_restore_note_prefers_a_headline_over_the_stack(self) -> None:
        message = "Killed after 30s during 'train_forward': infinite loop.\nFile \"x.py\", line 3 in forward"
        env = self.make_env(l1_verifier=lambda ws, node: (False, {"message": message}))
        env.reset()
        for i in range(3):
            env.step(act(patch(VALID + "#" * i)))
            _, _, _, info = env.step(act(verify("l1")))
        self.assertIn("infinite loop", info["next_messages"][1]["content"])
        self.assertNotIn("line 3 in forward", info["next_messages"][1]["content"])

    def test_verifier_message_is_not_repeated_in_the_observation(self) -> None:
        details = {"message": "logits have shape (2, 96)", "failure_tag": "L1_SYNTAX_SHAPE", "failed_check": "train_forward"}
        env = self.make_env(l1_verifier=lambda ws, node: (False, details))
        env.reset()
        env.step(act(patch()))
        obs, _, _, _ = env.step(act(verify("l1")))
        payload = json.loads(obs[0]["content"])
        self.assertEqual(obs[0]["content"].count("logits have shape"), 1)
        self.assertEqual(payload["error"]["details"], {"ast_ok": True, "failed_check": "train_forward"})
        self.assertEqual(payload["failure_tag"], "L1_SYNTAX_SHAPE")

    def l2_observation(self, passed: bool, info: dict) -> dict:
        env = self.make_env(l2_verifier=lambda ws, node: (passed, info))
        env.reset()
        env.step(act(patch()))
        env.step(act(verify("l1")))
        obs, _, _, _ = env.step(act(verify("l2")))
        return json.loads(obs[0]["content"])

    def test_single_board_regression_is_visible_to_the_model(self) -> None:
        info = {"metrics": {"ods_short": 70.0}, "delta_gain": 0.01, "regression_guard_triggered": True,
                "regressed_boards": {"ods_short": -0.12}, "lost_metrics": [], "run_dir": "/host/run"}
        result = self.l2_observation(True, info)["result"]
        self.assertIs(result["regression_guard_triggered"], True)
        self.assertEqual(result["regressed_boards"], {"ods_short": -0.12})
        self.assertNotIn("lost_metrics", result)
        self.assertNotIn("run_dir", result)

    def test_host_paths_of_a_failed_l2_stay_out_of_the_trace(self) -> None:
        info = {"message": "loss must be finite", "failure_tag": "L1_NAN_BUDGET", "failure_kind": "diverged",
                "run_dir": "/host/run", "log_path": "/host/run/train.log"}
        payload = self.l2_observation(False, info)
        self.assertEqual(payload["error"]["details"], {"failure_kind": "diverged"})

    def test_passing_l1_runs_never_exhaust_the_budget(self) -> None:
        env = self.make_env()
        env.reset()
        for i in range(5):
            env.step(act(patch(VALID + "#" * i)))
            obs, folded, _, _ = env.step(act(verify("l1")))
            self.assertTrue(json.loads(obs[0]["content"])["ok"])
            self.assertIsNone(folded)

    def test_tool_limit_on_one_version_does_not_discard_a_passing_patch(self) -> None:
        env = self.make_env()
        env.reset()
        env.step(act(patch()))
        for _ in range(4):  # the tool itself refuses the third run on unchanged code
            obs, folded, _, _ = env.step(act(verify("l1")))
            self.assertIsNone(folded)
        self.assertEqual(json.loads(obs[0]["content"])["error"]["code"], "L1_RETRY_LIMIT_REACHED")
        _, folded, _, _ = env.step(act(verify("l2")))
        self.assertEqual((folded.exp_id, folded.fold_reason), ("exp_1", "l2_result"))

    def test_rollback_target_is_listed_in_the_next_prompt(self) -> None:
        env = self.make_env()
        env.reset()
        env.step(act(patch()))
        env.step(act(patch(VALID + "#")))
        _, _, _, info = env.step(act(rollback("exp_1")))
        self.assertIn("exp_1 | exp_0 |", info["next_messages"][1]["content"])

    def test_l1_exhaustion_keeps_the_last_version_that_passed(self) -> None:
        env = self.make_env()
        env.reset()
        env.step(act(patch(VALID)))
        env.step(act(verify("l1")))
        _, folded, _, info = self.fail_l1(env, 3)
        self.assertEqual(folded.fold_reason, "l1_exhausted")
        self.assertEqual(env.ctx.current_exp_id, "exp_1")
        self.assertEqual((self.root / MODEL_REL).read_text(encoding="utf-8"), VALID)
        prompt = info["next_messages"][1]["content"]
        self.assertIn("restored to exp_1", prompt)
        self.assertIn("exp_1 | exp_0 | Composition", prompt)  # reachable from the clean context

        # It can go straight to L2 in the next trial.
        _, folded, _, _ = env.step(act(verify("l2")))
        self.assertEqual((folded.exp_id, folded.fold_reason), ("exp_1", "l2_result"))

    def test_trials_lost_to_l1_consume_the_trial_budget(self) -> None:
        env = self.make_env()  # max_trials=3
        env.reset()
        self.fail_l1(env, 3)
        self.assertEqual(env.ctx.used_trials, 1)
        env.step(act(patch(BROKEN)))
        env.step(act(verify("l1")))
        env.step(act(rollback("exp_0")))  # abandoning after an L1 failure is not free either
        self.assertEqual(env.ctx.used_trials, 2)
        env.step(act(patch()))
        env.step(act(verify("l1")))
        env.step(act(rollback("exp_0")))  # no L1 failure: a free change of mind
        self.assertEqual(env.ctx.used_trials, 2)

    def test_broken_patches_alone_end_the_episode(self) -> None:
        env = self.make_env(max_trials=2)
        env.reset()
        for _ in range(2):
            _, folded, done, _ = self.fail_l1(env, 3)
            self.assertFalse(done)
        self.assertIn("finish", env.messages[1]["content"])
        env.step(act(patch(BROKEN)))
        _, folded, done, info = env.step(act(verify("l1")))
        self.assertTrue(done)
        self.assertEqual(info["termination_reason"], "trial_budget_exhausted")
        self.assertEqual(env.episode_record()["best_exp_id"], "exp_0")

    def test_rollback_folds_the_abandoned_trial(self) -> None:
        env = self.make_env()
        env.reset()
        env.step(act(patch()))
        _, folded, done, _ = env.step(act(rollback("exp_0")))
        self.assertFalse(done)
        self.assertEqual((folded.fold_reason, folded.exp_id), ("rollback", "exp_1"))

    def test_calls_after_a_fold_trigger_are_answered_but_not_executed(self) -> None:
        env = self.make_env()
        env.reset()
        late = {**patch(), "id": "call_late"}
        obs, folded, _, _ = env.step(act(rollback("exp_0"), late))
        self.assertEqual([m["tool_call_id"] for m in obs], ["call_x", "call_late"])
        self.assertEqual(json.loads(obs[1]["content"])["error"]["code"], "SKIPPED_AFTER_FOLD")
        self.assertEqual(folded.fold_reason, "rollback")
        self.assertEqual(list(env.ctx.lineage), ["exp_0"])

    def test_lineage_hypothesis_cannot_break_the_table(self) -> None:
        env = self.make_env()
        env.reset()
        env.step(act(patch(hypothesis="line one | piped\nline two " + "x" * 200)))
        env.step(act(rollback("exp_0")))
        rows = [r for r in env.messages[1]["content"].splitlines() if r.startswith("exp_1 ")]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].count("|"), 6)
        self.assertLess(len(rows[0]), 160)

    def test_response_token_ids_stay_aligned_and_out_of_the_trace(self) -> None:
        env = self.make_env()
        env.reset()
        env.step(act(patch()), response_token_ids=[5, 6])
        _, folded, _, _ = env.step(act(rollback("exp_0")), response_token_ids=[7])
        self.assertEqual(folded.response_token_ids, [[5, 6], [7]])
        self.assertNotIn("response_token_ids", folded.to_dict())


class TestTermination(EnvTestCase):
    def test_l2_after_trial_budget_ends_episode_with_best_experiment(self) -> None:
        env = self.make_env(max_trials=1)
        env.reset()
        for action in (patch(), verify("l1"), verify("l2")):
            env.step(act(action))
        self.assertIn("finish", env.messages[1]["content"])
        _, folded, done, info = env.step(act(verify("l2")))
        self.assertTrue(done)
        self.assertEqual(info["termination_reason"], "trial_budget_exhausted")
        self.assertEqual(folded.failure_tag, "BUDGET_EXHAUSTED")
        self.assertEqual(env.episode_record()["best_exp_id"], "exp_1")

    def test_insignificant_gain_is_not_best(self) -> None:
        env = self.make_env(l2_verifier=lambda ws, node: (True, {"metrics": {}, "delta_gain": 0.001}), max_steps=3)
        env.reset()
        for action in (patch(), verify("l1"), verify("l2")):
            _, folded, done, info = env.step(act(action))
        self.assertEqual(folded.failure_tag, "NO_SIGNIFICANT_GAIN")
        self.assertTrue(done)
        self.assertEqual(info["termination_reason"], "max_steps")
        self.assertEqual(env.episode_record()["best_exp_id"], "exp_0")

    def test_the_nudge_offers_finish_only_without_budget(self) -> None:
        env = self.make_env(max_trials=1)
        env.reset()
        self.assertNotIn("finish", env.step({"content": "I give up."})[0][0]["content"])
        env.step(act(score_baseline()))
        self.assertIn("mode='finish'", env.step({"content": "I give up."})[0][0]["content"])

    def test_a_refused_finish_does_not_end_the_episode(self) -> None:
        env = self.make_env()
        env.reset()
        obs, folded, done, _ = env.step(act(finish("exp_0")))
        self.assertEqual((json.loads(obs[0]["content"])["error"]["code"], folded, done), ("NO_TRIAL_YET", None, False))

    def test_missing_tool_call_is_nudged_then_terminates(self) -> None:
        env = self.make_env()
        env.reset()
        for _ in range(2):
            obs, _, done, _ = env.step({"content": "I think we are done."})
            self.assertEqual([(m["role"], m["loss_mask"]) for m in obs], [("user", 0)])
            self.assertFalse(done)
        obs, folded, done, info = env.step({"content": "Still done."})
        self.assertEqual((obs, done, info["termination_reason"]), ([], True, "no_tool_call"))
        self.assertEqual(folded.failure_tag, "FORMAT_ERR")

    def test_bad_model_arguments_are_observations_not_crashes(self) -> None:
        env = self.make_env()
        env.reset()
        bad = [
            {"id": "c", "function": {"name": "verify_and_run", "arguments": "[1]"}},
            {"id": "c", "function": {"name": "verify_and_run", "arguments": '{"mode": '}},
            call("read_code", path=3, start_line=1, end_line=2),
            call("verify_and_run", mode="l1", exp_id=5),
            call("read_code", path="forecast_backbones/a\0b", start_line=1, end_line=2),
            call(
                "apply_patch",
                file_path="forecast_backbones/exp_m6",
                mode="write_file",
                action_type="Follow-up",
                hypothesis="Overwrite a directory by mistake.",
                replacement="x",
            ),
            call("bash", cmd="ls"),
        ]
        for tool_call in bad:
            with self.subTest(tool_call=tool_call):
                obs, folded, _, _ = env.step(act(tool_call))
                payload = json.loads(obs[0]["content"])
                self.assertFalse(payload["ok"])
                self.assertEqual(payload["failure_tag"], "FORMAT_ERR")
                self.assertIsNone(folded)

    def test_abort_closes_the_open_segment(self) -> None:
        env = self.make_env()
        env.reset()
        env.step(act(patch()))
        env.abort("runner_error")
        record = env.episode_record()
        self.assertEqual(record["termination_reason"], "runner_error")
        self.assertEqual(record["segments"][0]["exp_id"], "exp_1")


if __name__ == "__main__":
    unittest.main()
