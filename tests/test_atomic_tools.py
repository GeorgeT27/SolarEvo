"""Unit tests for SolarEvo's 5 controlled atomic tools."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from solarevo.tools import FailureTag, ToolContext, ToolRegistry, ToolResponse


class TestControlledAtomicTools(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

        # Create frozen and mutable directories mimicking NextGenPVForecast
        (self.root / "pipelines").mkdir()
        (self.root / "pipelines" / "training.py").write_text("# frozen training pipeline\n", encoding="utf-8")
        (self.root / "eval_shell").mkdir()
        (self.root / "eval_shell" / "eval_unified.py").write_text("# frozen evaluator\n", encoding="utf-8")

        (self.root / "forecast_backbones" / "exp_m6").mkdir(parents=True)
        self.model_rel = "forecast_backbones/exp_m6/transformer_models.py"
        (self.root / self.model_rel).write_text(
            "class M6Model:\n"
            "    def __init__(self, cfg):\n"
            "        self.dropout = 0.1\n",
            encoding="utf-8",
        )

        self.ctx = ToolContext(
            workspace_root=self.root,
            diagnoses={
                "exp_0": {
                    "station": "station_01",
                    "regime_error": {"clear_sky_mae": 0.031, "cloudy_ramp_mae": 0.148},
                    "metrics": {"nanwang_short": 84.2, "ods_short": 83.5},
                }
            },
            max_trials=5,
            max_l1_retries=2,
            significance_delta=0.002,
            l1_verifier=lambda ws, node: (True, {"shape_ok": True, "params_m": 4.2}),
            l2_verifier=lambda ws, node: (
                True,
                {"metrics": {"nanwang_short": 85.1, "ods_short": 84.3}, "delta_gain": 0.009},
            ),
        )
        self.reg = ToolRegistry(self.ctx)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_get_diagnosis_and_missing(self) -> None:
        r_ok = self.reg.dispatch("get_diagnosis", {"exp_id": "exp_0"})
        self.assertTrue(r_ok.ok)
        self.assertEqual(r_ok.result["diagnosis"]["station"], "station_01")

        r_bad = self.reg.dispatch("get_diagnosis", {"exp_id": "exp_99"})
        self.assertFalse(r_bad.ok)
        self.assertEqual(r_bad.failure_tag, FailureTag.FORMAT_ERR.value)

    def test_read_code_whitelist_and_bounds(self) -> None:
        r_ok = self.reg.dispatch("read_code", {"path": self.model_rel, "start_line": 1, "end_line": 3})
        self.assertTrue(r_ok.ok)
        self.assertIn("1: class M6Model:", r_ok.result["content"])

        # Block reading frozen evaluator or path traversal
        r_forbid = self.reg.dispatch("read_code", {"path": "eval_shell/eval_unified.py", "start_line": 1, "end_line": 10})
        self.assertFalse(r_forbid.ok)
        self.assertEqual(r_forbid.error["code"], "READ_FORBIDDEN")

        r_escape = self.reg.dispatch("read_code", {"path": "../secret.txt", "start_line": 1, "end_line": 5})
        self.assertFalse(r_escape.ok)

        r_large = self.reg.dispatch("read_code", {"path": self.model_rel, "start_line": 1, "end_line": 200})
        self.assertFalse(r_large.ok)
        self.assertEqual(r_large.error["code"], "LINE_RANGE_TOO_LARGE")

    def test_apply_patch_blocks_frozen_and_tracks_lineage(self) -> None:
        # Attempt reward hacking on frozen eval_unified.py must be blocked
        r_hack = self.reg.dispatch(
            "apply_patch",
            {
                "file_path": "eval_shell/eval_unified.py",
                "mode": "write_file",
                "action_type": "Composition",
                "hypothesis": "Attempt to modify evaluator metric calculation.",
                "replacement": "# hacked",
            },
        )
        self.assertFalse(r_hack.ok)
        self.assertEqual(r_hack.error["code"], "WRITE_FORBIDDEN")

        # Valid Composition edit creates exp_1 snapshot
        r_ok = self.reg.dispatch(
            "apply_patch",
            {
                "file_path": self.model_rel,
                "mode": "replace_block",
                "action_type": "Composition",
                "hypothesis": "Add cloudy-ramp gating branch to reduce sudden irradiance errors.",
                "target_block": "        self.dropout = 0.1",
                "replacement": "        self.dropout = 0.15\n        self.use_ramp_gate = True",
            },
        )
        self.assertTrue(r_ok.ok)
        self.assertEqual(r_ok.result["exp_id"], "exp_1")
        self.assertEqual(r_ok.result["parent_exp_id"], "exp_0")
        self.assertIn("use_ramp_gate", (self.root / self.model_rel).read_text(encoding="utf-8"))

    def test_verify_l1_gate_before_l2_and_ast_catch(self) -> None:
        # Inject syntax error
        self.reg.dispatch(
            "apply_patch",
            {
                "file_path": self.model_rel,
                "mode": "write_file",
                "action_type": "Composition",
                "hypothesis": "Introduce MoE gating layer for cloudy ramp segments.",
                "replacement": "class M6Model:\n    def broken(:\n        pass\n",
            },
        )
        # L2 before L1 must be blocked
        r_l2_early = self.reg.dispatch("verify_and_run", {"mode": "l2"})
        self.assertFalse(r_l2_early.ok)
        self.assertEqual(r_l2_early.error["code"], "L1_REQUIRED_BEFORE_L2")

        # L1 catches AST SyntaxError
        r_l1_fail = self.reg.dispatch("verify_and_run", {"mode": "l1"})
        self.assertFalse(r_l1_fail.ok)
        self.assertEqual(r_l1_fail.failure_tag, FailureTag.L1_SYNTAX_SHAPE.value)

        # Fix code, pass L1, then pass L2
        self.reg.dispatch(
            "apply_patch",
            {
                "file_path": self.model_rel,
                "mode": "write_file",
                "action_type": "Composition",
                "hypothesis": "Fix syntax in MoE gating layer and restore valid Python module.",
                "replacement": "class M6Model:\n    def __init__(self, cfg):\n        self.use_moe = True\n",
            },
        )
        r_l1_ok = self.reg.dispatch("verify_and_run", {"mode": "l1"})
        self.assertTrue(r_l1_ok.ok)

        r_l2_ok = self.reg.dispatch("verify_and_run", {"mode": "l2"})
        self.assertTrue(r_l2_ok.ok)
        self.assertTrue(r_l2_ok.result["significant_gain"])
        self.assertEqual(self.ctx.used_trials, 1)

    def test_rollback_and_finish(self) -> None:
        self.reg.dispatch(
            "apply_patch",
            {
                "file_path": self.model_rel,
                "mode": "replace_block",
                "action_type": "Follow-up",
                "hypothesis": "Increase dropout to mitigate overfitting on clear-sky segments.",
                "target_block": "        self.dropout = 0.1",
                "replacement": "        self.dropout = 0.3",
            },
        )
        self.assertIn("0.3", (self.root / self.model_rel).read_text(encoding="utf-8"))

        # Rollback to exp_0 restores original 0.1
        r_rb = self.reg.dispatch(
            "rollback_or_finish",
            {"mode": "rollback", "target_exp_id": "exp_0", "summary": "Revert noisy dropout branch."},
        )
        self.assertTrue(r_rb.ok)
        self.assertIn("0.1", (self.root / self.model_rel).read_text(encoding="utf-8"))

        # Finish episode, which takes at least one trial
        self.assertTrue(self.reg.dispatch("verify_and_run", {"mode": "l2"}).ok)
        r_fin = self.reg.dispatch(
            "rollback_or_finish",
            {"mode": "finish", "target_exp_id": "exp_0", "summary": "Conclude episode with verified baseline."},
        )
        self.assertTrue(r_fin.ok)
        self.assertTrue(self.ctx.finished)

    def finish(self, exp_id: str) -> ToolResponse:
        return self.reg.dispatch("rollback_or_finish", {"mode": "finish", "target_exp_id": exp_id, "summary": "Submit this version."})

    def test_finish_needs_a_trial_and_a_scored_version(self) -> None:
        self.assertEqual(self.finish("exp_0").error["code"], "NO_TRIAL_YET")
        self.reg.dispatch("apply_patch", {"file_path": self.model_rel, "mode": "replace_block", "action_type": "Follow-up",
                                          "hypothesis": "More dropout reduces overfitting.", "target_block": "0.1", "replacement": "0.3"})
        self.reg.dispatch("verify_and_run", {"mode": "l1"})
        early = self.finish("exp_1")
        self.assertEqual(early.error["code"], "L2_REQUIRED_BEFORE_FINISH")
        self.assertIn("verify_and_run(mode='l2')", early.error["message"])
        self.assertFalse(self.ctx.finished)

        self.reg.dispatch("verify_and_run", {"mode": "l2", "exp_id": "exp_0"})  # the trial went to another version
        self.assertEqual(self.finish("exp_1").error["code"], "L2_REQUIRED_BEFORE_FINISH")
        self.assertEqual(self.ctx.current_exp_id, "exp_1")
        self.reg.dispatch("verify_and_run", {"mode": "l2"})
        done = self.finish("exp_1")
        self.assertTrue(done.ok)
        self.assertIsNotNone(done.result["delta_gain"])

    def test_finish_after_the_last_trial_does_not_ask_for_another(self) -> None:
        self.reg.dispatch("apply_patch", {"file_path": self.model_rel, "mode": "replace_block", "action_type": "Follow-up",
                                          "hypothesis": "More dropout reduces overfitting.", "target_block": "0.1", "replacement": "0.3"})
        self.ctx.used_trials = self.ctx.max_trials
        message = self.finish("exp_1").error["message"]
        self.assertNotIn("verify_and_run", message)
        self.assertIn("exp_0", message)
        self.assertTrue(self.finish("exp_0").ok)

    def scored_version(self) -> None:
        self.reg.dispatch("apply_patch", {"file_path": self.model_rel, "mode": "replace_block", "action_type": "Follow-up",
                                          "hypothesis": "More dropout reduces overfitting.", "target_block": "0.1", "replacement": "0.3"})
        for mode in ("l1", "l2"):
            self.assertTrue(self.reg.dispatch("verify_and_run", {"mode": mode}).ok)

    def test_a_scored_version_is_not_trained_again(self) -> None:
        self.scored_version()
        trained = []
        self.ctx.l2_verifier = lambda ws, node: (trained.append(node.exp_id) or True, {"metrics": {}, "delta_gain": 0.5})
        for arguments in ({"mode": "l2"}, {"mode": "l2", "exp_id": "exp_1"}):
            again = self.reg.dispatch("verify_and_run", arguments)
            self.assertEqual((again.ok, again.error["code"], again.failure_tag), (False, "ALREADY_SCORED", "FORMAT_ERR"))
            self.assertIn("apply_patch", again.error["message"])
        self.assertEqual((trained, self.ctx.used_trials, self.ctx.n_l2_runs, self.ctx.lineage["exp_1"].delta_gain), ([], 1, 1, 0.009))
        self.assertIsNone(self.ctx.lineage["exp_1"].failure_tag)
        self.assertTrue(self.ctx.restore_snapshot("exp_0")[0])
        self.assertTrue(self.reg.dispatch("verify_and_run", {"mode": "l2", "exp_id": "exp_0"}).ok)  # it has no score of its own
        self.assertEqual(trained, ["exp_0"])

    def test_an_exhausted_budget_is_reported_before_an_existing_score(self) -> None:
        self.scored_version()
        self.ctx.used_trials = self.ctx.max_trials
        self.assertEqual(self.reg.dispatch("verify_and_run", {"mode": "l2"}).error["code"], "TRIAL_BUDGET_EXHAUSTED")

    def test_tuning_is_suggested_only_where_it_is_possible(self) -> None:
        self.scored_version()
        for allowed, tuner, done, suggested in ((True, object(), False, True), (False, object(), False, False),
                                                (True, None, False, False), (True, object(), True, False)):
            with self.subTest(allowed=allowed, tuner=tuner, done=done):
                self.ctx.allow_hpo, self.ctx.hpo_tuner, self.ctx.lineage["exp_1"].hpo_done = allowed, tuner, done
                message = self.reg.dispatch("verify_and_run", {"mode": "l2"}).error["message"]
                self.assertEqual("or verify_and_run(mode='l2_hpo', ...) to tune it" in message, suggested)
                self.assertEqual("l2_hpo" in message, suggested)

    def test_schemas_forbid_additional_properties_and_no_null_keys(self) -> None:
        self.assertEqual(len(self.reg.schemas), 5)
        for item in self.reg.schemas:
            self.assertFalse(item["function"]["parameters"]["additionalProperties"])

        # JSON string arguments with null optional key are safely stripped
        r = self.reg.dispatch("verify_and_run", json.dumps({"mode": "l1", "exp_id": None}))
        self.assertTrue(r.ok)
        payload = r.to_dict()
        self.assertNotIn("error", payload)
        self.assertNotIn("failure_tag", payload)


if __name__ == "__main__":
    unittest.main()
