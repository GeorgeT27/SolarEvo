"""What is learned from a training log and from the model itself, without ever running model code in this process."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

from test_verifiers_l1 import CONFIG, ENTRY, HAS_TORCH, mutate, write_workspace

from solarevo.autoresearch.regions import infer_region
from solarevo.paper_rag.digest import code_signature
from solarevo.paper_rag.schema import CodeSnippet
from solarevo.tools import ToolContext, ToolRegistry
from solarevo.tools.protocol import Region
from solarevo.tools.train_log import clean_lines, grad_spikes, messages, metric_rows
from solarevo.verifiers.l1_contract import make_l1_verifier

HAS_NUMERIC = all(importlib.util.find_spec(name) for name in ("numpy", "pandas", "pyarrow"))
DEEP = "x = " + "-" * 20_000 + "1\n"
LONG_SUM = "def f(x=" + "+".join(["1"] * 3000) + "):\n    pass\n"


class DeepCodeTest(unittest.TestCase):
    def test_deeply_nested_code_does_not_end_an_episode(self) -> None:
        self.assertIsInstance(infer_region("a.py", DEEP, DEEP + "loss = 1\n", "Follow-up", "Change the loss."), Region)
        self.assertEqual(code_signature(CodeSnippet("a", "class Gate:\n    pass\n" + DEEP)), "class Gate")
        self.assertEqual(code_signature(CodeSnippet("a", LONG_SUM)), "")


class LogTest(unittest.TestCase):
    def test_progress_bars_and_repeats_go(self) -> None:
        text = ("Epoch 1:  50%|█████     | 5/10 [00:01<00:01,  4.9it/s, loss=0.2]\r100%|██████████| 10/10 [00:02<00:00]{'loss': 0.5}\n"
                "\x1b[A\x1b[31mred\x1b[0m\n\n3it [00:01, 2.9it/s]\nsame\nsame\nsame\nend")
        self.assertEqual(clean_lines(text), ["{'loss': 0.5}", "red", "same (x3)", "end"])

    def test_metric_rows(self) -> None:
        rows = metric_rows(clean_lines("{'loss': '1.5e-1', 'learning_rate': 1e-4, 'epoch': 1.0}\nstep=20 loss=nan grad_norm: 3\n{'eval_loss': 0.4}\n"
                                       "train_loss_scale = 3\nweights lost: 5\n"))
        self.assertEqual([{**row, "train_loss": str(row.get("train_loss"))} for row in rows],
                         [{"train_loss": "0.15", "lr": 1e-4, "epoch": 1.0}, {"step": 20, "train_loss": "nan", "grad_norm": 3.0},
                          {"eval_loss": 0.4, "train_loss": "None"}])

    def test_messages_are_grouped_and_ordinary_words_are_none(self) -> None:
        lines = clean_lines("mean absolute error: 0.3\nFutureWarning: x at 0x7f01\nFutureWarning: x at 0x7f02\n  warnings.warn('x')\n"
                            "Traceback (most recent call last):\n  File \"a.py\", line 3\nValueError: bad shape 3\nWARNING: slow\n")
        found = messages(lines)
        self.assertEqual([(item["kind"], item["count"]) for item in found], [("warning", 2), ("error", 1), ("warning", 1)])
        self.assertIn('File "a.py", line 3', "\n".join(found[1]["context"]))

    def test_gradient_spikes(self) -> None:
        rows: List[Dict[str, Any]] = [{"step": i, "grad_norm": 1.0} for i in range(10)]
        rows[4]["grad_norm"], rows[7]["grad_norm"] = 40.0, float("inf")
        self.assertEqual([row["step"] for row in grad_spikes(rows)], [4, 7])
        self.assertEqual(grad_spikes(rows[:2]), [])

    @unittest.skipUnless(HAS_NUMERIC, "numpy, pandas and pyarrow are required")
    def test_the_summary_for_the_diagnosis(self) -> None:
        from solarevo.diagnose.pv_diagnose import training_log_summary

        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            self.assertIsNone(training_log_summary(run, run / "train.log"))
            history = [{"step": i, "loss": 1 / i, "grad_norm": 100.0 if i == 50 else 1.0, "learning_rate": 1e-3} for i in range(1, 101)]
            history += [{"step": 100, "eval_loss": float("nan")}, {"step": 100, "train_loss": 0.05}]
            state = run / "train/hf/checkpoint-100/trainer_state.json"
            state.parent.mkdir(parents=True)
            state.write_text(json.dumps({"log_history": history}), encoding="utf-8")
            (run / "train.log").write_text("UserWarning: a\nUserWarning: a\nRuntimeError: b\n", encoding="utf-8")
            summary = training_log_summary(run, run / "train.log") or {}
            self.assertEqual((summary["warnings_count"], summary["errors_count"]), (1, 1))
            milestones = summary["milestones"]
            self.assertTrue(all(6 <= len(column) <= 8 for column in milestones.values()), milestones)
            self.assertEqual((milestones["step"][0], milestones["step"][-1]), (1, 100))
            self.assertEqual(set(milestones), {"step", "train_loss", "grad_norm", "lr"})
            self.assertEqual(summary["eval_milestones"], {"step": [100], "eval_loss": ["nan"]})
            self.assertEqual(summary["grad_spikes"], {"count": 1, "largest": [{"step": 50, "grad_norm": 100.0}]})
            json.dumps(summary, allow_nan=False)
            for text in ("{}", "[]", "not json", '{"log_history": 3}', '{"log_history": [1, {"loss": "x"}]}'):
                state.write_text(text, encoding="utf-8")
                self.assertNotIn("milestones", training_log_summary(run, run / "train.log") or {})


class ArchCase(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()

    def tools(self, verifier: Any = None, **files: Any) -> ToolRegistry:
        write_workspace(self.root, **files)
        ctx = ToolContext(self.root, model_dir="forecast_backbones/exp_m6", l1_verifier=verifier)
        return ToolRegistry(ctx, ["inspect_model_arch"])

    def look(self, tools: ToolRegistry, exp_id: str = "exp_0") -> Dict[str, Any]:
        response = tools.dispatch("inspect_model_arch", {"exp_id": exp_id})
        self.assertTrue(response.ok, response.error)
        text = json.dumps(response.result, allow_nan=False)
        self.assertNotIn(str(self.root), text)
        self.assertLess(len(text), 3000)
        self.assertFalse([name for name in sys.modules if name.startswith("forecast_backbones")])
        return response.result or {}


class StaticArchTest(ArchCase):
    CONFIG_TEXT = "model:\n  d_model: 64\n  name: tiny\ntrain:\n  lr: 0.001\ncontext: 672\n"

    def test_without_a_verifier_the_source_is_read(self) -> None:
        marker = self.root / "executed"
        model = f"open({str(marker)!r}, 'w')\n" + mutate()
        result = self.look(self.tools(model=model, config=self.CONFIG_TEXT))
        self.assertFalse(marker.exists())
        self.assertEqual(result["source"], "static")
        self.assertIn("model.d_model=64", result["architecture"])
        self.assertIn("train.lr=0.001", result["architecture"])
        self.assertIn("net = nn.Linear", result["architecture"])
        self.assertRegex(result["architecture"], r"TinyModel transformer_models\.py:L\d+-L\d+")

    def test_code_and_config_that_cannot_be_read(self) -> None:
        bomb = "a: &a [x, x, x, x, x, x, x, x, x]\n" + "".join(
            f"{b}: &{b} [{', '.join([f'*{a}'] * 9)}]\n" for a, b in zip("abcdefgh", "bcdefghi")) + "model: *i\n"
        for model, config in (("def broken(:\n", "a: [\n"), (DEEP, bomb), ("", ""), ("x = '\0'\n", "- 1\n")):
            with self.subTest(model[:10]):
                self.assertEqual(self.look(self.tools(model=model, config=config))["source"], "static")

    def test_a_verifier_that_cannot_run_leaves_the_static_view(self) -> None:
        def fails(workspace: Path, node: Any) -> Any:
            (workspace / ENTRY).write_text("left behind\n", encoding="utf-8")
            raise RuntimeError(f"no torch in {workspace}")

        tools = self.tools(fails)
        self.assertEqual(self.look(tools)["source"], "static")
        self.assertIn("TinyModel", (self.root / ENTRY).read_text(encoding="utf-8"))

    def test_an_unchecked_version_gets_no_free_check(self) -> None:
        calls: List[str] = []
        tools = self.tools(lambda workspace, node: (calls.append(node.exp_id), (True, {}))[1])
        tools.dispatch("apply_patch", {"file_path": ENTRY, "mode": "write_file", "action_type": "Follow-up", "hypothesis": "Something new here.",
                                       "replacement": "class Other:\n    pass\n"})
        self.assertIn("Other", self.look(tools, "exp_1")["architecture"])
        self.assertEqual(calls, [])
        tools.ctx.l1_retries_used = 2
        self.look(tools, "exp_0")  # of another version than the current one
        self.assertEqual(tools.ctx.l1_retries_used, 2)
        self.look(tools, "exp_0")
        self.assertEqual(calls, ["exp_0"])
        self.assertEqual(tools.ctx.current_exp_id, "exp_1")
        self.assertIn("Other", (self.root / ENTRY).read_text(encoding="utf-8"))
        self.assertEqual(tools.dispatch("inspect_model_arch", {"exp_id": "exp_5"}).error["code"], "UNKNOWN_EXP_ID")

    def test_a_forged_trace_is_not_believed(self) -> None:
        for forged in ({"modules": 3}, {"modules": [["a\nb" * 500, "C", 1]] * 500, "flow": [[1]], "config": {"a": {"b": 1}}}, {"config": []}):
            with self.subTest(str(forged)[:30]):
                tools = self.tools()
                tools.ctx.lineage["exp_0"].arch_summary = forged
                self.look(tools)


@unittest.skipUnless(HAS_TORCH, "torch, transformers and yaml are required")
class TracedArchTest(ArchCase):
    MODEL = mutate(("        self.net = nn.Linear(self.context_length, self.prediction_length)\n",
                    "        self.config.setdefault('width', 32)\n"
                    "        self.net = nn.Sequential(nn.Linear(self.context_length, 32), nn.ReLU(), nn.Linear(32, self.prediction_length))\n"))

    def test_l1_leaves_the_architecture_on_the_node_and_the_tool_shows_it(self) -> None:
        tools = self.tools(make_l1_verifier(), model=self.MODEL)
        result = self.look(tools)  # exp_0 never had an L1 check of its own
        self.assertEqual(result["source"], "traced")
        text = result["architecture"]
        self.assertIn("width=32", text)  # set by the constructor, not in the file
        self.assertRegex(text, r"net Sequential 27\.9K 100%")
        self.assertRegex(text, r"net\.0 Linear \[2, ?672\] -> \[2, ?32\]")
        self.assertLess(text.index("net.0 Linear ["), text.index("net.2 Linear ["))
        self.assertIn("TinyModel transformer_models.py:L", text)

        tools.dispatch("apply_patch", {"file_path": CONFIG, "mode": "write_file", "action_type": "Follow-up", "hypothesis": "Only a comment here.",
                                       "replacement": "context: 672\nhorizon: 192\nextra: 1\n"})
        response = tools.dispatch("verify_and_run", {"mode": "l1"})
        self.assertTrue(response.ok, response.error)
        self.assertNotIn("arch", json.dumps(response.result))
        self.assertEqual(tools.ctx.lineage["exp_1"].arch_summary["config"]["extra"], 1)

    def test_a_model_that_only_the_trace_breaks_still_passes(self) -> None:
        # The third forward pass is the traced one: training and inference come first.
        broken = self.MODEL.replace("        cap = batch_dict", "        self.calls = getattr(self, 'calls', 0) + 1\n"
                                    "        if self.calls > 2:\n            import time; time.sleep(600)\n        cap = batch_dict")
        tools = self.tools(make_l1_verifier(), model=self.MODEL)
        tools.dispatch("apply_patch", {"file_path": ENTRY, "mode": "write_file", "action_type": "Follow-up", "hypothesis": "Sleep when it is traced.",
                                       "replacement": broken})
        response = tools.dispatch("verify_and_run", {"mode": "l1"})
        self.assertTrue(response.ok, response.error)
        self.assertEqual(self.look(tools, "exp_1")["source"], "static")


if __name__ == "__main__":
    unittest.main()
