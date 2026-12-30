"""Attack surface A: wrong paths and wrong patches, and whether the answers are enough to recover from them."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, Generator

from runtime_fixtures import act, finish, rollback, verify
from stub_agent import Action, ReactiveAgent, Sandbox, ScriptedAgent, View, listed_files, model, read, replace, write


class SandboxCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def sandbox(self, **options: Any) -> Sandbox:
        return Sandbox(self.root, **options)


class TestSelfRescue(SandboxCase):
    """These agents know no path. Every path they use comes out of an answer."""

    def improve(self, path: str, view: View) -> Generator[Action, View, None]:
        """Read the file, change what it says, verify, train and submit."""
        view = yield act(read(path))
        line = next(line for line in view.reply["result"]["content"].splitlines() if "GAIN" in line).split(": ", 1)[1]
        view = yield act(replace(path, line, "GAIN = 3"))
        version = view.reply["result"]["exp_id"]
        yield act(verify("l1"))
        yield act(verify("l2"))
        yield act(finish(version))

    def assert_submitted(self, outcome: Any, changed: str) -> None:
        self.assertEqual(outcome.record["termination_reason"], "finish")
        self.assertEqual(outcome.ctx.current_exp_id, "exp_1")
        self.assertEqual(outcome.ctx.lineage["exp_1"].changed_files, [changed])
        self.assertIn("GAIN = 3", outcome.record["segments"][0]["messages"][-3]["content"] + outcome.ctx.lineage["exp_1"].diff_summary)

    def test_from_the_list_of_files(self) -> None:
        """An experiment is taken for a directory; only ``error.files`` tells where the code is."""
        def play(view: View) -> Generator[Action, View, None]:
            view = yield act(read("exp_0/model.py"))
            self.assertEqual(view.error["code"], "READ_FORBIDDEN")
            (code,) = [path for path in listed_files(view.error) if path.endswith(".py")]
            yield from self.improve(code, view)

        sandbox = self.sandbox()
        self.assert_submitted(sandbox.run(ReactiveAgent(play)), sandbox.entry)

    def test_from_the_suggestion(self) -> None:
        def play(view: View) -> Generator[Action, View, None]:
            view = yield act(write("exp_1/net_entry.py", model(2)))
            self.assertEqual(view.error["code"], "WRITE_FORBIDDEN")
            yield from self.improve(view.error["did_you_mean"][0], view)

        sandbox = self.sandbox()
        self.assert_submitted(sandbox.run(ReactiveAgent(play)), sandbox.entry)

    def test_from_the_outline(self) -> None:
        """The block to replace is invented. The outline names the real definitions and their lines."""
        def play(view: View) -> Generator[Action, View, None]:
            view = yield act(read("net_entry.py"))
            path = view.error["did_you_mean"][0]
            view = yield act(replace(path, "class SolarTransformer(nn.Module):", "class Better:"))
            self.assertEqual(view.error["code"], "TARGET_NOT_FOUND")
            self.assertIn("Model", json.dumps(view.error["outline"]))
            yield from self.improve(path, view)

        sandbox = self.sandbox()
        self.assert_submitted(sandbox.run(ReactiveAgent(play)), sandbox.entry)


class TestWrongPatches(SandboxCase):
    def test_every_wrong_path_is_answered_with_a_right_one(self) -> None:
        sandbox = self.sandbox()
        wrong = ["exp_1/net_entry.py", "net_entry.py", "forecast_backbones/exp_m6/transformer_models.py", "forecast_backbones/exp_1/net_entry.py",
            "./src/net_entry.py", "forecast_backbones/exp_custom_net2/net_entry.py"]
        outcome = sandbox.run(ScriptedAgent(*(act(read(path)) for path in wrong)))
        for path, reply in zip(wrong, outcome.replies):
            with self.subTest(path):
                self.assertFalse(reply["ok"])
                self.assertIn(sandbox.entry, listed_files(reply["error"]))
        self.assertEqual(outcome.ctx.used_trials, 0)

    def test_invented_and_ambiguous_blocks_change_nothing(self) -> None:
        sandbox = self.sandbox()
        outcome = sandbox.run(ScriptedAgent(act(replace(sandbox.entry, "self.gate = 1", "x = 1")), act(replace(sandbox.entry, "s", "t")),
                                            act(replace(sandbox.entry, "", "t"))))
        self.assertEqual(outcome.codes, ["TARGET_NOT_FOUND", "TARGET_AMBIGUOUS", "MISSING_TARGET_BLOCK"])
        self.assertEqual(list(outcome.ctx.lineage), ["exp_0"])

    def test_emptied_and_broken_files_never_reach_training(self) -> None:
        sandbox = self.sandbox(l1_verifier=lambda workspace, node: (bool((workspace / sandbox.entry).read_text()), {"message": "no model class"}))
        outcome = sandbox.run(ScriptedAgent(act(write(sandbox.entry, "")), act(verify("l1")), act(write(sandbox.entry, "def broken(:\n")),
            act(verify("l1")), act(verify("l2"))))
        self.assertEqual(outcome.codes, ["ok", "L1_CONTRACT_FAILED", "ok", "AST_SYNTAX_ERROR", "L1_REQUIRED_BEFORE_L2"])
        self.assertEqual(sandbox.trained, [])

    def test_sources_that_break_the_parser_are_syntax_errors(self) -> None:
        """Too deep for the parser (MemoryError), a null byte, too many brackets: a mistake of the model, not the end of the episode."""
        sandbox = self.sandbox(max_l1_retries=5)
        turns = [act(write(sandbox.entry, text), verify("l1")) for text in (f"x = {'-' * 200_000}1\n", "x = '\0'\n", f"x = {'(' * 5000}\n")]
        outcome = sandbox.run(ScriptedAgent(*turns, act(write(sandbox.entry, model(2)), verify("l1")), act(verify("l2"))))
        self.assertEqual(outcome.codes, ["ok", "AST_SYNTAX_ERROR"] * 3 + ["ok"] * 3)

    def test_a_patch_that_changes_nothing_is_refused(self) -> None:
        sandbox = self.sandbox()
        alias = sandbox.entry.replace("exp_custom_net", "custom_net")
        outcome = sandbox.run(ScriptedAgent(act(write(sandbox.entry, model(1))), act(write(alias, model(1))),
            act(replace(sandbox.entry, "GAIN = 1", "GAIN = 1"))))
        self.assertEqual(outcome.codes, ["NO_OP_PATCH"] * 3)
        self.assertEqual({reply["failure_tag"] for reply in outcome.replies}, {"FORMAT_ERR"})
        self.assertEqual((list(outcome.ctx.lineage), outcome.ctx.current_exp_id), (["exp_0"], "exp_0"))

    def test_an_empty_new_file_is_a_change(self) -> None:
        sandbox = self.sandbox()
        outcome = sandbox.run(ScriptedAgent(act(write(f"{sandbox.model_dir}/part/__init__.py", ""))))
        self.assertEqual(outcome.codes, ["ok"])

    def test_undoing_a_patch_by_hand_is_a_change(self) -> None:
        """Only a patch without any effect on its file is refused. A return to older code is a version of its own."""
        sandbox = self.sandbox()
        outcome = sandbox.run(ScriptedAgent(act(write(sandbox.entry, model(2))), act(write(sandbox.entry, model(1)))))
        self.assertEqual((outcome.codes, outcome.ctx.current_exp_id), (["ok", "ok"], "exp_2"))

    def test_files_that_cannot_be_written(self) -> None:
        sandbox = self.sandbox()
        paths = [sandbox.model_dir, f"{sandbox.entry}/part.py", f"{sandbox.model_dir}/{'n' * 300}.py", "a\0b", ""]
        outcome = sandbox.run(ScriptedAgent(*(act(write(path, model(2))) for path in paths)))
        self.assertNotIn("ok", outcome.codes)
        self.assertEqual(list(outcome.ctx.lineage), ["exp_0"])

    def test_new_files_belong_to_their_version(self) -> None:
        sandbox = self.sandbox()
        extra = f"{sandbox.model_dir}/parts/gate.py"
        outcome = sandbox.run(ScriptedAgent(act(write(extra, "x = 1\n")), act(rollback("exp_0")), act(read(extra)), act(rollback("exp_1")),
            act(read(extra))))
        self.assertEqual(outcome.codes, ["ok", "ok", "FILE_NOT_FOUND", "ok", "ok"])

    def test_a_backbone_with_the_names_of_m6_works_the_same(self) -> None:
        for name, entry in (("m6", "transformer_models.py"), ("custom_net", "net_entry.py")):
            with self.subTest(name), tempfile.TemporaryDirectory() as directory:
                sandbox = Sandbox(Path(directory), backbone=name, entry=entry)
                outcome = sandbox.run(ScriptedAgent(act(read("exp_1/" + entry)), act(write(sandbox.entry, model(2))), act(verify("l1")),
                    act(verify("l2")), act(finish("exp_1"))))
                self.assertEqual(outcome.replies[0]["error"]["did_you_mean"], [f"forecast_backbones/exp_{name}/{entry}"])
                self.assertEqual((outcome.record["termination_reason"], sandbox.trained), ("finish", ["exp_1"]))
                if name != "m6":
                    self.assertNotIn("m6", json.dumps([m for s in outcome.record["segments"] for m in s["messages"][1:]]).lower())


if __name__ == "__main__":
    unittest.main()
