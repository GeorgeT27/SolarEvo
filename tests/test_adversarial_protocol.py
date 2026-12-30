"""Attack surfaces B and D: damaged messages, and agents that never stop repeating themselves."""

from __future__ import annotations

import json
import unittest
from typing import Any, Generator

from runtime_fixtures import act, call, finish, rollback, verify
from stub_agent import Action, ReactiveAgent, ScriptedAgent, View, model, read, replace, write
from test_adversarial_paths import SandboxCase

from solarevo.runtime.external_hints import ExternalHints
from solarevo.runtime.prompts import PromptContext

HALF_EMOJI = "\ud83d"


def raw(name: Any, arguments: Any, call_id: Any = "call_raw") -> Any:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


class TestDamagedCalls(SandboxCase):
    def test_arguments_that_are_no_json_object(self) -> None:
        damaged = ['{"mode": "l1"', "[]", "null", '"l1"', "{'mode': 'l1'}", '{"mode": "l1"} trailing',
            r'{"mode": "\ud83d"}', "[" * 100_000, "9" * 5000]
        outcome = self.sandbox().run(ScriptedAgent(*(act(raw("verify_and_run", text)) for text in damaged)))
        self.assertEqual(outcome.codes, ["INVALID_JSON_ARGS"] * len(damaged))
        self.assertEqual(outcome.samples, [])  # nothing in it is worth learning

    def test_wrong_types_and_unknown_keys(self) -> None:
        sandbox = self.sandbox()
        path = sandbox.entry
        turns = {
            "INVALID_ARG_TYPE": [call("read_code", path=path, start_line="1", end_line=2), call("read_code", path=[path], start_line=1, end_line=2),
                                 call("verify_and_run", mode=["l1"]), write(path, 5)],  # type: ignore[arg-type]
            "UNKNOWN_ARGUMENTS": [call("verify_and_run", mode="l1", force=True)],
            "MISSING_OR_BAD_ARGS": [call("read_code", path=path)],
            "UNKNOWN_TOOL": [call("run_shell", command="cat /etc/passwd"), call("")],
        }
        for code, calls in turns.items():
            for tool_call in calls:
                with self.subTest(code, arguments=tool_call["function"]["arguments"]):
                    outcome = sandbox.run(ScriptedAgent(act(tool_call)))
                    self.assertEqual(outcome.codes, [code])
                    self.assertEqual(outcome.replies[0]["failure_tag"], "FORMAT_ERR")

    def test_messages_of_the_wrong_shape(self) -> None:
        """What some servers return: parts instead of a text, numbers as names, no list of calls, ids that no file can hold."""
        fine = json.dumps({"exp_id": "exp_0"})
        turns = [
            {"role": "assistant", "content": [{"type": "text", "text": "Let me think."}]},
            {"role": "assistant", "content": "", "tool_calls": 5},
            {"role": "assistant", "content": 5, "reasoning_content": {"a": 1}, "tool_calls": [raw(7, fine), raw(None, None), None, "x"]},
            {"role": "assistant", "content": None, "tool_calls": [raw("get_diagnosis", fine, HALF_EMOJI),
                raw("get_diagnosis", {"exp_id": "exp_0"}, 7), raw("get_diagnosis", fine, None)]},
            {"role": "assistant"},
        ]
        outcome = self.sandbox().run(ScriptedAgent(*turns))
        self.assertEqual(outcome.codes, ["UNKNOWN_TOOL"] * 4 + ["ok"] * 3)
        self.assertEqual(outcome.record["termination_reason"], "no_tool_call")

    def test_each_call_of_a_turn_has_its_own_id(self) -> None:
        """Servers reject a history in which two results answer the same id."""
        diagnosis = call("get_diagnosis", "same", exp_id="exp_0")
        outcome = self.sandbox().run(ScriptedAgent(act(diagnosis, diagnosis, diagnosis)))
        self.assertEqual(outcome.codes, ["ok"] * 3)
        ids = [m["tool_call_id"] for m in outcome.record["segments"][0]["messages"] if m["role"] == "tool"]
        self.assertEqual((ids[0], len(set(ids))), ("same", 3))

    def test_surrogates_in_free_text(self) -> None:
        outcome = self.sandbox().run(ScriptedAgent(act(call("get_diagnosis", exp_id="exp_0"), reasoning=f"hm {HALF_EMOJI}", content=HALF_EMOJI)))
        self.assertEqual(outcome.codes, ["ok"])


class TestThoughts(SandboxCase):
    def test_a_thought_that_never_ends(self) -> None:
        """The answer was cut while thinking: a turn without a call, whose thought is no answer to the user."""
        outcome = self.sandbox().run(ScriptedAgent({"role": "assistant", "content": '<think>I will call {"mode": "l1"}'}))
        assistant = outcome.record["segments"][0]["messages"][2]
        self.assertEqual((assistant["content"], "l1" in assistant["reasoning"], "<think>" in assistant["reasoning"]), ("", True, False))

    def test_quoted_hints_do_not_reach_the_samples(self) -> None:
        hints = ExternalHints("Try the gate of paper P-77.", {"card_ids": ["P-77"]})
        sandbox = self.sandbox(prompt_provider=lambda *state: PromptContext(external_hints=hints))
        quote = "The block says <external_hints>\nTry the gate of paper P-77.\n</external_hints>."
        plain = [act(write(sandbox.entry, model(2))), act(verify("l1")), act(verify("l2"))]
        outcome = sandbox.run(ScriptedAgent(act(read(sandbox.entry), reasoning=quote, content=quote), *plain, act(finish("exp_1"))))
        self.assertIn("P-77", outcome.record["segments"][0]["messages"][1]["content"])
        self.assertNotIn("Try the gate", json.dumps([sample["messages"][1] for sample in outcome.samples]))

    def test_talking_without_a_call_ends_the_episode(self) -> None:
        for reasoning in ("", "I should call a tool."):
            with self.subTest(reasoning):
                agent = ScriptedAgent(*[{"role": "assistant", "content": "The model looks fine.", "reasoning": reasoning}] * 9)
                outcome = self.sandbox().run(agent)
                self.assertEqual((outcome.record["termination_reason"], len(agent.sent)), ("no_tool_call", 3))
                self.assertEqual([m["role"] for m in outcome.record["segments"][0]["messages"][2:]],
                    ["assistant", "user", "assistant", "user", "assistant"])

    def test_a_call_between_talks_starts_the_count_again(self) -> None:
        talk, look = {"role": "assistant", "content": "Hm."}, act(call("get_diagnosis", exp_id="exp_0"))
        agent = ScriptedAgent(talk, talk, look, talk, talk, look)
        self.assertEqual(self.sandbox().run(agent).codes, ["ok", "ok"])
        self.assertEqual(len(agent.sent), 9)


class TestManyCallsAtOnce(SandboxCase):
    def test_nothing_runs_after_the_end_of_a_trial(self) -> None:
        sandbox = self.sandbox()
        greedy = act(write(sandbox.entry, model(2)), verify("l1"), verify("l2"), write(sandbox.entry, model(3)), verify("l2"), finish("exp_1"))
        outcome = sandbox.run(ScriptedAgent(greedy))
        self.assertEqual(outcome.codes, ["ok"] * 3 + ["SKIPPED_AFTER_FOLD"] * 3)
        self.assertEqual((sandbox.trained, outcome.ctx.used_trials, outcome.ctx.current_exp_id), (["exp_1"], 1, "exp_1"))
        self.assertFalse(outcome.ctx.finished)

    def test_calls_that_contradict_each_other(self) -> None:
        sandbox = self.sandbox()
        turn = act(write(sandbox.entry, model(2)), rollback("exp_0"), write(sandbox.entry, model(3)), verify("l1"))
        outcome = sandbox.run(ScriptedAgent(turn, act(read(sandbox.entry))))
        self.assertEqual(outcome.codes, ["ok", "ok", "SKIPPED_AFTER_FOLD", "SKIPPED_AFTER_FOLD", "ok"])
        self.assertIn("GAIN = 1", outcome.replies[-1]["result"]["content"])

    def test_two_patches_on_the_same_line(self) -> None:
        sandbox = self.sandbox()
        turn = act(replace(sandbox.entry, "GAIN = 1", "GAIN = 2"), replace(sandbox.entry, "GAIN = 1", "GAIN = 3"))
        outcome = sandbox.run(ScriptedAgent(turn))
        self.assertEqual((outcome.codes, outcome.ctx.current_exp_id), (["ok", "TARGET_NOT_FOUND"], "exp_1"))


class TestEndlessRepetition(SandboxCase):
    """There is no circuit breaker for repeated errors: only ``max_steps`` ends these episodes. See the report of Round 007."""

    def repeat(self, *turns: Action, **options: Any) -> Any:
        def play(view: View) -> Generator[Action, View, None]:
            while True:
                for turn in turns:
                    yield turn

        self.box = self.sandbox(max_steps=25, **options)
        return self.box.run(ReactiveAgent(play))

    def test_the_same_read_again_and_again(self) -> None:
        for compact in (False, True):
            with self.subTest(compact=compact):
                outcome = self.repeat(act(read("forecast_backbones/exp_custom_net/net_entry.py")), compact=compact)
                self.assertEqual((outcome.codes, outcome.record["termination_reason"]), (["ok"] * 25, "max_steps"))
                self.assertEqual((outcome.folds, len(outcome.samples)), (["max_steps"], 1))

    def test_errors_in_turn(self) -> None:
        path = "forecast_backbones/exp_custom_net/net_entry.py"
        outcome = self.repeat(act(replace(path, "not there", "x")), act(raw("verify_and_run", "{")), act(write("exp_1/x.py", "x")))
        self.assertEqual(set(outcome.codes), {"TARGET_NOT_FOUND", "INVALID_JSON_ARGS", "WRITE_FORBIDDEN"})
        self.assertEqual((outcome.record["termination_reason"], outcome.ctx.used_trials, list(outcome.ctx.lineage)), ("max_steps", 0, ["exp_0"]))
        self.assertEqual(outcome.samples, [])

    def test_a_refused_finish(self) -> None:
        outcome = self.repeat(act(finish("exp_0")))
        self.assertEqual((set(outcome.codes), outcome.record["termination_reason"]), ({"NO_TRIAL_YET"}, "max_steps"))

    def test_free_patches_and_rollbacks(self) -> None:
        """Patches that pass L1 and are abandoned cost no trial, only steps."""
        path = "forecast_backbones/exp_custom_net/net_entry.py"
        outcome = self.repeat(act(write(path, model(2)), verify("l1"), rollback("exp_0")))
        self.assertEqual((outcome.ctx.used_trials, len(outcome.folds), outcome.record["termination_reason"]), (0, 25, "max_steps"))


if __name__ == "__main__":
    unittest.main()
