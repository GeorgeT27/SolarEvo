"""Unit tests for the OpenAI driver, trace.jsonl persistence and Qwen SFT export."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

from runtime_fixtures import call, finish, make_context, patch, score_baseline, verify

from solarevo.runtime import SolarEvoEnv, TraceLogger
from solarevo.runtime.llm_client import OpenAIChatClient, to_wire_messages
from solarevo.runtime.runner import OpenAIRunner
from solarevo.runtime.sft_export import convert_trace_file, episode_to_sft_samples
from solarevo.tools import OPENAI_TOOL_SCHEMAS


class ScriptedSDK:
    """Stands in for `openai.OpenAI`; only the network boundary is replaced."""

    def __init__(self, replies: List[Any]) -> None:
        self.replies = list(replies)
        self.requests: List[Dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **request: Any) -> Any:
        self.requests.append(json.loads(json.dumps(request)))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(choices=[SimpleNamespace(message=reply)])


def deepseek(*calls: Dict[str, Any], why: str = "why") -> Dict[str, Any]:
    return {"role": "assistant", "content": None, "reasoning_content": why, "tool_calls": list(calls)}


def qwen(*calls: Dict[str, Any], why: str = "why", body: str = "") -> Dict[str, Any]:
    return {"role": "assistant", "content": f"<think>\n{why}\n</think>\n\n{body}", "tool_calls": list(calls)}


class RunnerTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.trace = self.root / "runs" / "trace.jsonl"

    def run_episode(self, replies: List[Any], **client_kwargs: Any) -> ScriptedSDK:
        sdk = ScriptedSDK(replies)
        env = SolarEvoEnv(make_context(self.root / "ws"), metadata={"episode_id": "ep_1", "station_id": "s1"})
        client = OpenAIChatClient("deepseek-test", client=sdk, **client_kwargs)
        OpenAIRunner(env, client, TraceLogger(self.trace)).run()
        return sdk

    def records(self) -> List[Dict[str, Any]]:
        return [json.loads(line) for line in self.trace.read_text(encoding="utf-8").splitlines()]


class TestRunnerTrace(RunnerTestCase):
    def test_deepseek_trace_keeps_reasoning_without_nulls(self) -> None:
        self.run_episode([deepseek(patch()), deepseek(verify("l1")), deepseek(verify("l2")), deepseek(finish("exp_1"))])
        (record,) = self.records()
        self.assertEqual((record["episode_id"], record["model"]), ("ep_1", "deepseek-test"))
        self.assertTrue(record["tools_schema_version"])
        assistant = record["segments"][0]["messages"][2]
        self.assertEqual(list(assistant), ["role", "reasoning", "content", "tool_calls", "loss_mask"])
        self.assertEqual((assistant["reasoning"], assistant["content"]), ("why", ""))
        self.assertNotIn("null", self.trace.read_text(encoding="utf-8"))

    def test_qwen_trace_splits_think_block(self) -> None:
        self.run_episode([qwen(score_baseline()), qwen(finish("exp_0"), body="Submitting.")])
        assistant = self.records()[0]["segments"][1]["messages"][2]
        self.assertEqual((assistant["reasoning"], assistant["content"]), ("why", "Submitting."))
        self.assertEqual(assistant["tool_calls"][0]["function"]["name"], "rollback_or_finish")

    def test_requests_replay_reasoning_and_restart_after_fold(self) -> None:
        sdk = self.run_episode(
            [deepseek(patch()), deepseek(verify("l1")), deepseek(verify("l2")), deepseek(finish("exp_1"))],
            temperature=0.7,
        )
        self.assertEqual([len(r["messages"]) for r in sdk.requests], [2, 4, 6, 2])
        self.assertEqual(sdk.requests[0]["tools"], OPENAI_TOOL_SCHEMAS)
        self.assertEqual(sdk.requests[0]["temperature"], 0.7)
        # DeepSeek returns HTTP 400 when tools are used and earlier reasoning is not passed back.
        self.assertEqual(sdk.requests[1]["messages"][2]["reasoning_content"], "why")
        self.assertNotIn("loss_mask", json.dumps(sdk.requests))

    def test_client_failure_still_persists_partial_trace(self) -> None:
        with self.assertRaises(ConnectionError):
            self.run_episode([deepseek(patch()), ConnectionError("down")])
        (record,) = self.records()
        self.assertEqual(record["termination_reason"], "runner_error")
        self.assertEqual(len(record["segments"]), 1)

    def test_wire_reasoning_field_is_configurable(self) -> None:
        history = [{"role": "assistant", "reasoning": "why", "content": "x", "loss_mask": 1}]
        self.assertEqual(to_wire_messages(history, "reasoning"), [{"role": "assistant", "content": "x", "reasoning": "why"}])
        self.assertEqual(to_wire_messages(history, None), [{"role": "assistant", "content": "x"}])


class TestSftExport(RunnerTestCase):
    def episode(self, replies: List[Any]) -> Dict[str, Any]:
        self.run_episode(replies)
        return self.records()[-1]

    def test_each_segment_becomes_one_template_ready_sample(self) -> None:
        episode = self.episode(
            [deepseek(patch()), deepseek(verify("l1")), deepseek(verify("l2")), deepseek(finish("exp_1"))]
        )
        samples = episode_to_sft_samples(episode)
        self.assertEqual(len(samples), 2)
        sample = samples[0]
        self.assertEqual(sample["tools"], OPENAI_TOOL_SCHEMAS)
        self.assertEqual(sample["loss_mask"], [0, 0, 1, 0, 1, 0, 1, 0])
        assistant = sample["messages"][4]
        self.assertEqual(assistant["content"], "<think>\nwhy\n</think>\n\n")
        # Qwen2.5 double-encodes string arguments and Qwen3.5 rejects them.
        self.assertEqual(assistant["tool_calls"][0]["function"]["arguments"], {"mode": "l1"})
        self.assertFalse(any({"loss_mask", "reasoning"} & set(m) for m in sample["messages"]))
        self.assertEqual(
            (sample["metadata"]["episode_id"], sample["metadata"]["exp_id"], sample["metadata"]["trial_index"]),
            ("ep_1", "exp_1", 1),
        )

    def test_reasoning_modes(self) -> None:
        episode = self.episode([qwen(score_baseline(), body="Measuring.")] + [qwen(finish("exp_0"))])
        field = episode_to_sft_samples(episode, reasoning_mode="field")[0]["messages"][2]
        self.assertEqual((field["reasoning_content"], field["content"]), ("why", "Measuring."))
        dropped = episode_to_sft_samples(episode, reasoning_mode="drop")[0]["messages"][2]
        self.assertEqual(dropped["content"], "Measuring.")
        self.assertNotIn("reasoning_content", dropped)
        with self.assertRaises(ValueError):
            episode_to_sft_samples(episode, reasoning_mode="typo")

    def test_format_error_turns_are_dropped_so_earlier_reasoning_survives(self) -> None:
        malformed = {"id": "c", "type": "function", "function": {"name": "verify_and_run", "arguments": '{"mode": '}}
        episode = self.episode(
            [deepseek(patch()), {"content": "Done?"}, deepseek(malformed), deepseek(verify("l1")), deepseek(verify("l2")), deepseek(finish("exp_1"))]
        )
        sample, _ = episode_to_sft_samples(episode)
        self.assertEqual([m["role"] for m in sample["messages"]], ["system", "user"] + ["assistant", "tool"] * 3)
        self.assertEqual(sample["metadata"]["dropped_turns"], 2)

    def test_schema_version_mismatch_is_rejected_unless_tools_given(self) -> None:
        episode = self.episode([deepseek(score_baseline()), deepseek(finish("exp_0"))])
        episode["tools_schema_version"] = "other"
        with self.assertRaises(ValueError):
            episode_to_sft_samples(episode)
        tools = [{"type": "function", "function": {"name": "old"}}]
        self.assertEqual(episode_to_sft_samples(episode, tools=tools)[0]["tools"], tools)

    def test_convert_trace_file(self) -> None:
        for _ in range(2):
            self.episode([deepseek(score_baseline()), deepseek(finish("exp_0"))])
        out = self.root / "sft" / "train.jsonl"
        self.assertEqual(convert_trace_file(self.trace, out), 2)
        rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([r["loss_mask"] for r in rows], [[0, 0, 1, 0]] * 2)  # without the segments that only give up

    def test_refused_calls_stay_as_context_but_are_not_trained_on(self) -> None:
        episode = self.episode([deepseek(call("read_code", path="nope.py", start_line=1, end_line=9)), deepseek(patch()),
                                deepseek(verify("l1")), deepseek(verify("l2")), deepseek(finish("exp_1"))])
        first, _ = episode_to_sft_samples(episode)
        self.assertEqual(first["loss_mask"], [0, 0, 0, 0, 1, 0, 1, 0, 1, 0])
        self.assertEqual((first["metadata"]["masked_turns"], first["metadata"]["dropped_turns"]), (1, 0))
        self.assertEqual(episode["segments"][0]["messages"][2]["loss_mask"], 1)  # the trace itself is not changed

    def test_a_failed_check_is_still_trained_on(self) -> None:
        """Only malformed calls are masked; an L1 failure is a normal step of the research."""
        broken = patch("def broken(:\n")
        episode = self.episode([deepseek(broken), deepseek(verify("l1")), deepseek(patch()), deepseek(verify("l1")),
                                deepseek(verify("l2")), deepseek(finish("exp_2"))])
        self.assertEqual(episode_to_sft_samples(episode)[0]["metadata"]["masked_turns"], 0)

    def test_a_segment_of_refused_calls_only_is_no_sample(self) -> None:
        episode = self.episode([deepseek(score_baseline()), deepseek(finish("exp_0"))])
        reply = episode["segments"][1]["messages"][3]
        reply["content"] = json.dumps({"ok": False, "failure_tag": "FORMAT_ERR"})
        self.assertEqual(len(episode_to_sft_samples(episode)), 1)

    def test_idle_trajectories_are_left_out_unless_asked_for(self) -> None:
        self.episode([deepseek(score_baseline()), deepseek(finish("exp_0"))])
        useful = self.records()[0]
        untried = {**useful, "n_l2_runs": 0}
        tuned = {**untried, "n_hpo_runs": 1}
        won = {**useful, "best_exp_id": "exp_1"}
        old = {key: value for key, value in untried.items() if key != "n_l2_runs"}
        spent = json.loads(json.dumps(useful).replace('\\"remaining_trials\\":2', '\\"remaining_trials\\":0'))
        self.assertNotEqual(spent, useful)
        out = self.root / "sft.jsonl"
        for name, episode, count in (("useful", useful, 1), ("untried", untried, 0), ("tuned", tuned, 1), ("won", won, 2),
                                     ("old trace", old, 1), ("spent", spent, 2)):
            with self.subTest(name):
                self.trace.write_text(json.dumps(episode) + "\n", encoding="utf-8")
                self.assertEqual(convert_trace_file(self.trace, out), count)
                self.assertEqual(convert_trace_file(self.trace, out, drop_idle=False), 2)


if __name__ == "__main__":
    unittest.main()
