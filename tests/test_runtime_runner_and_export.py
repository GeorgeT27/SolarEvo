"""Unit tests for the OpenAI driver, trace.jsonl persistence and Qwen SFT export."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

from runtime_fixtures import call, finish, make_context, patch, verify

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
        self.run_episode([qwen(finish("exp_0"), body="Submitting.")])
        assistant = self.records()[0]["segments"][0]["messages"][2]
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
        episode = self.episode([qwen(finish("exp_0"), body="Submitting.")])
        field = episode_to_sft_samples(episode, reasoning_mode="field")[0]["messages"][2]
        self.assertEqual((field["reasoning_content"], field["content"]), ("why", "Submitting."))
        dropped = episode_to_sft_samples(episode, reasoning_mode="drop")[0]["messages"][2]
        self.assertEqual(dropped["content"], "Submitting.")
        self.assertNotIn("reasoning_content", dropped)
        with self.assertRaises(ValueError):
            episode_to_sft_samples(episode, reasoning_mode="typo")

    def test_format_error_turns_are_dropped_so_earlier_reasoning_survives(self) -> None:
        malformed = {"id": "c", "type": "function", "function": {"name": "verify_and_run", "arguments": '{"mode": '}}
        episode = self.episode(
            [deepseek(patch()), {"content": "Done?"}, deepseek(malformed), deepseek(finish("exp_1"))]
        )
        (sample,) = episode_to_sft_samples(episode)
        self.assertEqual([m["role"] for m in sample["messages"]], ["system", "user"] + ["assistant", "tool"] * 2)
        self.assertEqual(sample["metadata"]["dropped_turns"], 2)

    def test_schema_version_mismatch_is_rejected_unless_tools_given(self) -> None:
        episode = self.episode([deepseek(finish("exp_0"))])
        episode["tools_schema_version"] = "other"
        with self.assertRaises(ValueError):
            episode_to_sft_samples(episode)
        tools = [{"type": "function", "function": {"name": "old"}}]
        self.assertEqual(episode_to_sft_samples(episode, tools=tools)[0]["tools"], tools)

    def test_convert_trace_file(self) -> None:
        self.episode([deepseek(finish("exp_0"))])
        self.episode([deepseek(finish("exp_0"))])
        out = self.root / "sft" / "train.jsonl"
        self.assertEqual(convert_trace_file(self.trace, out), 2)
        rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([r["loss_mask"] for r in rows], [[0, 0, 1, 0]] * 2)


if __name__ == "__main__":
    unittest.main()
