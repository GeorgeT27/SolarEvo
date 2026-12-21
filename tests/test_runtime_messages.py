"""Unit tests for model-agnostic assistant message normalization."""

from __future__ import annotations

import json
import unittest
from types import SimpleNamespace

from solarevo.runtime.messages import drop_nulls, normalize_assistant_message, split_reasoning

L1_CALL = {
    "id": "call_a",
    "type": "function",
    "function": {"name": "verify_and_run", "arguments": '{"mode": "l1"}'},
}


class TestNormalizeAssistantMessage(unittest.TestCase):
    def test_deepseek_reasoning_content_with_null_content(self) -> None:
        msg = normalize_assistant_message(
            {
                "role": "assistant",
                "content": None,
                "reasoning_content": "Ramp error dominates.",
                "tool_calls": [{**L1_CALL, "index": 0}],
                "refusal": None,
            }
        )
        self.assertEqual(
            msg,
            {
                "role": "assistant",
                "reasoning": "Ramp error dominates.",
                "content": "",
                "tool_calls": [L1_CALL],
                "loss_mask": 1,
            },
        )

    def test_sdk_style_objects_are_supported(self) -> None:
        call = SimpleNamespace(
            id="call_a",
            type="function",
            function=SimpleNamespace(name="verify_and_run", arguments='{"mode": "l1"}'),
        )
        msg = normalize_assistant_message(
            SimpleNamespace(role="assistant", content=None, reasoning_content="why", tool_calls=[call])
        )
        self.assertEqual(msg["reasoning"], "why")
        self.assertEqual(msg["tool_calls"], [L1_CALL])

    def test_vllm_reasoning_field_is_supported(self) -> None:
        msg = normalize_assistant_message({"content": "body", "reasoning": "why"})
        self.assertEqual((msg["reasoning"], msg["content"]), ("why", "body"))

    def test_qwen_think_and_thought_tags_are_split_from_content(self) -> None:
        for tag in ("think", "thought"):
            with self.subTest(tag=tag):
                msg = normalize_assistant_message(
                    {"content": f"<{tag}>\nstep 1\nstep 2\n</{tag}>\n\nRunning L1.", "tool_calls": [L1_CALL]}
                )
                self.assertEqual(msg["reasoning"], "step 1\nstep 2")
                self.assertEqual(msg["content"], "Running L1.")
                self.assertEqual(msg["tool_calls"], [L1_CALL])

    def test_empty_reasoning_content_falls_back_to_tags(self) -> None:
        msg = normalize_assistant_message({"content": "<think>why</think>ok", "reasoning_content": ""})
        self.assertEqual((msg["reasoning"], msg["content"]), ("why", "ok"))

    def test_reasoning_field_wins_and_leading_tag_block_is_removed(self) -> None:
        msg = normalize_assistant_message({"content": "<think>dup</think>ok", "reasoning_content": "why"})
        self.assertEqual((msg["reasoning"], msg["content"]), ("why", "ok"))

    def test_absent_optional_fields_are_omitted(self) -> None:
        msg = normalize_assistant_message({"content": "hi", "tool_calls": None})
        self.assertEqual(msg, {"role": "assistant", "content": "hi", "loss_mask": 1})

    def test_normalization_is_idempotent(self) -> None:
        once = normalize_assistant_message({"content": "<think>why</think>ok", "tool_calls": [L1_CALL]})
        self.assertEqual(normalize_assistant_message(once), once)

    def test_dict_arguments_and_missing_ids_become_openai_standard(self) -> None:
        msg = normalize_assistant_message(
            {"content": "", "tool_calls": [{"function": {"name": "verify_and_run", "arguments": {"mode": "l1"}}}]},
            call_id_prefix="call_7",
        )
        self.assertEqual(msg["tool_calls"], [{**L1_CALL, "id": "call_7_0"}])

    def test_null_arguments_are_stripped_but_malformed_json_is_kept_verbatim(self) -> None:
        def args(raw: str) -> str:
            call = {"id": "c", "function": {"name": "verify_and_run", "arguments": raw}}
            return normalize_assistant_message({"tool_calls": [call]})["tool_calls"][0]["function"]["arguments"]

        self.assertEqual(json.loads(args('{"mode": "l1", "exp_id": null}')), {"mode": "l1"})
        self.assertEqual(args('{"mode":"l1"}'), '{"mode":"l1"}')
        self.assertEqual(args('{"mode": '), '{"mode": ')

    def test_leaked_native_tool_markup_never_reaches_the_message(self) -> None:
        leaks = (
            'Checking.<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>verify_and_run\n{}<｜tool▁calls▁end｜>',
            'Checking.\n<｜DSML｜function_calls>\n<｜DSML｜invoke name="verify_and_run">\n</｜DSML｜invoke>',
            "Checking.<｜end▁of▁sentence｜>",
            "Checking.<|im_end|>",
        )
        for leak in leaks:
            with self.subTest(leak=leak):
                self.assertEqual(normalize_assistant_message({"content": leak})["content"], "Checking.")


class TestSplitReasoning(unittest.TestCase):
    def test_missing_open_tag_because_template_prefilled_it(self) -> None:
        self.assertEqual(split_reasoning("why\n</think>\n\nbody"), ("why", "body"))

    def test_truncated_block_without_close_tag(self) -> None:
        self.assertEqual(split_reasoning("<think>\nwhy so"), ("why so", ""))

    def test_multiple_blocks_are_joined(self) -> None:
        self.assertEqual(split_reasoning("<think>a</think>x <think>b</think>y"), ("a\n\nb", "x y"))

    def test_plain_text_is_untouched(self) -> None:
        self.assertEqual(split_reasoning("no tags, 1 < 2"), ("", "no tags, 1 < 2"))


class TestDropNulls(unittest.TestCase):
    def test_recursive(self) -> None:
        self.assertEqual(drop_nulls({"a": None, "b": [{"c": None, "d": 0}], "e": ""}), {"b": [{"d": 0}], "e": ""})


if __name__ == "__main__":
    unittest.main()
