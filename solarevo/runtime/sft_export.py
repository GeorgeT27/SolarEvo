"""Convert model-agnostic trace.jsonl segments to Qwen/HuggingFace SFT samples.

Each folded segment becomes one sample whose `messages` and `tools` go straight into
`tokenizer.apply_chat_template(messages, tools=tools)`. The student tokenizer renders its
own tool-call syntax (Hermes JSON for Qwen2.5/Qwen3, XML parameters for Qwen3.5).

Read the output with `json.loads` per line. `datasets.load_dataset("json")` merges the
differing `arguments` objects into one struct and fills the missing keys with null.

Usage: python -m solarevo.runtime.sft_export runs/trace.jsonl runs/sft.jsonl [--reasoning-mode think]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from solarevo.tools import OPENAI_TOOL_SCHEMAS

from .messages import parse_tool_arguments, tools_schema_version

REASONING_MODES = ("think", "field", "drop")
_EPISODE_KEYS = ("episode_id", "station_id", "split_group", "model", "prompt_version", "best_exp_id")


def episode_to_sft_samples(
    episode: Dict[str, Any],
    *,
    reasoning_mode: str = "think",
    tools: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Convert every segment of one trace record.

    Args:
        reasoning_mode: "think" inlines `<think>...</think>` in content (works for all Qwen
            templates), "field" emits `reasoning_content` (Qwen3/3.5 only: the Qwen2.5 template
            silently ignores it), "drop" removes reasoning.
        tools: Schemas to attach. Defaults to the current ones, which must match the version
            recorded in the trace.

    Returns:
        Samples with `messages`, `tools`, a `loss_mask` aligned with `messages`, and `metadata`.
    """
    if reasoning_mode not in REASONING_MODES:
        raise ValueError(f"reasoning_mode must be one of {REASONING_MODES}, got '{reasoning_mode}'.")
    if tools is None:
        tools = OPENAI_TOOL_SCHEMAS
        recorded, current = episode.get("tools_schema_version"), tools_schema_version(tools)
        if recorded != current:
            raise ValueError(f"Trace used tool schemas {recorded}, current are {current}; pass the original `tools`.")

    samples = []
    for segment in episode["segments"]:
        kept, dropped = _drop_format_error_turns(segment["messages"])
        if not any(m["role"] == "assistant" for m in kept):
            continue
        metadata = {k: episode[k] for k in _EPISODE_KEYS if k in episode}
        metadata.update({k: v for k, v in segment.items() if k != "messages"})
        metadata["dropped_turns"] = dropped
        samples.append(
            {
                "messages": [_to_template_message(m, reasoning_mode) for m in kept],
                "tools": tools,
                "loss_mask": [m["loss_mask"] for m in kept],
                "metadata": metadata,
            }
        )
    return samples


def convert_trace_file(
    trace_path: Union[str, Path],
    output_path: Union[str, Path],
    *,
    reasoning_mode: str = "think",
) -> int:
    """Convert a trace.jsonl file and return the number of samples written."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with Path(trace_path).open(encoding="utf-8") as source, output.open("w", encoding="utf-8") as sink:
        for line in source:
            if not line.strip():
                continue
            for sample in episode_to_sft_samples(json.loads(line), reasoning_mode=reasoning_mode):
                sink.write(json.dumps(sample, ensure_ascii=False) + "\n")
                count += 1
    return count


def _drop_format_error_turns(messages: List[Dict[str, Any]]) -> tuple[List[Dict[str, Any]], int]:
    """Drop assistant turns without a parseable tool call, along with the replies to them.

    They are bad targets, malformed arguments cannot be rendered by Qwen3.5, and the user
    nudge after a missing call makes Qwen3 templates strip `<think>` from every earlier turn.
    """
    kept: List[Dict[str, Any]] = []
    dropped, keeping = 0, True
    for message in messages:
        if message["role"] == "assistant":
            calls = message.get("tool_calls")
            keeping = bool(calls) and all(
                parse_tool_arguments(c["function"]["arguments"]) is not None for c in calls
            )
            dropped += not keeping
        if keeping:
            kept.append(message)
    return kept, dropped


def _to_template_message(message: Dict[str, Any], reasoning_mode: str) -> Dict[str, Any]:
    item = {k: v for k, v in message.items() if k not in ("loss_mask", "reasoning")}
    reasoning = message.get("reasoning")
    if reasoning and reasoning_mode == "think":
        item["content"] = f"<think>\n{reasoning}\n</think>\n\n{message['content']}"
    elif reasoning and reasoning_mode == "field":
        item["reasoning_content"] = reasoning
    if "tool_calls" in message:
        # Templates expect objects: Qwen2.5 double-encodes strings and Qwen3.5 raises on them.
        item["tool_calls"] = [
            {**c, "function": {**c["function"], "arguments": parse_tool_arguments(c["function"]["arguments"])}}
            for c in message["tool_calls"]
        ]
    return item


def main() -> None:
    parser = argparse.ArgumentParser(description="Export trace.jsonl segments as Qwen SFT samples.")
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reasoning-mode", choices=REASONING_MODES, default="think")
    args = parser.parse_args()
    count = convert_trace_file(args.trace, args.output, reasoning_mode=args.reasoning_mode)
    print(f"Wrote {count} samples to {args.output}")


if __name__ == "__main__":
    main()
