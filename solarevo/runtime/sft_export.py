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
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from solarevo.tools import OPENAI_TOOL_SCHEMAS

from .external_hints import find_leaks, strip_block
from .messages import parse_tool_arguments, tools_schema_version

logger = logging.getLogger(__name__)

REASONING_MODES = ("think", "field", "drop")
HINT_LEAK_MODES = ("drop", "keep")
L3_VERDICTS = ("confirmed", "proxy_overfit", "neutral", "failed")  # of solarevo.verifiers.l3_filter
# Older schemas that only lack optional arguments or word things differently: every call recorded with them is valid today.
_COMPATIBLE_SCHEMA_VERSIONS = {
    "sha256:1dc26234599001bb",  # before apply_patch(target_region)
    "sha256:16523096e60aa063",  # before verify_and_run(mode='l2_hpo', hpo_space)
    "sha256:90d4982236ff6ea9",  # its descriptions named exp_m6 as an example path
    "sha256:946425cbf4c20f30",  # before its descriptions were shortened
}
_EPISODE_KEYS = ("episode_id", "station_id", "split_group", "model", "prompt_version", "best_exp_id", "policy",
                 "delta_arch", "delta_hpo", "n_l2_runs", "n_hpo_runs", "hpo_trials_total", "compact_tool_history")


def episode_to_sft_samples(
    episode: Dict[str, Any],
    *,
    reasoning_mode: str = "think",
    tools: Optional[List[Dict[str, Any]]] = None,
    strip_external_hints: bool = True,
    hint_leaks: str = "drop",
) -> List[Dict[str, Any]]:
    """Convert every segment of one trace record.

    Args:
        reasoning_mode: "think" inlines `<think>...</think>` in content (works for all Qwen
            templates), "field" emits `reasoning_content` (Qwen3/3.5 only: the Qwen2.5 template
            silently ignores it), "drop" removes reasoning.
        tools: Schemas to attach. Defaults to the current ones, which must match the version
            recorded in the trace.
        strip_external_hints: Remove the block of external hints from the prompts, so that the student learns
            to act without it. Raises ValueError if a prompt that had one has no intact block.
        hint_leaks: After stripping, some samples may still refer to the hints, in the reasoning or through a
            hypothesis in the lineage table. "drop" leaves these samples out, because they teach citing
            sources that are not there; "keep" marks them with ``metadata["hint_leaks"]``.

    Returns:
        Samples with `messages`, `tools`, a `loss_mask` aligned with `messages`, and `metadata`.
    """
    if reasoning_mode not in REASONING_MODES:
        raise ValueError(f"reasoning_mode must be one of {REASONING_MODES}, got '{reasoning_mode}'.")
    if hint_leaks not in HINT_LEAK_MODES:
        raise ValueError(f"hint_leaks must be one of {HINT_LEAK_MODES}, got '{hint_leaks}'.")
    if tools is None:
        tools = OPENAI_TOOL_SCHEMAS
        recorded, current = episode.get("tools_schema_version"), tools_schema_version(tools)
        if recorded != current and recorded not in _COMPATIBLE_SCHEMA_VERSIONS:
            raise ValueError(f"Trace used tool schemas {recorded}, current are {current}; pass the original `tools`.")

    if episode.get("compact_tool_history"):
        logger.warning("Episode %s was collected with compact_tool_history: the model saw shortened tool results, "
                       "but its samples contain the full ones", episode.get("episode_id"))

    samples = []
    hint_metas: List[Dict[str, Any]] = []  # a citation can come from any earlier segment, through the lineage table
    for segment in episode["segments"]:
        messages = segment["messages"]
        if strip_external_hints and "external_hints_meta" in segment:
            hint_metas.append(segment["external_hints_meta"])
            messages = [{**m, "content": strip_block(m["content"])} if i == 1 else m for i, m in enumerate(messages)]
        kept, dropped = _drop_format_error_turns(messages)
        kept, masked = _mask_refused_calls(kept)
        if not any(m["loss_mask"] for m in kept):
            continue
        metadata = {k: episode[k] for k in _EPISODE_KEYS if k in episode}
        metadata.update({k: v for k, v in segment.items() if k != "messages"})
        metadata.update(dropped_turns=dropped, masked_turns=masked)
        if strip_external_hints:
            metadata.pop("external_hints_meta", None)
            leaks = find_leaks(_model_text(kept), hint_metas) if hint_metas else []
            if leaks and hint_leaks == "drop":
                continue
            if leaks:
                metadata["hint_leaks"] = leaks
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
    strip_external_hints: bool = True,
    hint_leaks: str = "drop",
    drop_idle: bool = True,
    l3_verdicts: Optional[Union[str, Path]] = None,
    allowed_verdicts: Sequence[str] = ("confirmed",),
) -> int:
    """Convert a trace.jsonl file and return the number of samples written.

    See ``episode_to_sft_samples`` for the options. Samples dropped for citing hints are logged.
    ``drop_idle`` leaves out episodes without any L2 run and segments that only give up with trials left.
    With ``l3_verdicts``, a file of ``solarevo verify-l3``, only episodes with an allowed verdict are kept;
    those without any verdict are left out.
    """
    if unknown := sorted(set(allowed_verdicts) - set(L3_VERDICTS)):
        raise ValueError(f"Unknown verdicts {unknown}; choose from {L3_VERDICTS}")
    verdicts = None if l3_verdicts is None else read_verdicts(l3_verdicts)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    count = leaking = rejected = unjudged = idle = 0
    with Path(trace_path).open(encoding="utf-8") as source, output.open("w", encoding="utf-8") as sink:
        for line in source:
            if not line.strip():
                continue
            episode = json.loads(line)
            if verdicts is not None:
                verdict = verdicts.get(episode.get("episode_id"), {}).get("verdict")
                if verdict not in allowed_verdicts:
                    rejected += verdict is not None
                    unjudged += verdict is None
                    continue
            if drop_idle:
                active = [segment for segment in episode["segments"] if not _is_idle(episode, segment)]
                idle += len(episode["segments"]) - len(active)
                episode["segments"] = active
            samples = episode_to_sft_samples(
                episode, reasoning_mode=reasoning_mode, strip_external_hints=strip_external_hints, hint_leaks="keep"
            )
            for sample in samples:
                if hint_leaks == "drop" and "hint_leaks" in sample["metadata"]:
                    leaking += 1
                    continue
                sink.write(json.dumps(sample, ensure_ascii=False) + "\n")
                count += 1
    if leaking:
        logger.warning("Left out %d of %d samples that refer to the external hints", leaking, leaking + count)
    if idle:
        logger.warning("Left out %d idle segments: no L2 run in the episode, or given up with trials left", idle)
    if rejected or unjudged:
        logger.warning("Left out %d episodes by their L3 verdict and %d without one", rejected, unjudged)
    return count


def read_verdicts(path: Union[str, Path]) -> Dict[str, Dict[str, Any]]:
    """The last L3 verdict of each episode. A line cut off by a crash is skipped."""
    verdicts: Dict[str, Dict[str, Any]] = {}
    for number, line in enumerate(Path(path).read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            if record["verdict"] not in L3_VERDICTS:
                raise ValueError(record["verdict"])
            verdicts[record["episode_id"]] = record
        except (ValueError, KeyError, TypeError):
            logger.warning("%s, line %d is not a verdict and was ignored", path, number)
    return verdicts


def _is_idle(episode: Dict[str, Any], segment: Dict[str, Any]) -> bool:
    """Whether the segment belongs to an episode that measured nothing, or only submits exp_0 with trials left."""
    if episode.get("n_l2_runs") == 0 and not episode.get("n_hpo_runs"):  # older traces do not have the counts
        return True
    if segment.get("fold_reason") != "finish" or "exp_id" in segment or episode.get("best_exp_id") != "exp_0":
        return False
    reply = parse_tool_arguments(segment["messages"][-1]["content"]) or {}
    return reply.get("trajectory_budget", {}).get("remaining_trials", 0) > 0


def _model_text(messages: List[Dict[str, Any]]) -> str:
    """Everything written by the model: its own turns, and its hypotheses in the lineage table of the prompt."""
    parts = [messages[1]["content"]]
    for message in messages:
        if message["role"] == "assistant":
            parts += [message.get("reasoning") or "", message.get("content") or ""]
            for tool_call in message.get("tool_calls", []):
                parts += map(str, (parse_tool_arguments(tool_call["function"]["arguments"]) or {}).values())
    return "\n".join(parts)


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


def _mask_refused_calls(messages: List[Dict[str, Any]]) -> tuple[List[Dict[str, Any]], int]:
    """Do not train on turns with a call that was refused as FORMAT_ERR (wrong path, no such block, ...).

    They stay as context, because later turns react to the error. Failed L1 or L2 runs are not refusals.
    """
    masked, turn = set(), 0
    for index, message in enumerate(messages):
        if message["role"] == "assistant":
            turn = index
        elif message["role"] == "tool" and (parse_tool_arguments(message["content"]) or {}).get("failure_tag") == "FORMAT_ERR":
            masked.add(turn)
    return [{**m, "loss_mask": 0} if i in masked else m for i, m in enumerate(messages)], len(masked)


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


def add_export_arguments(parser: argparse.ArgumentParser) -> None:
    """Everything but the two paths, for ``solarevo export-sft`` and for this module run as a script."""
    parser.add_argument("--reasoning-mode", choices=REASONING_MODES, default="think")
    parser.add_argument("--strip-external-hints", action=argparse.BooleanOptionalAction, default=True,
                        help="remove paper cards and skills from the prompts")
    parser.add_argument("--hint-leaks", choices=HINT_LEAK_MODES, default="drop",
                        help="samples that still refer to them (default: leave out)")
    parser.add_argument("--drop-idle", action=argparse.BooleanOptionalAction, default=True,
                        help="leave out episodes without any L2 run, and segments that only give up with trials left")
    parser.add_argument("--l3-verdicts", help="output of `solarevo verify-l3`: export only episodes with an allowed verdict")
    parser.add_argument("--allowed-verdicts", help=f"comma-separated, of {', '.join(L3_VERDICTS)} (default: confirmed)")


def export_options(args: argparse.Namespace) -> Dict[str, Any]:
    """The arguments above for ``convert_trace_file``. Raises ValueError if they make no sense."""
    options = {name: getattr(args, name) for name in ("reasoning_mode", "strip_external_hints", "hint_leaks", "drop_idle")}
    if args.l3_verdicts is None:
        if args.allowed_verdicts is not None:
            raise ValueError("--allowed-verdicts needs --l3-verdicts")
        return options
    if not Path(args.l3_verdicts).is_file():
        raise ValueError(f"No such file: {args.l3_verdicts}")
    allowed = [name.strip() for name in (args.allowed_verdicts or "confirmed").split(",") if name.strip()]
    if not allowed or set(allowed) - set(L3_VERDICTS):
        raise ValueError(f"--allowed-verdicts must be of {', '.join(L3_VERDICTS)}, got {args.allowed_verdicts!r}")
    return {**options, "l3_verdicts": args.l3_verdicts, "allowed_verdicts": allowed}


def main() -> None:
    parser = argparse.ArgumentParser(description="Export trace.jsonl segments as Qwen SFT samples.")
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    add_export_arguments(parser)
    args = parser.parse_args()
    try:
        options = export_options(args)
    except ValueError as exc:
        parser.error(str(exc))
    count = convert_trace_file(args.trace, args.output, **options)
    print(f"Wrote {count} samples to {args.output}")


if __name__ == "__main__":
    main()
