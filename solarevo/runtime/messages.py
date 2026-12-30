"""Model-agnostic message normalization shared by the environment, runner and exporter.

DeepSeek returns its chain of thought in `message.reasoning_content` (newer vLLM
releases call the field `reasoning`), while Qwen may inline `<think>...</think>` in
`message.content`. Everything is reduced to one structured shape:

    {"role": "assistant", "reasoning"?, "content", "tool_calls"?, "loss_mask": 1}

Optional keys are omitted instead of being set to null.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

_THINK_BLOCK = re.compile(r"<(think|thought)>(.*?)</\1>", re.DOTALL)
_LEADING_THINK_BLOCK = re.compile(r"\s*<(think|thought)>.*?</\1>", re.DOTALL)
_OPEN_TAG = re.compile(r"\s*<(?:think|thought)>")
_CLOSE_TAG = re.compile(r"</(?:think|thought)>")

# DeepSeek special tokens use fullwidth bars, e.g. <｜tool▁calls▁begin｜>, <｜DSML｜invoke ...>.
_NATIVE_TOOL_MARKUP = re.compile(r"<｜(?:tool|DSML).*", re.DOTALL)
_SPECIAL_TOKEN = re.compile(r"</?｜[^<>\n]*>|<\|(?:im_start|im_end|endoftext)\|>")


def drop_nulls(value: Any) -> Any:
    """Recursively remove dict keys whose value is None."""
    if isinstance(value, dict):
        return {k: drop_nulls(v) for k, v in value.items() if v is not None}
    if isinstance(value, (list, tuple)):
        return [drop_nulls(v) for v in value]
    return value


def compact_json(value: Any) -> str:
    """JSON for the model's context: without spaces, number-heavy content takes about 15 % fewer tokens."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def tools_schema_version(schemas: List[Dict[str, Any]]) -> str:
    """Content hash identifying the exact tool schemas a trajectory was collected with."""
    canonical = json.dumps(schemas, sort_keys=True, ensure_ascii=False)
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def prompt_sha256(messages: Sequence[Dict[str, Any]]) -> str:
    """Hash of the [system, user] prompt that opens a segment: equal for siblings that started from the same prompt."""
    prompt = [{"role": message["role"], "content": message["content"]} for message in messages[:2]]
    if [message["role"] for message in prompt] != ["system", "user"]:
        raise ValueError("A segment must begin with a system and a user message.")
    return "sha256:" + hashlib.sha256(compact_json(prompt).encode("utf-8")).hexdigest()


def split_reasoning(text: str) -> Tuple[str, str]:
    """Split inline `<think>`/`<thought>` text into (reasoning, content)."""
    blocks = [m.group(2).strip() for m in _THINK_BLOCK.finditer(text)]
    if blocks:
        return "\n\n".join(b for b in blocks if b), _THINK_BLOCK.sub("", text).strip()

    opened = _OPEN_TAG.match(text)
    if opened:  # generation was truncated before the closing tag
        return text[opened.end() :].strip(), ""

    closed = _CLOSE_TAG.search(text)
    if closed:  # the chat template prefilled the opening tag in the prompt
        return text[: closed.start()].strip(), text[closed.end() :].strip()
    return "", text.strip()


def parse_tool_arguments(arguments: Any) -> Optional[Dict[str, Any]]:
    """Return tool arguments as a dict, or None if they are not a JSON object that can be stored as UTF-8."""
    try:
        if isinstance(arguments, str):
            arguments = json.loads(arguments)  # ValueError also for integers of thousands of digits
        if not isinstance(arguments, dict):
            return None
        # Half of an escaped emoji parses, but can be written neither to a file nor to the trace.
        json.dumps(arguments, ensure_ascii=False).encode("utf-8")
    except (ValueError, RecursionError):
        return None
    return arguments


def normalize_assistant_message(message: Any, *, call_id_prefix: str = "call") -> Dict[str, Any]:
    """Convert an OpenAI-style assistant message (dict or SDK object) to the trace shape.

    Idempotent, so the runner and the environment may both apply it.
    """
    text = _encodable(_get(message, "content") or "")
    explicit = _encodable(_get(message, "reasoning_content") or _get(message, "reasoning") or "").strip()
    if explicit:
        reasoning, content = explicit, _LEADING_THINK_BLOCK.sub("", text, count=1) if _OPEN_TAG.match(text) else text
    else:
        reasoning, content = split_reasoning(text)

    normalized: Dict[str, Any] = {"role": "assistant"}
    reasoning = _strip_native_markup(reasoning)
    if reasoning:
        normalized["reasoning"] = reasoning
    normalized["content"] = _strip_native_markup(content)
    raw_calls = _get(message, "tool_calls")
    tool_calls: List[Dict[str, Any]] = []
    for i, tool_call in enumerate(raw_calls if isinstance(raw_calls, (list, tuple)) else []):
        call = _normalize_tool_call(tool_call, f"{call_id_prefix}_{i}")
        if any(call["id"] == other["id"] for other in tool_calls):  # servers reject a history with two answers to one id
            call["id"] = f"{call_id_prefix}_{i}"
        tool_calls.append(call)
    if tool_calls:
        normalized["tool_calls"] = tool_calls
    normalized["loss_mask"] = 1
    return normalized


def _normalize_tool_call(tool_call: Any, fallback_id: str) -> Dict[str, Any]:
    function = _get(tool_call, "function")
    raw = _get(function, "arguments")
    parsed = parse_tool_arguments({} if raw is None else raw)
    if parsed is None:
        # Malformed arguments are kept verbatim: they are what the model produced.
        arguments = raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False)
    elif isinstance(raw, str) and None not in parsed.values():
        arguments = raw
    else:
        arguments = json.dumps({k: v for k, v in parsed.items() if v is not None}, ensure_ascii=False)
    return {
        "id": _encodable(_get(tool_call, "id") or fallback_id),
        "type": "function",
        "function": {"name": _encodable(_get(function, "name") or ""), "arguments": _encodable(arguments)},
    }


def _encodable(value: Any) -> str:
    """Replace lone surrogates: one of them would make the whole episode impossible to write.

    Some servers send a text as a list of parts, or a number where the API has a text; these must not end the episode.
    """
    if isinstance(value, (list, tuple)) and all(isinstance(_get(part, "text"), str) for part in value):
        value = "".join(_get(part, "text") for part in value)
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return text.encode("utf-8", errors="replace").decode("utf-8")


def _strip_native_markup(text: str) -> str:
    """Remove model-specific special tokens a server failed to parse out of the text."""
    return _SPECIAL_TOKEN.sub("", _NATIVE_TOOL_MARKUP.sub("", text)).strip()


def _get(obj: Any, key: str) -> Any:
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)
