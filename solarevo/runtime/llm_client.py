"""Thin stateless `/v1/chat/completions` client for DeepSeek, vLLM and compatible servers."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .messages import normalize_assistant_message


def to_wire_messages(messages: List[Dict[str, Any]], reasoning_field: Optional[str]) -> List[Dict[str, Any]]:
    """Convert trace messages to request messages, renaming or dropping `reasoning`."""
    wire = []
    for message in messages:
        item = {k: v for k, v in message.items() if k not in ("loss_mask", "reasoning")}
        if reasoning_field and message.get("reasoning"):
            item[reasoning_field] = message["reasoning"]
        wire.append(item)
    return wire


class OpenAIChatClient:
    """Calls Chat Completions and returns normalized assistant messages.

    Args:
        model: Model name sent to the server.
        base_url: Server URL; the OpenAI SDK default is used when omitted.
        api_key: API key; the SDK falls back to OPENAI_API_KEY when omitted.
        reasoning_field: Request field that carries earlier reasoning. DeepSeek requires
            `reasoning_content` whenever tools are sent and answers HTTP 400 without it.
            Recent vLLM releases use `reasoning`. None drops earlier reasoning.
        client: Pre-built SDK client; when given, base_url and api_key are ignored.
        request_params: Extra parameters for every request (temperature, max_tokens, ...).
    """

    def __init__(
        self,
        model: str,
        *,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        reasoning_field: Optional[str] = "reasoning_content",
        client: Any = None,
        **request_params: Any,
    ) -> None:
        if client is None:
            from openai import OpenAI  # optional dependency: only HTTP-driven runs need it

            client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model
        self.reasoning_field = reasoning_field
        self.request_params = request_params
        self._client = client

    def complete(self, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]]) -> Dict[str, Any]:
        response = self._client.chat.completions.create(
            model=self.model,
            messages=to_wire_messages(messages, self.reasoning_field),
            tools=tools,
            **self.request_params,
        )
        return normalize_assistant_message(response.choices[0].message)
