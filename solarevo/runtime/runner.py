"""OpenAI-protocol driver for the environment (Phases 1-3 collection, SGPO, production)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from .env import SolarEvoEnv, summarize_error
from .llm_client import OpenAIChatClient
from .messages import compact_json, parse_tool_arguments
from .trace_logger import TraceLogger


def compact_messages_for_request(messages: Sequence[Dict[str, Any]], *, keep_recent_reads: int = 2) -> List[Dict[str, Any]]:
    """A shorter view of one context window for a single request; ``messages`` itself is not changed.

    Only the latest ``keep_recent_reads`` successful read_code results stay complete. The error of a failed L1
    check becomes one line once a later check has passed. Never store or train on this view: online RL needs
    the prefix of a segment to stay as it was sampled.
    """
    if keep_recent_reads < 0:
        raise ValueError("keep_recent_reads must not be negative")
    view = list(messages)
    reads: List[Tuple[int, Dict[str, Any]]] = []
    failed_l1: List[Tuple[int, Dict[str, Any]]] = []
    calls: List[Dict[str, Any]] = []
    for index, message in enumerate(messages):
        if message["role"] == "assistant":
            calls = list(message.get("tool_calls") or [])
        if message["role"] != "tool" or not calls:
            continue
        function = calls.pop(0)["function"]  # results come in the order of the calls; ids may repeat
        arguments, response = parse_tool_arguments(function["arguments"]), parse_tool_arguments(message["content"])
        if arguments is None or response is None:
            continue
        if function["name"] == "read_code" and response.get("ok"):
            reads.append((index, response["result"]))
        elif function["name"] == "verify_and_run" and arguments.get("mode") == "l1":
            if not response.get("ok"):
                failed_l1.append((index, response))
                continue
            for failed, old in failed_l1:
                error = {**old["error"], "message": summarize_error(old["error"]["message"])}
                view[failed] = {**messages[failed], "content": compact_json({**old, "error": error})}
            failed_l1 = []
    for index, result in reads[: max(0, len(reads) - keep_recent_reads)]:
        lines = f"{result['path']}:{result['start_line']}-{result['end_line']}"
        note = f"earlier read_code({lines}) omitted; call read_code again if needed"
        view[index] = {**messages[index], "content": compact_json({"ok": True, "compacted": True, "note": note})}
    return view


class OpenAIRunner:
    """Feeds `env.messages` to a chat client until the episode ends. Holds no episode state.

    ``compact_tool_history`` sends ``compact_messages_for_request`` of them instead and marks the trace, which
    still records the complete messages.
    """

    def __init__(
        self,
        env: SolarEvoEnv,
        client: OpenAIChatClient,
        trace_logger: Optional[TraceLogger] = None,
        *,
        compact_tool_history: bool = False,
    ) -> None:
        self.env = env
        self.client = client
        self.trace_logger = trace_logger
        self.compact_tool_history = compact_tool_history
        if compact_tool_history:
            env.metadata["compact_tool_history"] = True

    def run(self) -> Dict[str, Any]:
        """Run one episode and return its trace record; a failed run is still logged, then re-raised."""
        self.env.reset()
        try:
            done = False
            while not done:
                messages = self.env.messages
                if self.compact_tool_history:
                    messages = compact_messages_for_request(messages)
                action = self.client.complete(messages, self.env.tools)
                _, _, done, _ = self.env.step(action)
        except BaseException:
            self.env.abort("runner_error")
            self._log()
            raise
        return self._log()

    def _log(self) -> Dict[str, Any]:
        record = {"model": self.client.model, **self.env.episode_record()}
        if self.trace_logger is not None:
            self.trace_logger.write(record)
        return record
