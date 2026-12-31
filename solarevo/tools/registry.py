"""The tools an episode offers."""

from __future__ import annotations

import json
from typing import Any, Callable, Dict, List

from .code_tools import apply_patch, read_code
from .common import fail
from .context import ToolContext
from .inspect_tools import get_diagnosis
from .protocol import ToolResponse
from .run_tools import rollback_or_finish, verify_and_run
from .schemas import OPENAI_TOOL_SCHEMAS


class ToolRegistry:
    """Single dispatch entry for OpenAI Chat Completions tool calls."""

    def __init__(self, ctx: ToolContext) -> None:
        self.ctx = ctx
        self._handlers: Dict[str, Callable[..., ToolResponse]] = {
            "get_diagnosis": get_diagnosis,
            "read_code": read_code,
            "apply_patch": apply_patch,
            "verify_and_run": verify_and_run,
            "rollback_or_finish": rollback_or_finish,
        }
        self._allowed_keys: Dict[str, set[str]] = {
            item["function"]["name"]: set(item["function"]["parameters"]["properties"].keys())
            for item in OPENAI_TOOL_SCHEMAS
        }

    @property
    def schemas(self) -> List[Dict[str, Any]]:
        return OPENAI_TOOL_SCHEMAS

    def dispatch(self, name: str, arguments: Dict[str, Any] | str) -> ToolResponse:
        """Validate tool name and arguments (rejecting unknown keys & stripping null noise), then execute."""
        if name not in self._handlers:
            return fail(
                self.ctx,
                "UNKNOWN_TOOL",
                f"Unknown tool '{name}'. Allowed tools: {sorted(self._handlers.keys())}",
            )

        if isinstance(arguments, str):
            try:
                parsed = json.loads(arguments)
            except json.JSONDecodeError as exc:
                return fail(self.ctx, "INVALID_JSON_ARGS", f"Failed to parse JSON arguments: {exc}")
        elif isinstance(arguments, dict):
            parsed = dict(arguments)
        else:
            return fail(self.ctx, "INVALID_ARGS_TYPE", "arguments must be a dict or JSON string.")

        # Strip None values for optional keys while rejecting unknown keys
        cleaned = {k: v for k, v in parsed.items() if v is not None}
        unknown = set(cleaned.keys()) - self._allowed_keys[name]
        if unknown:
            return fail(
                self.ctx,
                "UNKNOWN_ARGUMENTS",
                f"Unexpected arguments for '{name}': {sorted(unknown)}",
            )

        try:
            return self._handlers[name](self.ctx, **cleaned)
        except TypeError as exc:
            return fail(self.ctx, "MISSING_OR_BAD_ARGS", str(exc))
