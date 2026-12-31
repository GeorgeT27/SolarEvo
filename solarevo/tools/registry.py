"""The tools an episode offers: five core ones always, the optional ones by name."""

from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List, Union

from .code_tools import SEARCH_CODE, apply_patch, read_code
from .common import ToolSpec, fail, hide_roots
from .context import ToolContext
from .inspect_tools import GET_EXP_DIFF, INSPECT_MODEL_ARCH, INSPECT_TRAIN_LOG, get_diagnosis
from .knowledge_tools import READ_PAPER_DETAIL, SEARCH_EXPERIENCE, SEARCH_PAPERS, WRITE_INSIGHT
from .protocol import ToolResponse
from .run_tools import rollback_or_finish, verify_and_run
from .schemas import OPENAI_TOOL_SCHEMAS

_READ_ONLY = (get_diagnosis, read_code)
_HANDLERS = {handler.__name__: handler for handler in (get_diagnosis, read_code, apply_patch, verify_and_run, rollback_or_finish)}

CORE_TOOLS = tuple(
    ToolSpec(name, schema, _HANDLERS[name], tier="core", read_only=_HANDLERS[name] in _READ_ONLY)
    for schema in OPENAI_TOOL_SCHEMAS
    for name in [schema["function"]["name"]]
)
OPTIONAL_TOOLS: Dict[str, ToolSpec] = {
    spec.name: spec
    for spec in (INSPECT_TRAIN_LOG, INSPECT_MODEL_ARCH, GET_EXP_DIFF, SEARCH_CODE, SEARCH_PAPERS, READ_PAPER_DETAIL, SEARCH_EXPERIENCE, WRITE_INSIGHT)
}


def select_tools(enabled: Iterable[Union[str, ToolSpec]]) -> List[ToolSpec]:
    """The optional tools of these names in the order of the catalogue, so that equal sets give equal schemas; then the given specs."""
    items = list(enabled)
    wanted = {item for item in items if isinstance(item, str)}
    if unknown := sorted(wanted - OPTIONAL_TOOLS.keys()):
        raise ValueError(f"Unknown optional tools: {', '.join(unknown)}. Available: {', '.join(OPTIONAL_TOOLS)}")
    return [spec for name, spec in OPTIONAL_TOOLS.items() if name in wanted] + [item for item in items if isinstance(item, ToolSpec)]


def prompt_hints(enabled: Iterable[Union[str, ToolSpec]]) -> List[str]:
    """One line for each of these optional tools, for the system prompt."""
    return [spec.prompt_hint for spec in select_tools(enabled) if spec.prompt_hint]


class ToolRegistry:
    """Single dispatch entry for OpenAI Chat Completions tool calls.

    Args:
        enabled_tools: Optional tools, by name (see ``OPTIONAL_TOOLS``) or as ``ToolSpec``.
    """

    def __init__(self, ctx: ToolContext, enabled_tools: Iterable[Union[str, ToolSpec]] = ()) -> None:
        self.ctx = ctx
        self._specs: Dict[str, ToolSpec] = {spec.name: spec for spec in CORE_TOOLS}
        for spec in select_tools(enabled_tools):
            self.register(spec)

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._specs:
            raise ValueError(f"There is already a tool '{spec.name}'.")
        self._specs[spec.name] = spec

    def unregister(self, name: str) -> None:
        if name not in self._specs or self._specs[name].tier == "core":
            raise ValueError(f"'{name}' is not a registered optional tool.")
        del self._specs[name]

    @property
    def active_tools(self) -> List[str]:
        return list(self._specs)

    @property
    def schemas(self) -> List[Dict[str, Any]]:
        return [spec.schema for spec in self._specs.values()]

    def prompt_hints(self) -> List[str]:
        return [spec.prompt_hint for spec in self._specs.values() if spec.prompt_hint]

    def dispatch(self, name: str, arguments: Dict[str, Any] | str) -> ToolResponse:
        """Validate tool name and arguments (rejecting unknown keys & stripping null noise), then execute."""
        spec = self._specs.get(name)
        if spec is None:
            return fail(self.ctx, "UNKNOWN_TOOL", f"Unknown tool '{name}'. Allowed tools: {sorted(self._specs)}")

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
        unknown = set(cleaned) - set(spec.schema["function"]["parameters"]["properties"])
        if unknown:
            return fail(self.ctx, "UNKNOWN_ARGUMENTS", f"Unexpected arguments for '{name}': {sorted(unknown)}")

        try:
            response = spec.handler(self.ctx, **cleaned)
        except TypeError as exc:
            return fail(self.ctx, "MISSING_OR_BAD_ARGS", str(exc))
        if spec.tier == "optional":
            response.result, response.error = hide_roots(response.result, self.ctx), hide_roots(response.error, self.ctx)
        return response
