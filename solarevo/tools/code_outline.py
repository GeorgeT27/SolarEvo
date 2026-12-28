"""Where the classes and functions of the model code are, so that the model reads only the lines it needs."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import List, Sequence, Tuple

OUTLINE_HEADER = "Code outline (line ranges for read_code):"
_CUT = " ..."

_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def build_code_outline(
    workspace_root: Path, files: Sequence[Tuple[str, int]], *, max_files: int = 4, max_chars: int = 900
) -> str:
    """Line ranges of the top-level classes, their methods and the top-level functions; "" if there are none.

    ``files`` is what ``ToolContext.list_files`` returns; its first ``max_files`` Python files are read. A file
    that cannot be read or parsed is skipped: model-written code is often broken, and this must never raise.
    """
    lines = [OUTLINE_HEADER]
    for path in [path for path, _ in files if path.endswith(".py")][:max_files]:
        if symbols := _symbols(workspace_root / path):
            lines.append(f"- {path}: {'; '.join(symbols)}")
    return _limit("\n".join(lines), max_chars) if len(lines) > 1 else ""


def _symbols(path: Path) -> List[str]:
    try:
        # Lines as read_code counts them: it also splits at form feeds and other separators, unlike the parser.
        source = "\n".join(path.read_text(encoding="utf-8").splitlines())
        body = ast.parse(source).body
    except (OSError, SyntaxError, ValueError, RecursionError, MemoryError):  # the last two: nested too deeply
        return []
    symbols = []
    for node in body:
        if isinstance(node, ast.ClassDef):
            methods = ", ".join(f"{item.name} {_span(item)}" for item in node.body if isinstance(item, _FUNCTIONS))
            symbols.append(f"class {node.name} ({_span(node)}{f': {methods}' if methods else ''})")
        elif isinstance(node, _FUNCTIONS):
            symbols.append(f"def {node.name} ({_span(node)})")
    return symbols


def _span(node: ast.stmt) -> str:
    return f"L{node.lineno}-L{node.end_lineno}"


def _limit(text: str, max_chars: int) -> str:
    """Cut between two entries, never inside a line number."""
    if len(text) <= max_chars:
        return text
    head = text[: max(0, max_chars - len(_CUT)) + 1]  # one more: the cut may fall right before a separator
    end = max(head.rfind(separator) for separator in (",", ";", "\n"))
    return text[:end] + _CUT if end > len(OUTLINE_HEADER) else ""
