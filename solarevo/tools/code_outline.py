"""Where the classes and functions of the model code are, so that the model reads only the lines it needs."""

from __future__ import annotations

import ast
from pathlib import Path, PurePosixPath
from typing import Dict, List, Optional, Sequence, Tuple

OUTLINE_HEADER = "Code outline (line ranges for read_code):"
_CUT = " ..."

_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def build_code_outline(
    workspace_root: Path, files: Sequence[Tuple[str, int]], *, max_files: int = 4, max_chars: int = 900
) -> str:
    """Line ranges of the top-level classes, their methods and the top-level functions; "" if there are none.

    ``files`` is what ``ToolContext.list_files`` returns; the first ``max_files`` Python files in the order of
    ``_ranked`` are read. A file that cannot be read or parsed is skipped: model-written code is often broken, and
    this must never raise.
    """
    lines = [OUTLINE_HEADER]
    for path in _ranked(workspace_root, [(path, count) for path, count in files if path.endswith(".py")])[:max_files]:
        if symbols := _symbols(workspace_root / path):
            lines.append(f"- {path}: {'; '.join(symbols)}")
    return _limit("\n".join(lines), max_chars) if len(lines) > 1 else ""


def _ranked(workspace_root: Path, files: Sequence[Tuple[str, int]]) -> List[str]:
    """The entry file (the first one), the modules it imports relatively, then the others, longest first.

    An entry file may only wrap a class of another module. If it cannot be parsed, the order stays as it is.
    """
    paths = [path for path, _ in files]
    entry = _parse(workspace_root / paths[0]) if len(paths) > 1 else None
    if entry is None:
        return paths
    folder = PurePosixPath(paths[0]).parent
    imports = [node for node in ast.walk(entry) if isinstance(node, ast.ImportFrom) and node.level == 1]
    rank: Dict[str, int] = {}
    for node in sorted(imports, key=lambda node: node.lineno):
        for name in [node.module] if node.module else [alias.name for alias in node.names]:
            rank.setdefault(f"{folder / name.replace('.', '/')}.py", len(rank))
    others = sorted(files[1:], key=lambda file: (rank.get(file[0], len(rank)), 0 if file[0] in rank else -file[1]))
    return [paths[0], *(path for path, _ in others)]


def _parse(path: Path) -> Optional[ast.Module]:
    try:
        # Lines as read_code counts them: it also splits at form feeds and other separators, unlike the parser.
        return ast.parse("\n".join(path.read_text(encoding="utf-8").splitlines()))
    except (OSError, SyntaxError, ValueError, RecursionError, MemoryError):  # the last two: nested too deeply
        return None


def _symbols(path: Path) -> List[str]:
    module = _parse(path)
    symbols = []
    for node in module.body if module else []:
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
