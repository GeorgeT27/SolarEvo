"""Offline Selector, second half: one paper's method in about 200-250 tokens, ready to act on.

Three sources, in this order: an injected LLM (``LLMDigester``, for example DeepSeek reading the method
section while golden trajectories are collected), a digest stored with the paper, and an extractive
digest that needs nothing but the text. The extractive one fills a fixed template from the sentences of
the method section that best match the queries and the cue words of each line, plus the signature of the
first code snippet:

    Mechanism / Code / Module & shapes / How to integrate / HPO knobs / L1 pitfalls

Each digest, whatever its source, starts with the paper's title and is cut to ``max_tokens``.
"""

from __future__ import annotations

import ast
import logging
import re
from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional, Sequence, Set, Tuple

from solarevo.autoresearch.regions import Symptom

from .hints import estimate_tokens
from .schema import CodeSnippet, Paper
from .store import PaperKB
from .textnorm import stems

logger = logging.getLogger(__name__)

LLMDigester = Callable[[Paper, Sequence[Symptom]], str]

_SENTENCE = re.compile(r"(?<=[.!?。！？])\s+|\n+")
_MAX_SENTENCE_WORDS = 45
_CUES = {
    "mechanism": re.compile(r"\b(we (propose|introduce|present|design)|our (method|model|approach|module)|key idea|is designed)\b|提出|设计", re.I),
    "shapes": re.compile(r"\b(shapes?|dimensions?|tensors?|tokens?|patch(es)?|embeddings?|channels?|heads?)\b|\b[BLNTDCHK]\s*[×x]\s*[A-Z0-9]|维度|张量", re.I),
    "integrate": re.compile(r"\b(inputs?|outputs?|replaces?|plug|insert(ed)?|added to|on top of|residual|encoder|decoder|backbone|fused?|fusion)\b|接入|融合", re.I),
    "knobs": re.compile(r"\b(hyper-?parameters?|set to|learning rate|number of|lambda|alpha|beta|temperature|ratio|kernel size|window|depth)\b|λ|超参", re.I),
    "pitfalls": re.compile(r"\b(however|unstable|instability|diverge\w*|careful(ly)?|limitations?|fails?|sensitive|initiali[sz]\w*|warm-?up|leak\w*|collapse)\b|注意|不稳定", re.I),
}
_LINES = (("Module & shapes", "shapes"), ("How to integrate", "integrate"), ("HPO knobs", "knobs"), ("L1 pitfalls", "pitfalls"))


@dataclass(frozen=True)
class MethodDigest:
    paper_id: str
    title: str
    text: str  # with the title line, within the token limit
    source: str  # llm, stored or extractive


class DigestWriter:
    def __init__(self, kb: Optional[PaperKB] = None, *, llm: Optional[LLMDigester] = None, max_tokens: int = 250) -> None:
        self.kb, self.llm, self.max_tokens = kb, llm, max_tokens

    def write(self, paper: Paper, symptoms: Sequence[Symptom], terms: Iterable[str] = ()) -> MethodDigest:
        for source, body in self._bodies(paper, symptoms):
            if body:
                return MethodDigest(paper.paper_id, paper.title, render(paper, body, self.max_tokens), source)
        return MethodDigest(paper.paper_id, paper.title, render(paper, extractive_digest(paper, terms), self.max_tokens), "extractive")

    def _bodies(self, paper: Paper, symptoms: Sequence[Symptom]) -> Iterable[Tuple[str, str]]:
        if self.llm is not None:
            try:
                answer = self.llm(paper, symptoms)
                yield "llm", answer.strip() if isinstance(answer, str) else ""
            except Exception:  # noqa: BLE001 -- an injected reader may fail any way; the offline digest remains
                logger.exception("The LLM digest of %s failed; using the offline one", paper.paper_id)
        yield "stored", (self.kb.stored_digest(paper.paper_id) if self.kb is not None else "") or paper.digest


def render(paper: Paper, body: str, max_tokens: int) -> str:
    head = f"# {paper.title}" + (f"\nTargets: {', '.join(region.value for region in paper.regions)}" if paper.regions else "")
    lines = [line for line in body.strip().splitlines() if line.strip() and line.strip() != f"# {paper.title}"]
    return fit_tokens("\n".join([head, *lines]), max_tokens)


def fit_tokens(text: str, max_tokens: int) -> str:
    """Whole lines while they fit; a first line that alone is too long is cut at a word."""
    kept: List[str] = []
    used = 0
    for line in text.splitlines():
        cost = estimate_tokens(line) + 1
        if used + cost > max_tokens:
            if len(kept) <= 1:  # at least something of the body after the title
                words, piece = line.split(" "), ""
                for word in words:
                    candidate = f"{piece} {word}".strip()
                    if used + estimate_tokens(candidate) + 2 > max_tokens:
                        break
                    piece = candidate
                if piece:
                    kept.append(piece + " ...")
            break
        kept.append(line)
        used += cost
    return "\n".join(kept).rstrip()


def extractive_digest(paper: Paper, terms: Iterable[str] = ()) -> str:
    sentences = _sentences(paper.method_text) or _sentences(paper.abstract)
    if len(sentences) < 3:
        sentences += [sentence for sentence in _sentences(paper.abstract) if sentence not in sentences]
    wanted = set().union(*(stems(term) for term in terms)) if terms else set()
    overlap = [len(stems(sentence) & wanted) for sentence in sentences]
    used: Set[int] = set()

    def best(cue: str, required: bool) -> Optional[int]:
        pattern = _CUES[cue]
        ranked = sorted(
            (i for i in range(len(sentences)) if i not in used and (pattern.search(sentences[i]) or not required)),
            key=lambda i: (-(2 * bool(pattern.search(sentences[i])) + overlap[i]), i),
        )
        if ranked:
            used.add(ranked[0])
            return ranked[0]
        return None

    lines = []
    mechanism = best("mechanism", required=False)
    if mechanism is not None:
        lines.append(f"Mechanism: {sentences[mechanism]}")
    code = paper.code_snippets[0] if paper.code_snippets else None
    signature = code_signature(code) if code else ""
    if signature:
        lines.append(f"Code: {signature}")
    for label, cue in _LINES:
        found = best(cue, required=True)
        if found is not None:
            lines.append(f"{label}: {sentences[found]}")
    return "\n".join(lines)


def code_signature(snippet: CodeSnippet) -> str:
    """``class Name(args of __init__) -> forward(args)`` of the first class, or the first function."""
    try:
        return _signature(ast.parse(snippet.code))
    except (SyntaxError, ValueError, RecursionError, MemoryError):  # the last two: nested too deeply to parse or to print
        found = re.search(r"class\s+(\w+)", snippet.code)
        return f"class {found[1]}" if found else ""


def _signature(tree: ast.Module) -> str:
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            methods = {item.name: item for item in node.body if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))}
            init = f"class {node.name}({_arguments(methods['__init__'])})" if "__init__" in methods else f"class {node.name}"
            return init + (f" -> forward({_arguments(methods['forward'])})" if "forward" in methods else "")
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return f"def {node.name}({_arguments(node)})"
    return ""


def _arguments(function: ast.AST) -> str:
    arguments = function.args  # type: ignore[attr-defined]
    names = [argument.arg for argument in [*arguments.posonlyargs, *arguments.args] if argument.arg not in ("self", "cls")]
    defaults = [None] * (len(names) - len(arguments.defaults)) + list(arguments.defaults)
    parts = [name if default is None else f"{name}={ast.unparse(default)}" for name, default in zip(names, defaults)]
    parts += [argument.arg if default is None else f"{argument.arg}={ast.unparse(default)}"
              for argument, default in zip(arguments.kwonlyargs, arguments.kw_defaults)]
    return ", ".join(parts)


def _sentences(text: str) -> List[str]:
    sentences = []
    for piece in _SENTENCE.split(text or ""):
        words = piece.strip().lstrip("#-* ").split()
        if len(words) >= 3 or (words and not piece.isascii()):
            sentences.append(" ".join(words[:_MAX_SENTENCE_WORDS]) + (" ..." if len(words) > _MAX_SENTENCE_WORDS else ""))
    return sentences
