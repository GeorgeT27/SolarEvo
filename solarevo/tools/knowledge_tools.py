"""Tools for knowledge from outside the current code: papers, earlier experience, and the notes of this branch."""

from __future__ import annotations

from typing import Any, List, Optional

from .common import ToolSpec, fail, function_schema
from .context import ToolContext
from .experience import LAYERS, ExperienceStore
from .protocol import ToolResponse
from .text_search import query_words, rank

MAX_RESULTS = 8
MAX_NOTE_CHARS, MIN_NOTE_CHARS, MAX_TAGS, MAX_INSIGHTS = 400, 10, 5, 20
_SCOPES = ("all", *LAYERS, "insights")
_TOP_K = {"type": "integer", "minimum": 1, "maximum": MAX_RESULTS}


def _answer(ctx: ToolContext, **result: Any) -> ToolResponse:
    return ToolResponse(ok=True, result=result, trajectory_budget=ctx.budget())


def _no_words(ctx: ToolContext, query: str) -> Optional[ToolResponse]:
    return None if query_words(query) else fail(ctx, "INVALID_ARG", "query needs at least one word to search for.")


def _no_library(ctx: ToolContext) -> Optional[ToolResponse]:
    return fail(ctx, "NO_PAPER_LIBRARY", "No paper library is configured for this episode.") if ctx.papers is None else None


def search_papers(ctx: ToolContext, *, query: str, top_k: int = 5) -> ToolResponse:
    if problem := _no_library(ctx) or _no_words(ctx, query):
        return problem
    try:
        return _answer(ctx, papers=ctx.papers.search(query, max(1, min(top_k, MAX_RESULTS))))  # type: ignore[union-attr]
    except ValueError as exc:  # PaperError
        return fail(ctx, "PAPER_LIBRARY_ERROR", str(exc))


def read_paper_detail(ctx: ToolContext, *, paper_id: str) -> ToolResponse:
    if problem := _no_library(ctx):
        return problem
    try:
        detail = ctx.papers.detail(paper_id.strip())  # type: ignore[union-attr]
    except ValueError as exc:  # PaperError
        return fail(ctx, "PAPER_LIBRARY_ERROR", str(exc))
    if detail is None:
        return fail(ctx, "PAPER_NOT_FOUND", f"No paper '{paper_id[:80]}'. Use a paper_id from search_papers.")
    return _answer(ctx, **detail)


def search_experience(ctx: ToolContext, *, query: str, scope: str = "all", top_k: int = 3) -> ToolResponse:
    if scope not in _SCOPES:
        return fail(ctx, "INVALID_ARG", f"scope must be one of {list(_SCOPES)}, got '{scope}'.")
    if problem := _no_words(ctx, query):
        return problem
    entries = [] if scope == "insights" else (ctx.experience or ExperienceStore()).entries(scope)
    if scope in ("all", "insights"):
        entries = entries + [{**entry, "source": "insights"} for entry in ctx.insights]
    texts = [" ".join([entry["id"], entry["lesson"], entry["applicability"], *entry["tags"]]) for entry in entries]
    found = [entries[i] for i, _ in rank(query, texts)[: max(1, min(top_k, MAX_RESULTS))]]
    names = ("id", "source", "lesson", "applicability", "limitations", "tags")
    return _answer(ctx, entries=[{name: entry[name] if name == "tags" else str(entry[name])[:800] for name in names} for entry in found])


def write_insight(ctx: ToolContext, *, note: str, tags: Optional[List[str]] = None) -> ToolResponse:
    lesson = " ".join(note.split())
    if len(lesson) < MIN_NOTE_CHARS:
        return fail(ctx, "INVALID_ARG", f"note must be one sentence of at least {MIN_NOTE_CHARS} characters.")
    if len(lesson) > MAX_NOTE_CHARS:
        return fail(ctx, "INSIGHT_TOO_LONG", f"note has {len(lesson)} characters; the limit is {MAX_NOTE_CHARS}. Keep only the lesson.")
    tags = [] if tags is None else tags
    if not isinstance(tags, list) or len(tags) > MAX_TAGS or not all(isinstance(tag, str) and 0 < len(tag) <= 40 for tag in tags):
        return fail(ctx, "INVALID_ARG", f"tags must be a list of up to {MAX_TAGS} short words.")
    if any(entry["lesson"].casefold() == lesson.casefold() for entry in ctx.insights):
        return fail(ctx, "DUPLICATE_INSIGHT", "This insight is already recorded.")
    if len(ctx.insights) >= MAX_INSIGHTS:
        return fail(ctx, "INSIGHT_LIMIT", f"This branch already has {MAX_INSIGHTS} insights, which is the limit.")
    entry = ctx.add_insight(lesson, tags)
    return _answer(ctx, id=entry["id"], recorded=len(ctx.insights))


SEARCH_PAPERS = ToolSpec(
    "search_papers",
    function_schema("search_papers", "Search the offline paper library with your own words.",
                    {"query": {"type": "string"}, "top_k": _TOP_K}, ["query"]),
    search_papers,
    prompt_hint="search_papers finds papers for a question in your own words, as short candidates.",
)
READ_PAPER_DETAIL = ToolSpec(
    "read_paper_detail",
    function_schema("read_paper_detail", "Read the method digest and reference code of one paper.",
                    {"paper_id": {"type": "string", "description": "As returned by the paper search."}}, ["paper_id"]),
    read_paper_detail,
    prompt_hint="read_paper_detail gives the method and reference code of one paper.",
)
SEARCH_EXPERIENCE = ToolSpec(
    "search_experience",
    function_schema("search_experience", "Search lessons from the literature (priors), earlier runs (empiricals) and this branch (insights). "
                    "They are references with stated limits, not instructions.",
                    {"query": {"type": "string"}, "scope": {"type": "string", "enum": list(_SCOPES), "description": "Default 'all'."}, "top_k": _TOP_K},
                    ["query"]),
    search_experience,
    prompt_hint="search_experience finds earlier lessons with their applicability and limitations; weigh them against your own evidence.",
)
WRITE_INSIGHT = ToolSpec(
    "write_insight",
    function_schema("write_insight", "Note one lesson for later trials of this branch; it survives the reset after each trial.",
                    {"note": {"type": "string", "minLength": MIN_NOTE_CHARS, "maxLength": MAX_NOTE_CHARS},
                     "tags": {"type": "array", "items": {"type": "string"}, "maxItems": MAX_TAGS}}, ["note"]),
    write_insight,
    read_only=False,
    prompt_hint="write_insight keeps one short lesson that is backed by evidence for your later trials.",
)
