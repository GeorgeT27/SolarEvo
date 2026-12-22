"""The paper format of an offline knowledge base, and how to read it from JSONL or Markdown.

One JSON object per line of a ``.jsonl`` file::

    {"paper_id": "timexer", "title": "TimeXer: ...", "arxiv_id": "2402.19072", "year": 2024,
     "abstract": "...", "method_text": "...", "experiments_text": "...",
     "cites": ["patchtst", "itransformer"], "symptoms": ["ramp_late"], "regions": ["covariate_fusion"],
     "code_snippets": [{"name": "ExoCrossAttention", "code": "class ExoCrossAttention(nn.Module): ..."}],
     "digest": "optional MethodDigest written in advance"}

or one Markdown file per paper, ``<paper_id>.md``: the same keys except the texts in a front matter, and
the texts under ``## Abstract``, ``## Method``, ``## Experiments`` and ``## Digest``. Python code blocks
become ``code_snippets``; other headings count as method text, so a paper card is a valid paper too.
Only ``paper_id`` (or the file name), ``title`` and an abstract or method text are required.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple, Type, TypeVar, Union

from solarevo.autoresearch.regions import Symptom
from solarevo.tools.protocol import Region

from .cards import CardError

_Name = TypeVar("_Name", Symptom, Region)
_KEYS = {"paper_id", "title", "arxiv_id", "year", "abstract", "method_text", "experiments_text", "cites", "symptoms", "regions",
         "code_snippets", "digest"}
_ALIASES = {"arxiv": "arxiv_id", "id": "paper_id", "method": "method_text", "experiments": "experiments_text"}
_FRONT_MATTER = re.compile(r"---\s*\n(.*?)\n---\s*(?:\n(.*))?", re.DOTALL)
_HEADING = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)
_CODE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL)
_PAPER_ID = re.compile(r"[^\s/\\]+")
_SECTIONS = (("abstract", ("abstract", "摘要")), ("experiments_text", ("experiment", "result", "实验")),
             ("digest", ("digest",)), ("method_text", ("method", "approach", "方法")))


class PaperError(CardError):
    """Some papers cannot be read. The message lists every bad one. A ``CardError``, so callers catch both."""


@dataclass(frozen=True)
class CodeSnippet:
    name: str
    code: str


@dataclass(frozen=True)
class Paper:
    paper_id: str
    title: str
    abstract: str = ""
    method_text: str = ""
    experiments_text: str = ""
    arxiv_id: str = ""
    year: Optional[int] = None
    cites: Tuple[str, ...] = ()
    symptoms: Tuple[Symptom, ...] = ()
    regions: Tuple[Region, ...] = ()
    code_snippets: Tuple[CodeSnippet, ...] = ()
    digest: str = ""

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "Paper":
        """Checked: raises ValueError naming the first problem."""
        if not isinstance(values, Mapping):
            raise ValueError("a paper must be a JSON object")
        fields = {_ALIASES.get(str(key), str(key)): value for key, value in values.items()}
        if unknown := sorted(set(fields) - _KEYS):
            raise ValueError(f"unknown keys: {', '.join(unknown)}; known: {', '.join(sorted(_KEYS))}")
        paper_id = str(fields.get("paper_id") or "").strip()
        if not _PAPER_ID.fullmatch(paper_id):
            raise ValueError("needs a paper_id without spaces or slashes")
        title = fields.get("title")
        if not isinstance(title, str) or not title.strip():
            raise ValueError("needs a title")
        texts = {key: _text(fields, key) for key in ("abstract", "method_text", "experiments_text", "digest")}
        if not (texts["abstract"] or texts["method_text"]):
            raise ValueError("needs an abstract or a method_text")
        year = fields.get("year")
        if year is not None and (isinstance(year, bool) or not str(year).strip().isdigit()):
            raise ValueError(f"year must be a number, got {year!r}")
        cites = fields.get("cites") or []
        if not isinstance(cites, list) or not all(isinstance(item, str) and item.strip() for item in cites):
            raise ValueError("cites must be a list of paper ids")
        return cls(
            paper_id=paper_id,
            title=" ".join(title.split()),
            arxiv_id=str(fields.get("arxiv_id") or "").strip(),
            year=int(year) if year is not None else None,
            cites=tuple(dict.fromkeys(item.strip() for item in cites if item.strip() != paper_id)),
            symptoms=_names(Symptom, "symptoms", fields),
            regions=_names(Region, "regions", fields),
            code_snippets=_snippets(fields.get("code_snippets")),
            **texts,
        )

    def to_mapping(self) -> Dict[str, Any]:
        values = asdict(self)
        values["symptoms"] = [symptom.value for symptom in self.symptoms]
        values["regions"] = [region.value for region in self.regions]
        values["cites"] = list(self.cites)
        values["code_snippets"] = [asdict(snippet) for snippet in self.code_snippets]
        return values

    def content_hash(self) -> str:
        return hashlib.sha256(json.dumps(self.to_mapping(), sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def load_papers(sources: Iterable[Union[str, Path]]) -> List[Paper]:
    """All papers of some ``.jsonl`` files, ``.md`` files and directories of either, in the order found.

    A paper_id that occurs twice is an error, so is a source without papers.
    """
    papers: List[Paper] = []
    problems: List[str] = []
    for source in map(Path, sources):
        if not _read_source(source, papers, problems) and not problems:
            problems.append(f"{source}: no papers (*.jsonl or *.md)")
    counts: Dict[str, int] = {}
    for paper in papers:
        counts[paper.paper_id] = counts.get(paper.paper_id, 0) + 1
    problems += [f"paper_id {paper_id} occurs {count} times" for paper_id, count in counts.items() if count > 1]
    if problems:
        raise PaperError("\n".join(problems))
    return papers


def _read_source(source: Path, papers: List[Paper], problems: List[str]) -> int:
    """Appends the papers of one source; returns how many entries it had, good or bad."""
    if source.is_dir():
        files = sorted(path for path in source.iterdir() if path.suffix in (".jsonl", ".md") and path.stem.lower() != "readme")
        return sum(_read_source(path, papers, problems) for path in files)
    if not source.is_file():
        problems.append(f"{source}: does not exist")
        return 0
    if source.suffix == ".md":
        try:
            papers.append(parse_markdown(source.read_text(encoding="utf-8-sig"), default_id=source.stem))
        except (OSError, ValueError) as exc:
            problems.append(f"{source.name}: {' '.join(str(exc).split())}")
        return 1
    try:
        lines = source.read_text(encoding="utf-8-sig").splitlines()
    except OSError as exc:
        problems.append(f"{source}: {exc}")
        return 0
    count = 0
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        count += 1
        try:
            papers.append(Paper.from_mapping(json.loads(line)))
        except (ValueError, TypeError) as exc:  # json.JSONDecodeError is a ValueError
            problems.append(f"{source.name}:{number}: {' '.join(str(exc).split())}")
    return count


def parse_markdown(text: str, default_id: str) -> Paper:
    import yaml  # only needed for Markdown sources

    match = _FRONT_MATTER.fullmatch(text.replace("\r\n", "\n"))
    if match is None:
        raise ValueError("needs a front matter between two '---' lines at the top")
    try:
        fields = yaml.safe_load(match[1])
    except yaml.YAMLError as exc:
        raise ValueError(f"front matter is not valid YAML: {exc}") from exc
    if not isinstance(fields, dict):
        raise ValueError("front matter needs a title")
    body = match[2] or ""
    given = list(fields.get("code_snippets") or [])
    found = [{"name": _code_name(code, len(given) + i), "code": code} for i, code in enumerate(_CODE.findall(body))]
    parts = _HEADING.split(_CODE.sub("", body))
    sections: Dict[str, List[str]] = {}
    if parts[0].strip():
        sections["method_text"] = [parts[0].strip()]
    for heading, content in zip(parts[1::2], parts[2::2]):
        content = content.strip()
        if not content:
            continue
        key = _section(heading)
        if key is None:  # another heading, such as "Mechanism" in a card: method text, with its heading
            key, content = "method_text", f"{heading}\n{content}"
        sections.setdefault(key, []).append(content)
    values = {"paper_id": default_id, **fields, **{key: "\n\n".join(chunks) for key, chunks in sections.items()}}
    values["code_snippets"] = given + found
    return Paper.from_mapping(values)


def _section(heading: str) -> Optional[str]:
    word = heading.lower()
    return next((key for key, starts in _SECTIONS if word.startswith(starts)), None)


def _code_name(code: str, index: int) -> str:
    found = re.search(r"^\s*class\s+(\w+)", code, re.MULTILINE) or re.search(r"^\s*def\s+(\w+)", code, re.MULTILINE)
    return found[1] if found else f"snippet_{index + 1}"


def _text(fields: Mapping[str, Any], key: str) -> str:
    value = fields.get(key)
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"{key} must be text")
    return value.strip()


def _snippets(values: Any) -> Tuple[CodeSnippet, ...]:
    if values is None:
        return ()
    if not isinstance(values, list):
        raise ValueError("code_snippets must be a list")
    snippets = []
    for index, value in enumerate(values):
        if isinstance(value, str):
            value = {"name": _code_name(value, index), "code": value}
        if not isinstance(value, Mapping) or not isinstance(value.get("code"), str) or not value["code"].strip():
            raise ValueError("each code snippet needs its code")
        snippets.append(CodeSnippet(name=str(value.get("name") or _code_name(value["code"], index)), code=value["code"].strip()))
    return tuple(snippets)


def _names(kind: Type[_Name], key: str, fields: Mapping[str, Any]) -> Tuple[_Name, ...]:
    values = fields.get(key) or []
    values = values if isinstance(values, list) else [values]
    known = {member.value for member in kind}
    if unknown := [str(value) for value in values if value not in known]:
        raise ValueError(f"unknown {key}: {', '.join(unknown)}; known: {', '.join(sorted(known))}")
    return tuple(dict.fromkeys(kind(value) for value in values))
