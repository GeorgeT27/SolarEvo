"""Read arXiv's public Atom API. Keep bibliographic details outside the SolarEvo Paper schema."""

from __future__ import annotations

import re
import time
import xml.etree.ElementTree as ET
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from . import __version__
from .files import require
from .ingest import _ARXIV, arxiv_paper_id

ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV = "{http://arxiv.org/schemas/atom}"
ENDPOINT = "https://export.arxiv.org/api/query"


def query(groups: list[list[str]]) -> str:
    """Match each concept group in the title or abstract, including quoted phrases."""
    return " AND ".join(
        "(" + " OR ".join(f'{field}:"{term}"' for term in group for field in ("ti", "abs")) + ")"
        for group in groups
    )


def _text(entry: ET.Element, tag: str) -> str:
    return " ".join(entry.findtext(tag, "").split())


def parse_feed(payload: bytes) -> list[tuple[dict, dict]]:
    try:
        root = ET.fromstring(payload)
    except ET.ParseError as exc:
        raise ValueError(f"arXiv 未返回有效的 Atom XML，{exc}") from exc
    require(root.tag == ATOM + "feed", "arXiv 响应缺少 Atom feed")
    results = []
    for entry in root.findall(ATOM + "entry"):
        uri = _text(entry, ATOM + "id")
        title = _text(entry, ATOM + "title")
        abstract = _text(entry, ATOM + "summary")
        # arXiv may return an error entry in a successful HTTP response.
        if "/api/errors" in uri or title.casefold() == "error":
            raise ValueError(f"arXiv 检索失败，{abstract[:300]}")
        identifier = re.sub(r"^https?://(?:www\.)?arxiv\.org/abs/", "", uri)
        require(_ARXIV.fullmatch(identifier), f"arXiv 返回无效 ID {uri[:160]}")
        published = _text(entry, ATOM + "published")
        paper = {
            "paper_id": arxiv_paper_id(identifier),
            "arxiv_id": identifier,
            "title": title,
            "year": int(published[:4]) if published[:4].isdigit() else None,
            "abstract": abstract,
            "source_url": f"https://arxiv.org/abs/{identifier}",
        }
        comment = _text(entry, ARXIV + "comment")
        details = {
            "arxiv_id": identifier,
            "published": published,
            "updated": _text(entry, ATOM + "updated"),
            "authors": [_text(a, ATOM + "name") for a in entry.findall(ATOM + "author")],
            "categories": [c.get("term") for c in entry.findall(ATOM + "category") if c.get("term")],
            "doi": _text(entry, ARXIV + "doi") or None,
            "journal_ref": _text(entry, ARXIV + "journal_ref") or None,
            "withdrawal_notice": bool(
                re.search(r"\bwithdrawn\b", comment + " " + title, re.I)
                or re.match(r"(?:this (?:paper|article|work) (?:has been |is ))?withdrawn\b", abstract, re.I)
            ),
        }
        results.append((paper, details))
    return results


def search(queries: dict[str, str], limit: int):
    """One serial page per domain. Respect arXiv's minimum three-second spacing."""
    for index, (domain, expression) in enumerate(queries.items()):
        if index:
            time.sleep(3.1)
        params = {
            "search_query": expression,
            "start": 0,
            "max_results": limit,
            "sortBy": "relevance",
            "sortOrder": "descending",
        }
        request = Request(
            ENDPOINT + "?" + urlencode(params),
            headers={"User-Agent": f"SolarEvo-KB/{__version__} (literature discovery)"},
        )
        try:
            with urlopen(request, timeout=60) as response:
                results = parse_feed(response.read())
        except HTTPError as exc:
            wait = exc.headers.get("Retry-After") if exc.headers else None
            detail = f"（Retry-After {wait}）" if wait else ""
            raise ValueError(f"arXiv 请求失败 {domain} HTTP {exc.code}{detail}") from exc
        yield domain, results
