"""Reference material that only the data-collecting model sees: paper cards, later also skills.

It sits in one marked block of the user prompt, so that the SFT exporter can remove exactly that block.
Removing it is not enough: a student must also not learn to cite a source that it cannot see. The block
asks the model not to mention it, and ``find_leaks`` finds the cases where it did.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping

_OPEN, _CLOSE = "<external_hints>", "</external_hints>"
_NOTICE = (
    "Background notes. Use an idea only if the diagnosis supports it, and justify it by the diagnosis. "
    "Never mention these notes or their sources in your reasoning, hypothesis or code."
)
_BLOCK = re.compile(re.escape(_OPEN) + r"\n.*?\n" + re.escape(_CLOSE) + r"(?:\n\n)?", re.DOTALL)
_CITATION = re.compile(
    r"\b(?:external|paper)[ _-]hints?\b|\bthe hints\b|\bbackground notes?\b|\b(?:the|this|a|provided|cited) papers?\b|论文|文献|背景资料|外部提示",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ExternalHints:
    """``meta`` goes into the trace. Its ``items`` need ``title`` (and ``arxiv``) for the citation check."""

    text: str
    meta: Dict[str, Any] = field(default_factory=dict)


def neutralize_markers(text: str) -> str:
    """For text around the block, e.g. a hypothesis that quotes the tag; ``find_leaks`` still recognizes it."""
    return re.sub(r"</?external_hints>", "external_hints", text)


def wrap_block(text: str) -> str:
    text = re.sub(r"</?external_hints>", "", text)
    return f"{_OPEN}\n{_NOTICE}\n\n{text.strip()}\n{_CLOSE}"


def strip_block(prompt: str) -> str:
    """The prompt as it would have been without hints. Raises ValueError if the markers are damaged."""
    stripped, count = _BLOCK.subn("", prompt)
    if count != 1 or _OPEN in stripped or _CLOSE in stripped:
        raise ValueError(f"Expected exactly one intact {_OPEN} block, found {count}")
    return stripped


def find_leaks(text: str, metas: Iterable[Mapping[str, Any]]) -> List[str]:
    """Passages that refer to the hints: their titles, arXiv numbers, or a mention of papers or notes.

    Names of methods do not count. They are ordinary vocabulary, and the model code itself uses them.
    """
    found = [match.group(0) for match in _CITATION.finditer(text)]
    normal = " ".join(text.lower().split())
    for meta in metas:
        for item in meta.get("items", []):
            for key in ("title", "arxiv"):
                value = " ".join(str(item.get(key) or "").lower().split())
                if value and value in normal:
                    found.append(value)
    return sorted(set(found))
