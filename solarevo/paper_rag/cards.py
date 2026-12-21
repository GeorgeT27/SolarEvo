"""The card format: ``<library>/<card id>.md``, one paper per file.

    ---
    title: "TimeXer: Empowering Transformers for Time Series Forecasting with Exogenous Variables"
    arxiv: "2402.19072"                     # optional
    symptoms: [ramp_late, unused_input]     # optional, names of autoresearch.regions.Symptom
    regions: [covariate_fusion]             # optional, names of tools.protocol.Region
    ---
    ## Mechanism
    ...free Markdown, about 150-250 tokens...

To read another format, replace ``load_cards``; nothing else depends on the files.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Tuple, Type, TypeVar, Union

from solarevo.autoresearch.regions import Symptom
from solarevo.tools.protocol import Region

_FRONT_MATTER = re.compile(r"---\s*\n(.*?)\n---\s*(?:\n(.*))?", re.DOTALL)
_KEYS = {"title", "arxiv", "symptoms", "regions"}
_Name = TypeVar("_Name", Symptom, Region)


class CardError(ValueError):
    """The library cannot be used. The message lists every bad card."""


@dataclass(frozen=True)
class MethodCard:
    card_id: str
    title: str
    body: str
    arxiv: str = ""
    symptoms: Tuple[Symptom, ...] = ()
    regions: Tuple[Region, ...] = ()


def load_cards(directory: Union[str, Path]) -> List[MethodCard]:
    """All cards, sorted by id."""
    root = Path(directory)
    paths = sorted(path for path in root.glob("*.md") if path.stem.lower() != "readme")
    if not paths:
        raise CardError(f"No cards (*.md) in {root}")
    cards, problems = [], []
    for path in paths:
        try:
            cards.append(_parse(path))
        except (OSError, ValueError) as exc:
            problems.append(f"{path.name}: {' '.join(str(exc).split())}")
    if problems:
        raise CardError("\n".join(problems))
    return cards


def _parse(path: Path) -> MethodCard:
    import yaml  # only needed with a library

    match = _FRONT_MATTER.fullmatch(path.read_text(encoding="utf-8-sig").replace("\r\n", "\n"))
    if match is None:
        raise ValueError("needs a front matter between two '---' lines at the top")
    try:
        fields = yaml.safe_load(match[1])
    except yaml.YAMLError as exc:
        raise ValueError(f"front matter is not valid YAML: {exc}") from exc
    if not isinstance(fields, dict) or not isinstance(fields.get("title"), str):
        raise ValueError("front matter needs a title")
    if unknown := sorted(str(key) for key in set(fields) - _KEYS):
        raise ValueError(f"unknown keys in the front matter: {', '.join(unknown)}; known: {', '.join(sorted(_KEYS))}")
    body = (match[2] or "").strip()
    if not body:
        raise ValueError("the card is empty")
    return MethodCard(
        card_id=path.stem,
        title=" ".join(fields["title"].split()),
        body=body,
        arxiv=str(fields.get("arxiv") or ""),
        symptoms=_names(Symptom, "symptoms", fields),
        regions=_names(Region, "regions", fields),
    )


def _names(kind: Type[_Name], key: str, fields: Any) -> Tuple[_Name, ...]:
    values = fields.get(key) or []
    values = values if isinstance(values, list) else [values]
    known = {member.value for member in kind}
    if unknown := [str(value) for value in values if value not in known]:
        raise ValueError(f"unknown {key}: {', '.join(unknown)}; known: {', '.join(sorted(known))}")
    return tuple(kind(value) for value in values)
