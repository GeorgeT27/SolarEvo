"""Turns selected cards into the hints of one episode."""

from __future__ import annotations

from typing import Optional, Sequence, Set

from solarevo.autoresearch.regions import Symptom
from solarevo.runtime.external_hints import ExternalHints

from .cards import MethodCard
from .selector import select_cards


class PaperHints:
    """The ``hints`` of ``ResearchContext``. Shows each card once per episode, at most ``max_requests`` times something new."""

    def __init__(self, cards: Sequence[MethodCard], *, per_request: int = 2, max_requests: int = 3, max_card_tokens: int = 250) -> None:
        self._cards = list(cards)
        self._per_request, self._max_requests, self._max_card_tokens = per_request, max_requests, max_card_tokens
        self.reset()

    def reset(self) -> None:
        self._shown: Set[str] = set()
        self._answered = 0

    def request(self, trigger: str, symptoms: Sequence[Symptom]) -> Optional[ExternalHints]:
        if self._answered >= self._max_requests:
            return None
        chosen = select_cards(self._cards, symptoms, limit=self._per_request, exclude=self._shown)
        if not chosen:
            return None
        self._answered += 1
        self._shown.update(card.card_id for card in chosen)
        items = [{"id": card.card_id, "title": card.title, **({"arxiv": card.arxiv} if card.arxiv else {})} for card in chosen]
        meta = {"source": "paper_cards", "trigger": trigger, "symptoms": [symptom.value for symptom in symptoms], "items": items}
        return ExternalHints("\n\n".join(_render(card, self._max_card_tokens) for card in chosen), meta)


def estimate_tokens(text: str) -> int:
    """About four Latin characters or 1.3 Chinese ones per token, near enough for a limit."""
    wide = sum(ord(char) > 0x2E7F for char in text)
    return round((len(text) - wide) / 4 + wide / 1.3)


def _render(card: MethodCard, max_tokens: int) -> str:
    head = f"# {card.title}" + (f"\nTargets: {', '.join(region.value for region in card.regions)}" if card.regions else "")
    kept, used = [], estimate_tokens(head)
    for line in card.body.splitlines():
        used += estimate_tokens(line) + 1
        if used > max_tokens:
            break
        kept.append(line)
    return "\n".join([head, *(kept or [card.body[:max_tokens]])]).rstrip()
