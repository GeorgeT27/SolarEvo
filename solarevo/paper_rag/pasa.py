"""``PaSaHints``: the offline PaSa engine behind the ``hints`` of ``ResearchContext``, and the factory that
chooses between it and the static paper cards.

Each request crawls once per symptom, then takes one paper per symptom in their order of importance and
further ones until ``per_request`` (default 2), never one shown before in the episode, and writes a
``MethodDigest`` of each. Like ``PaperHints`` it answers at most ``max_requests`` times per episode, and a
request with nothing new is not counted.

The hints go into the ``<external_hints>`` block, so ``export-sft`` strips them and checks the samples for
citations; ``meta.items`` keep ``id``, ``title`` and ``arxiv`` for that check and add how each was found.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Union

from solarevo.autoresearch.regions import Symptom
from solarevo.autoresearch.research_context import HintCredit
from solarevo.runtime.external_hints import ExternalHints

from .cards import load_cards
from .crawler import Candidate, CrawlerSettings, OfflineCrawler
from .digest import DigestWriter, LLMDigester
from .hints import PaperHints
from .outcomes import OUTCOME_MODES, OUTCOMES_FILE, TRAINING_SPLITS, Outcome, OutcomeLedger
from .queries import Query, QueryRewriter, rewritten_queries, rule_queries
from .schema import PaperError
from .store import PaperKB, is_paper_kb

logger = logging.getLogger(__name__)


@dataclass
class PaSaOptions:
    per_request: int = 2
    max_requests: int = 3
    max_tokens: int = 250  # per paper
    crawler: CrawlerSettings = field(default_factory=CrawlerSettings)
    llm_digester: Optional[LLMDigester] = None
    query_rewriter: Optional[QueryRewriter] = None


class PaSaHints:
    """A ``HintSource`` over an offline knowledge base.

    Args:
        outcomes: ``off`` ignores ``paper_outcomes.jsonl``; ``read`` weights retrieval by it; ``write`` also
            appends this episode's results in ``settle``. Outside the training split it is always ``off``.
        episode_id, split_group: Written into the outcome records.
    """

    accepts_context = True  # ResearchContext then passes context=...; see ResearchContext.hint_context

    def __init__(
        self, kb: PaperKB, options: Optional[PaSaOptions] = None, *, outcomes: str = "read", episode_id: str = "", split_group: str = "held_in"
    ) -> None:
        options = options or PaSaOptions()
        if outcomes not in OUTCOME_MODES:
            raise ValueError(f"outcomes must be one of {', '.join(OUTCOME_MODES)}, got {outcomes!r}")
        self.kb, self.options = kb, options
        self.outcome_mode = outcomes if split_group in TRAINING_SPLITS else "off"
        self.ledger = OutcomeLedger(kb.directory / OUTCOMES_FILE) if self.outcome_mode != "off" else None
        self.episode_id, self.split_group = episode_id, split_group
        self.crawler = OfflineCrawler(kb, options.crawler, self.ledger)
        self.digests = DigestWriter(kb, llm=options.llm_digester, max_tokens=options.max_tokens)
        self.reset()

    def close(self) -> None:
        self.kb.close()

    def reset(self) -> None:
        self._shown: List[str] = []
        self._answered = 0

    def request(self, trigger: str, symptoms: Sequence[Symptom], context: Optional[Mapping[str, Any]] = None) -> Optional[ExternalHints]:
        symptoms = list(dict.fromkeys(symptoms))
        if self._answered >= self.options.max_requests or not symptoms:
            return None
        queries: Dict[Symptom, List[Query]] = {symptom: rule_queries(symptom) for symptom in symptoms}
        queries[symptoms[0]] += rewritten_queries(self.options.query_rewriter, symptoms, trigger, list(self._shown), context or {})
        queues = [self.crawler.crawl(queries[symptom], self._shown, symptom) for symptom in symptoms]
        chosen = _round_robin(queues, self.options.per_request)
        if not chosen:
            return None
        self._answered += 1
        self._shown += [candidate.paper_id for candidate in chosen]
        texts, items = [], []
        for candidate in chosen:
            paper = self.kb.get(candidate.paper_id)
            if paper is None:  # cannot happen with a read-only database; be safe anyway
                continue
            terms = [term for query in queries[_symptom_of(candidate, queues, symptoms)] for term in query]
            digest = self.digests.write(paper, symptoms, terms)
            texts.append(digest.text)
            items.append({"id": paper.paper_id, "title": paper.title, **({"arxiv": paper.arxiv_id} if paper.arxiv_id else {}),
                          "hop": candidate.hop, "retrieval": candidate.retrieval, **({"via": candidate.via} if candidate.via else {}),
                          "score": round(candidate.score, 6), "digest": digest.source})
        meta = {"source": "pasa", "trigger": trigger, "symptoms": [symptom.value for symptom in symptoms], "items": items}
        return ExternalHints("\n\n".join(texts), meta)

    def settle(self, credits: Sequence[HintCredit]) -> int:
        """Append the credits of this episode to ``paper_outcomes.jsonl`` in ``write`` mode; returns how many."""
        if self.outcome_mode != "write" or self.ledger is None:
            return 0
        return self.ledger.append(
            Outcome(paper_id=credit.paper_id, delta_gain=round(credit.delta_gain, 6), symptoms=tuple(credit.symptoms), episode_id=self.episode_id,
                    exp_id=credit.exp_id, split_group=self.split_group, region=credit.region, patch_summary=credit.patch_summary)
            for credit in credits
        )


def _round_robin(queues: Sequence[Sequence[Candidate]], limit: int) -> List[Candidate]:
    """The best of each symptom in order, then the second best of each, ...; each paper once."""
    chosen: List[Candidate] = []
    seen: Set[str] = set()
    for depth in range(max(map(len, queues), default=0)):
        for queue in queues:
            if len(chosen) < limit and depth < len(queue) and queue[depth].paper_id not in seen:
                chosen.append(queue[depth])
                seen.add(queue[depth].paper_id)
    return chosen


def _symptom_of(candidate: Candidate, queues: Sequence[Sequence[Candidate]], symptoms: Sequence[Symptom]) -> Symptom:
    return next((symptom for symptom, queue in zip(symptoms, queues) if candidate in queue), symptoms[0])


def load_hint_source(
    directory: Union[str, Path], options: Optional[PaSaOptions] = None, *, outcomes: str = "read", episode_id: str = "", split_group: str = "held_in"
) -> Union[PaSaHints, PaperHints]:
    """``PaSaHints`` for a directory with ``papers.sqlite``, otherwise ``PaperHints`` over its ``*.md`` cards.

    Raises:
        CardError: Neither kind of library is there, or it cannot be used (``PaperError`` is a ``CardError``).
    """
    if is_paper_kb(directory):
        try:
            return PaSaHints(PaperKB(directory), options or PaSaOptions(), outcomes=outcomes, episode_id=episode_id, split_group=split_group)
        except ValueError as exc:
            raise PaperError(str(exc)) from exc
    return PaperHints(load_cards(directory))
