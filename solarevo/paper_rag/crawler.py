"""Offline Crawler: two hops through the local knowledge base, after PaSa's crawler (arXiv:2501.10120).

Hop 1 fuses the BM25 results of every query, and a dense result where there are vectors, by Reciprocal
Rank Fusion. The dense query is the symptom's own vector if the knowledge base has one, otherwise the mean
vector of the best BM25 hits (pseudo-relevance feedback), so no embedding model is needed at run time.

Hop 2 follows the citation graph from the best hop-1 papers: ``cited_by`` finds the later work that improved
on a baseline, ``cites`` the work it builds on. A seed with few citations inside the knowledge base gets its
nearest vectors instead. An expanded paper scores a fraction of its seed's score, less again if it shares no
word with the queries, so that the graph can bring up a paper that says it differently but not one that is
about something else.

Every score is finally weighted by the paper's record in ``paper_outcomes.jsonl``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Collection, Dict, List, Optional, Sequence, Tuple

from solarevo.autoresearch.regions import Symptom

from .outcomes import OutcomeLedger
from .queries import Query
from .store import PaperKB


@dataclass(frozen=True)
class Candidate:
    paper_id: str
    score: float
    hop: int
    retrieval: str  # bm25, dense, bm25+dense; cited_by, cites, neighbour for hop 2
    via: str = ""  # the hop-1 paper a hop-2 paper was found from


@dataclass(frozen=True)
class CrawlerSettings:
    hops: int = 2
    hop1_limit: int = 15
    rrf_k: int = 60
    prf_docs: int = 5  # BM25 hits whose mean vector is the dense query without a symptom vector
    seeds: int = 5  # hop-1 papers that are expanded
    per_seed: int = 4
    hop2_decay: float = 0.5
    cites_factor: float = 0.8  # older work a seed builds on is a little less likely to be the fix than newer work
    unmatched_factor: float = 0.3  # an expanded paper that shares no word with the queries
    sparse_degree: int = 2  # seeds with fewer citations inside the knowledge base get vector neighbours
    neighbours: int = 3
    min_similarity: float = 0.2  # dense hits below this cosine are not evidence, only the rest of a ranking


class OfflineCrawler:
    def __init__(self, kb: PaperKB, settings: CrawlerSettings = CrawlerSettings(), outcomes: Optional[OutcomeLedger] = None) -> None:
        self.kb, self.settings, self.outcomes = kb, settings, outcomes

    def crawl(self, queries: Sequence[Query], exclude: Collection[str] = (), symptom: Optional[Symptom] = None) -> List[Candidate]:
        """Candidates for one symptom, best first; none of ``exclude``."""
        exclude = set(exclude)
        found = self._hop1(queries, exclude, symptom)
        if self.settings.hops >= 2 and found:
            found += self._hop2(found, queries, exclude, symptom)
        return sorted(found, key=lambda candidate: (-candidate.score, candidate.paper_id))

    def _hop1(self, queries: Sequence[Query], exclude: Collection[str], symptom: Optional[Symptom]) -> List[Candidate]:
        limit = self.settings.hop1_limit
        lexical = [[paper_id for paper_id, _ in self.kb.search(query, limit, exclude)] for query in queries]
        dense = self._dense(lexical, exclude, symptom)
        scores: Dict[str, float] = {}
        for ranking in [*lexical, dense]:
            for rank, paper_id in enumerate(ranking, 1):
                scores[paper_id] = scores.get(paper_id, 0.0) + 1.0 / (self.settings.rrf_k + rank)
        in_lexical = {paper_id for ranking in lexical for paper_id in ranking}
        best = sorted(scores, key=lambda paper_id: (-scores[paper_id], paper_id))[:limit]
        return [
            Candidate(paper_id, scores[paper_id] * self._weight(paper_id, symptom), 1,
                      "+".join(name for name, hit in (("bm25", paper_id in in_lexical), ("dense", paper_id in dense)) if hit))
            for paper_id in best
        ]

    def _dense(self, lexical: List[List[str]], exclude: Collection[str], symptom: Optional[Symptom]) -> List[str]:
        index = self.kb.dense
        if index is None:
            return []
        vectors = self.kb.symptom_vectors
        query = vectors.vector(symptom.value) if vectors is not None and symptom is not None else None
        if query is None:
            top = sorted({paper_id: rank for ranking in lexical for rank, paper_id in enumerate(ranking)}.items(), key=lambda item: (item[1], item[0]))
            query = index.mean([paper_id for paper_id, _ in top[: self.settings.prf_docs]])
        if query is None:
            return []
        return [paper_id for paper_id, similarity in index.search(query, self.settings.hop1_limit, exclude) if similarity >= self.settings.min_similarity]

    def _hop2(self, hop1: List[Candidate], queries: Sequence[Query], exclude: Collection[str], symptom: Optional[Symptom]) -> List[Candidate]:
        settings, taken = self.settings, {candidate.paper_id for candidate in hop1} | set(exclude)
        reached: List[Tuple[Candidate, str, str]] = []  # seed, paper, relation
        for seed in sorted(hop1, key=lambda candidate: (-candidate.score, candidate.paper_id))[: settings.seeds]:
            later, earlier = self.kb.cited_by(seed.paper_id), self.kb.cites(seed.paper_id)
            linked = [(paper_id, "cited_by") for paper_id in later] + [(paper_id, "cites") for paper_id in earlier]
            if len(linked) < settings.sparse_degree and self.kb.dense is not None:
                linked += [(paper_id, "neighbour") for paper_id, similarity in self.kb.dense.neighbours(seed.paper_id, settings.neighbours, taken)
                           if similarity >= settings.min_similarity]
            relations: Dict[str, str] = {}
            for paper_id, relation in linked:  # a paper both cited and citing counts as citing
                relations.setdefault(paper_id, relation)
            fresh = [(paper_id, relation) for paper_id, relation in relations.items() if paper_id not in taken]
            reached += [(seed, paper_id, relation) for paper_id, relation in sorted(fresh, key=lambda item: (item[1] != "cited_by", item[0]))[: settings.per_seed]]
        if not reached:
            return []
        pool = {paper_id for _, paper_id, _ in reached}
        terms = [term for query in queries for term in query]
        matched = {paper_id for paper_id, _ in self.kb.search(terms, len(pool), within=pool)}
        best: Dict[str, Candidate] = {}
        for seed, paper_id, relation in reached:
            factor = settings.hop2_decay * (settings.cites_factor if relation == "cites" else 1.0)
            factor *= 1.0 if paper_id in matched else settings.unmatched_factor
            candidate = Candidate(paper_id, seed.score * factor * self._weight(paper_id, symptom), 2, relation, seed.paper_id)
            if paper_id not in best or candidate.score > best[paper_id].score:
                best[paper_id] = candidate
        return list(best.values())

    def _weight(self, paper_id: str, symptom: Optional[Symptom]) -> float:
        return self.outcomes.weight(paper_id, symptom.value if symptom else None) if self.outcomes is not None else 1.0
