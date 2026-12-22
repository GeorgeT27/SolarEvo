"""Reference papers for the data-collecting model, chosen by symptom. Offline in both of its forms:

* a directory of Markdown paper cards prepared by people (``cards``, ``selector``, ``hints``);
* an offline PaSa knowledge base, ``papers.sqlite`` with FTS5, citation graph and optional vectors, searched
  in two hops and condensed to method digests (``schema``, ``store``, ``crawler``, ``digest``, ``pasa``).

``load_hint_source`` tells them apart.
"""

from .cards import CardError, MethodCard, load_cards
from .crawler import Candidate, CrawlerSettings, OfflineCrawler
from .digest import DigestWriter, MethodDigest
from .hints import PaperHints
from .outcomes import OUTCOME_MODES, Outcome, OutcomeLedger
from .pasa import PaSaHints, PaSaOptions, load_hint_source
from .schema import CodeSnippet, Paper, PaperError, load_papers
from .selector import select_cards
from .store import BuildReport, PaperKB, build_kb, is_paper_kb

__all__ = [
    "OUTCOME_MODES", "BuildReport", "Candidate", "CardError", "CodeSnippet", "CrawlerSettings", "DigestWriter", "MethodCard",
    "MethodDigest", "OfflineCrawler", "Outcome", "OutcomeLedger", "PaSaHints", "PaSaOptions", "Paper", "PaperError", "PaperHints", "PaperKB",
    "build_kb", "is_paper_kb", "load_cards", "load_hint_source", "load_papers", "select_cards",
]
