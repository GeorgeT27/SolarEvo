"""The offline PaSa knowledge base: building it, two-hop retrieval, digests and the Paper-to-Gain ledger.

Synthetic papers only; no network, no embedding model. Vectors are hand-made one-hot directions.
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
from unittest import mock

import numpy as np

from solarevo.autoresearch.regions import Symptom
from solarevo.paper_rag import (
    CrawlerSettings, DigestWriter, OfflineCrawler, Outcome, OutcomeLedger, PaSaHints, PaSaOptions, Paper, PaperError, PaperKB, build_kb,
    load_papers,
)
from solarevo.paper_rag.dense import DenseIndex
from solarevo.paper_rag.digest import code_signature, extractive_digest
from solarevo.paper_rag.hints import estimate_tokens
from solarevo.paper_rag.outcomes import weight
from solarevo.paper_rag.queries import rewritten_queries, rule_queries
from solarevo.paper_rag.schema import CodeSnippet
from solarevo.paper_rag.textnorm import match_expression, tokens

EXO_CODE = (
    "class ExoCrossAttention(nn.Module):\n"
    "    def __init__(self, d_model, n_heads=4, dropout=0.1):\n"
    "        super().__init__()\n"
    "        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)\n"
    "    def forward(self, x, cov):\n"
    "        return x + self.attn(x, cov, cov)[0]\n"
)
CORPUS: List[Dict[str, Any]] = [
    {"paper_id": "exo_base", "title": "Exogenous Variable Transformer", "arxiv_id": "2402.00001", "year": 2024,
     "symptoms": ["ramp_late"], "regions": ["covariate_fusion"], "cites": ["patch_base", "outside_paper"],
     "abstract": "Known future inputs such as weather forecasts are exogenous variables that most forecasters ignore.",
     "method_text": (
         "We propose an exogenous cross attention module in which patch tokens of the target attend to one token per future covariate. "
         "The target is split into patches of length 16, giving tokens of shape B x N x D. "
         "Each exogenous series is embedded into a single variate token. "
         "The module is inserted after every encoder block and added to the residual stream through a gate. "
         "The gate is initialised at zero, otherwise training is unstable in the first epochs. "
         "The number of heads and the dimension D are the main hyperparameters; we set the dropout to 0.1."),
     "code_snippets": [{"name": "ExoCrossAttention", "code": EXO_CODE}]},
    # Improves on exo_base but uses none of the words of the ramp_late queries: only the citation graph finds it.
    {"paper_id": "exo_gated", "title": "Gated Weather Token Mixer", "year": 2025, "cites": ["exo_base"],
     "method_text": "We propose a gated token mixer over weather tokens, building on the baseline encoder. Mixing weights are learned per step."},
    {"paper_id": "exo_lagged", "title": "Shift Aware Decoder", "year": 2025, "cites": ["exo_base"],
     "method_text": "A decoder estimates the time lag between irradiance forecasts and power before decoding the horizon."},
    {"paper_id": "cov_fusion_a", "title": "Covariate Fusion with Cross Attention",
     "abstract": "Future covariates and exogenous variables are fused by cross attention, a form of temporal fusion."},
    {"paper_id": "cov_fusion_b", "title": "Variable Selection for Future Covariates",
     "abstract": "A variable selection network weighs known future inputs and exogenous variables."},
    {"paper_id": "cov_fusion_c", "title": "Temporal Alignment of Exogenous Variables",
     "abstract": "Temporal alignment and phase shift correction of exogenous variables and future covariates."},
    {"paper_id": "patch_base", "title": "Patch Transformer for Series", "abstract": "Patching of series into tokens with channel independence."},
    {"paper_id": "moe_cn", "title": "专家混合用于异质天气", "symptoms": ["regime_conflict"],
     "method_text": "晴天与多云突变由不同专家处理，门控按云量路由，缓解两种工况此消彼长。"},
    {"paper_id": "revin", "title": "Reversible Instance Normalization",
     "abstract": "Reversible instance normalization removes non-stationary statistics; denormalization restores the level."},
    {"paper_id": "revin_twin", "title": "Statistics Shifting Layer", "abstract": "Removes and restores per-window statistics around the model."},
    {"paper_id": "peak_loss", "title": "Asymmetric Pinball Loss for Clipped Peaks",
     "abstract": "An asymmetric loss and a quantile loss reduce the bias at clipped peaks."},
    {"paper_id": "twin_a", "title": "Daily Cycle Model", "abstract": "Seasonality and periodicity of the daily cycle."},
    {"paper_id": "twin_b", "title": "Daily Cycle Model", "abstract": "Seasonality and periodicity of the daily cycle."},
    {"paper_id": "semantic_only", "title": "Sky Image Token Model", "abstract": "Encodes sky camera frames as tokens for nowcasting."},
    {"paper_id": "hidden_target", "title": "Unrelated Wording", "abstract": "Text that shares no word with any query of this test."},
    {"paper_id": "unrelated", "title": "Image Segmentation with Convolutions", "abstract": "Pixel labels via convolution."},
]
# One direction per topic: 0 covariates, 1 experts, 2 normalisation, 3 peaks, 4 patches, 5 other, 6 the twin's own, 7 hidden.
AXES = {"exo_base": 0, "exo_gated": 0, "exo_lagged": 0, "cov_fusion_a": 0, "cov_fusion_b": 0, "cov_fusion_c": 0, "semantic_only": 0,
        "moe_cn": 1, "revin": 2, "peak_loss": 3, "patch_base": 4, "twin_a": 5, "twin_b": 5, "unrelated": 5, "hidden_target": 7}


def write_jsonl(path: Path, papers: Sequence[Dict[str, Any]]) -> Path:
    path.write_text("\n".join(json.dumps(paper, ensure_ascii=False) for paper in papers) + "\n", encoding="utf-8")
    return path


def write_vectors(directory: Path) -> Dict[str, Any]:
    """Paper vectors, and symptom vectors: ramp_late points at hidden_target, regime_conflict at the experts."""
    ids = [paper["paper_id"] for paper in CORPUS]
    matrix = np.zeros((len(ids), 8), dtype=np.float32)
    for row, paper_id in enumerate(ids):
        if paper_id == "revin_twin":
            matrix[row, 2], matrix[row, 6] = 0.9, 0.436
        else:
            matrix[row, AXES[paper_id]] = 1.0
    np.save(directory / "paper_vectors.npy", matrix)
    (directory / "paper_ids.json").write_text(json.dumps(ids), encoding="utf-8")
    symptoms = np.zeros((2, 8), dtype=np.float32)
    symptoms[0, 7], symptoms[1, 1] = 1.0, 1.0
    np.save(directory / "symptom_vectors.npy", symptoms)
    (directory / "symptom_ids.json").write_text(json.dumps(["ramp_late", "regime_conflict"]), encoding="utf-8")
    return {"embeddings": (directory / "paper_vectors.npy", directory / "paper_ids.json"),
            "symptom_embeddings": (directory / "symptom_vectors.npy", directory / "symptom_ids.json")}


class KBCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = write_jsonl(self.root / "papers.jsonl", CORPUS)
        self.out = self.root / "pv_paper_kb"
        build_kb([self.source], self.out)

    def kb(self) -> PaperKB:
        kb = PaperKB(self.out)
        self.addCleanup(kb.close)
        return kb

    def crawl(self, symptom: Symptom, exclude: Sequence[str] = (), ledger: Optional[OutcomeLedger] = None, **settings: Any) -> Dict[str, Any]:
        crawler = OfflineCrawler(self.kb(), CrawlerSettings(**settings), ledger)
        return {candidate.paper_id: candidate for candidate in crawler.crawl(rule_queries(symptom), exclude, symptom)}

    def ranking(self, symptom: Symptom, ledger: Optional[OutcomeLedger] = None) -> List[str]:
        crawler = OfflineCrawler(self.kb(), CrawlerSettings(), ledger)
        return [candidate.paper_id for candidate in crawler.crawl(rule_queries(symptom), (), symptom)]


class TestSchema(unittest.TestCase):
    def test_markdown_paper_with_sections_and_code(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "timexer.md").write_text(
                "---\ntitle: \"TimeXer\"\narxiv: \"2402.19072\"\nyear: 2024\ncites: [patchtst]\nsymptoms: [ramp_late]\n---\n"
                "## Abstract\nExogenous variables.\n## Method\nCross attention to variate tokens.\n```python\n" + EXO_CODE + "```\n"
                "## Experiments\nBetter on EPF.\n## Caveats\nNeeds good weather forecasts.\n", encoding="utf-8")
            paper = load_papers([tmp])[0]
        self.assertEqual((paper.paper_id, paper.arxiv_id, paper.year, paper.cites), ("timexer", "2402.19072", 2024, ("patchtst",)))
        self.assertEqual((paper.abstract, paper.experiments_text), ("Exogenous variables.", "Better on EPF."))
        self.assertIn("Cross attention to variate tokens.", paper.method_text)
        self.assertIn("Caveats\nNeeds good weather forecasts.", paper.method_text)  # other headings stay method text
        self.assertNotIn("class ExoCrossAttention", paper.method_text)
        self.assertEqual([snippet.name for snippet in paper.code_snippets], ["ExoCrossAttention"])

    def test_a_paper_card_is_a_paper(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "cross.md").write_text("---\ntitle: X\nsymptoms: [ramp_late]\n---\n## Mechanism\nAttend to weather.\n", encoding="utf-8")
            paper = load_papers([tmp])[0]
        self.assertEqual((paper.paper_id, paper.symptoms), ("cross", (Symptom.RAMP_LATE,)))
        self.assertIn("Attend to weather.", paper.method_text)

    def test_every_bad_paper_is_named(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.jsonl").write_text(
                '{"paper_id": "p1", "title": "T", "abstract": "x"}\nnot json\n{"paper_id": "p2", "abstract": "x"}\n'
                '{"paper_id": "p3", "title": "T", "abstract": "x", "symptoms": ["sadness"]}\n'
                '{"paper_id": "p4", "title": "T", "abstract": "x", "venue": "NeurIPS"}\n{"paper_id": "p5", "title": "T"}\n', encoding="utf-8")
            write_jsonl(root / "b.jsonl", [{"paper_id": "p1", "title": "Again", "abstract": "x"}])
            with self.assertRaises(PaperError) as caught:
                load_papers([root])
        message = str(caught.exception)
        for reason in ("a.jsonl:2", "a.jsonl:3: needs a title", "sadness", "venue", "a.jsonl:6: needs an abstract", "p1 occurs 2 times"):
            self.assertIn(reason, message)

    def test_tokens_for_both_languages(self) -> None:
        self.assertEqual(tokens("CrossAttention future_grid"), ["cross", "attention", "crossattention", "future", "grid", "future_grid"])
        self.assertEqual(tokens("专家混合"), ["专家", "家混", "混合"])
        self.assertEqual(match_expression(["cross attention", "门控", "  "]), '"cross attention" OR "门控"')


class TestBuild(KBCase):
    def test_tables_edges_and_code(self) -> None:
        kb = self.kb()
        stats = kb.stats()
        self.assertEqual((stats["papers"], stats["edges"], stats["dangling_edges"], stats["code_papers"]), (len(CORPUS), 3, 1, 1))
        self.assertEqual(kb.cites("exo_base"), ["patch_base"])  # outside_paper is kept but not followed
        self.assertEqual(kb.cited_by("exo_base"), ["exo_gated", "exo_lagged"])
        self.assertEqual(kb.cited_by("patch_base"), ["exo_base"])
        paper = kb.get("exo_base")
        self.assertEqual(paper.code_snippets[0].code, EXO_CODE.strip())
        self.assertEqual(paper.regions[0].value, "covariate_fusion")

    def test_search_in_both_languages_and_tags(self) -> None:
        kb = self.kb()
        self.assertEqual(kb.search(["门控"], 5), [("moe_cn", mock.ANY)])
        self.assertEqual([hit[0] for hit in kb.search(["regime_conflict"], 5)], ["moe_cn"])  # the tag
        self.assertEqual(kb.search(["normalizations"], 5)[0][0], "revin")  # stemmed
        self.assertEqual(kb.search(["cross attention"], 5, exclude={"cov_fusion_a"})[0][0], "exo_base")
        self.assertEqual(kb.search(["cross attention"], 5, within={"revin"}), [])

    def test_incremental_update_and_prune(self) -> None:
        changed = [dict(paper) for paper in CORPUS]
        next(paper for paper in changed if paper["paper_id"] == "exo_gated")["cites"] = []
        changed.append({"paper_id": "new_one", "title": "New", "abstract": "Brand new.", "cites": ["exo_base"]})
        report = build_kb([write_jsonl(self.root / "v2.jsonl", changed)], self.out)
        self.assertEqual((report.added, report.updated, report.unchanged, report.removed), (1, 1, len(CORPUS) - 1, 0))
        self.assertEqual(self.kb().cited_by("exo_base"), ["exo_lagged", "new_one"])
        report = build_kb([write_jsonl(self.root / "v3.jsonl", changed[:3])], self.out, prune=True)
        self.assertEqual((report.papers, report.removed), (3, len(changed) - 3))
        self.assertEqual(self.kb().ids(), ["exo_base", "exo_gated", "exo_lagged"])

    def test_other_schema_versions_are_refused(self) -> None:
        con = sqlite3.connect(self.out / "papers.sqlite")
        with con:
            con.execute("UPDATE meta SET value = '99' WHERE key = 'schema_version'")
        con.close()
        with self.assertRaisesRegex(PaperError, "schema version 99"):
            PaperKB(self.out)
        with self.assertRaisesRegex(PaperError, "schema version 99"):
            build_kb([self.source], self.out)

    def test_vectors_that_do_not_fit_are_refused_when_building(self) -> None:
        files = write_vectors(self.root)
        np.save(self.root / "short.npy", np.zeros((2, 8)))
        with self.assertRaisesRegex(PaperError, "one row per id"):
            build_kb([self.source], self.out, embeddings=(self.root / "short.npy", files["embeddings"][1]))
        with self.assertRaisesRegex(PaperError, "needs embeddings.npy"):
            build_kb([self.source], self.out, symptom_embeddings=files["symptom_embeddings"])
        (self.root / "bad_ids.json").write_text('["ramp_late", "joy"]', encoding="utf-8")
        with self.assertRaisesRegex(PaperError, "unknown symptoms joy"):
            build_kb([self.source], self.out, embeddings=files["embeddings"],
                     symptom_embeddings=(files["symptom_embeddings"][0], self.root / "bad_ids.json"))

    def test_damaged_vectors_at_run_time_fall_back_to_bm25(self) -> None:
        (self.out / "embeddings.npy").write_bytes(b"not numpy")
        (self.out / "embedding_ids.json").write_text("[]", encoding="utf-8")
        with self.assertLogs("solarevo.paper_rag.dense", "WARNING"):
            kb = PaperKB(self.out)
        self.addCleanup(kb.close)
        self.assertIsNone(kb.dense)
        self.assertIn("exo_base", {candidate.paper_id for candidate in OfflineCrawler(kb).crawl(rule_queries(Symptom.RAMP_LATE))})


class TestCrawler(KBCase):
    def test_hop2_finds_the_improvement_through_cited_by(self) -> None:
        self.assertNotIn("exo_gated", self.crawl(Symptom.RAMP_LATE, hops=1))
        found = self.crawl(Symptom.RAMP_LATE)
        gated = found["exo_gated"]
        self.assertEqual((gated.hop, gated.via, gated.retrieval), (2, "exo_base", "cited_by"))
        self.assertEqual((found["patch_base"].hop, found["patch_base"].retrieval), (2, "cites"))
        self.assertGreater(gated.score, found["patch_base"].score)  # later work counts more than the work it built on
        self.assertEqual(found["exo_base"].hop, 1)

    def test_an_expanded_paper_that_matches_the_query_ranks_above_one_that_does_not(self) -> None:
        found = self.crawl(Symptom.RAMP_LATE, hop1_limit=3)
        lagged, gated = found["exo_lagged"], found["exo_gated"]
        self.assertEqual((lagged.hop, lagged.via), (2, "exo_base"))
        self.assertGreater(lagged.score, gated.score)

    def test_exclusions(self) -> None:
        found = self.crawl(Symptom.RAMP_LATE, exclude=["exo_base", "cov_fusion_a"])
        self.assertFalse({"exo_base", "cov_fusion_a"} & set(found))
        self.assertNotIn("exo_gated", found)  # its only way in was the excluded paper

    def test_nothing_relevant_gives_nothing(self) -> None:
        self.assertEqual(self.crawl(Symptom.WORSE_THAN_HINT), {})

    def test_bm25_alone_against_fusion_with_vectors(self) -> None:
        bm25 = self.crawl(Symptom.RAMP_LATE, hops=1)
        self.assertNotIn("semantic_only", bm25)
        self.assertTrue(all(candidate.retrieval == "bm25" for candidate in bm25.values()))
        build_kb([self.source], self.out, embeddings=write_vectors(self.root)["embeddings"])  # added to the existing knowledge base
        fused = self.crawl(Symptom.RAMP_LATE, hops=1)
        # Without a symptom vector the dense query is the mean of the best BM25 hits.
        self.assertEqual(fused["semantic_only"].retrieval, "dense")
        self.assertEqual(fused["exo_gated"].retrieval, "dense")
        self.assertEqual(fused["exo_base"].retrieval, "bm25+dense")
        self.assertNotIn("hidden_target", fused)
        self.assertNotIn("revin", fused)  # orthogonal vectors are below the similarity floor
        self.assertGreater(fused["exo_base"].score, bm25["exo_base"].score)

    def test_symptom_vectors_are_the_dense_query_where_present(self) -> None:
        build_kb([self.source], self.out, **write_vectors(self.root))
        found = self.crawl(Symptom.RAMP_LATE, hops=1)
        self.assertEqual(found["hidden_target"].retrieval, "dense")
        self.assertNotIn("semantic_only", found)
        self.assertIn("semantic_only", self.crawl(Symptom.UNUSED_INPUT, hops=1))  # no vector for it: pseudo-relevance feedback

    def test_sparse_seeds_get_vector_neighbours(self) -> None:
        build_kb([self.source], self.out, embeddings=write_vectors(self.root)["embeddings"])
        found = self.crawl(Symptom.STEADY_SKY_LEVEL, prf_docs=0)  # no dense query in hop 1
        twin = found["revin_twin"]
        self.assertEqual((twin.hop, twin.retrieval, twin.via), (2, "neighbour", "revin"))
        self.assertNotIn("revin_twin", self.crawl(Symptom.STEADY_SKY_LEVEL, prf_docs=0, sparse_degree=0))


class TestOutcomes(KBCase):
    def ledger(self) -> OutcomeLedger:
        return OutcomeLedger(self.out / "paper_outcomes.jsonl")

    def test_weight(self) -> None:
        self.assertEqual(weight(0, 0.0), 1.0)
        self.assertAlmostEqual(weight(1, 0.03), 1.4)
        self.assertAlmostEqual(weight(1, -0.03), 0.6)
        self.assertAlmostEqual(weight(8, 0.01), 1.04)  # small gains over many trials move little
        self.assertEqual(weight(1, 5.0), 1.4)

    def test_gains_rerank_and_losses_sink(self) -> None:
        self.assertEqual(self.ranking(Symptom.DAILY_RESIDUAL)[:2], ["twin_a", "twin_b"])  # a tie, in id order
        ledger = self.ledger()
        ledger.append([Outcome("twin_b", 0.02, ("daily_residual",), split_group="held_in"), Outcome("twin_a", -0.02, (), split_group="held_in")])
        self.assertEqual(self.ranking(Symptom.DAILY_RESIDUAL, ledger)[:2], ["twin_b", "twin_a"])
        self.assertLess(ledger.weight("twin_a"), 1.0)
        self.assertGreater(ledger.weight("twin_b", "daily_residual"), 1.0)

    def test_outcomes_of_evaluation_splits_are_ignored(self) -> None:
        ledger = self.ledger()
        ledger.append([Outcome("twin_b", 0.5, split_group="dev"), Outcome("twin_b", 0.5, split_group="ood")])
        self.assertEqual((ledger.read(), ledger.weight("twin_b")), ([], 1.0))

    def test_damaged_lines_are_skipped(self) -> None:
        ledger = self.ledger()
        ledger.append([Outcome("twin_b", 0.02, split_group="held_in")])
        with open(ledger.path, "a", encoding="utf-8") as handle:
            handle.write('{"paper_id": "twin_a", "delta_g\n{"paper_id": "x", "delta_gain": 0.1, "split_group": "held_in", "future_key": 1}\n')
        with self.assertLogs("solarevo.paper_rag.outcomes", "WARNING"):
            self.assertEqual([outcome.paper_id for outcome in ledger.read()], ["twin_b", "x"])

    def test_concurrent_appends_stay_whole_lines(self) -> None:
        def worker(number: int) -> None:
            own = OutcomeLedger(self.out / "paper_outcomes.jsonl")
            for index in range(25):
                own.append([Outcome(f"p{number}", 0.001 * index, ("ramp_late",), "e", f"exp_{index}", "held_in", patch_summary="x" * 3000)] * 3)

        threads = [threading.Thread(target=worker, args=(number,)) for number in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        lines = self.ledger().path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 8 * 25 * 3)
        self.assertEqual(len(self.ledger().read()), len(lines))


class TestDigests(KBCase):
    def test_extractive_digest_follows_the_template(self) -> None:
        kb = self.kb()
        terms = [term for query in rule_queries(Symptom.RAMP_LATE) for term in query]
        digest = DigestWriter(kb).write(kb.get("exo_base"), [Symptom.RAMP_LATE], terms)
        self.assertEqual(digest.source, "extractive")
        lines = digest.text.splitlines()
        self.assertEqual(lines[:2], ["# Exogenous Variable Transformer", "Targets: covariate_fusion"])
        self.assertTrue(lines[2].startswith("Mechanism: We propose an exogenous cross attention module"))
        self.assertIn("Code: class ExoCrossAttention(d_model, n_heads=4, dropout=0.1) -> forward(x, cov)", lines)
        self.assertRegex(digest.text, r"L1 pitfalls: The gate is initialised at zero")
        self.assertRegex(digest.text, r"HPO knobs: The number of heads")
        self.assertLessEqual(estimate_tokens(digest.text), 250)

    def test_long_methods_are_cut_to_the_limit(self) -> None:
        sentences = " ".join(f"We propose variant {i} of a cross attention gate with many details about tensors." for i in range(300))
        paper = Paper.from_mapping({"paper_id": "long", "title": "Long", "method_text": sentences, "code_snippets": [EXO_CODE]})
        for limit in (250, 120, 40):
            text = DigestWriter(max_tokens=limit).write(paper, []).text
            self.assertLessEqual(estimate_tokens(text), limit, text)
            self.assertTrue(text.startswith("# Long\n"))

    def test_code_signature_of_broken_or_plain_code(self) -> None:
        self.assertEqual(code_signature(CodeSnippet("x", "class Gate(nn.Module):\n    def __init__(self, d,\n")), "class Gate")
        self.assertEqual(code_signature(CodeSnippet("x", "def loss(pred, target, *, alpha=0.5):\n    return 0\n")), "def loss(pred, target, alpha=0.5)")
        self.assertEqual(extractive_digest(Paper("p", "T", abstract="Short.")), "")

    def test_llm_digest_then_stored_then_extractive(self) -> None:
        seen: List[Any] = []

        def llm(paper: Paper, symptoms: Sequence[Symptom]) -> str:
            seen.append((paper.paper_id, list(symptoms)))
            return "\n".join(f"Mechanism line {i} with a fair number of words in it." for i in range(400))

        stored = dict(next(paper for paper in CORPUS if paper["paper_id"] == "exo_gated"), digest="Mechanism: a stored digest.")
        build_kb([write_jsonl(self.root / "v2.jsonl", [stored])], self.out)
        kb = self.kb()
        digest = DigestWriter(kb, llm=llm).write(kb.get("exo_gated"), [Symptom.RAMP_LATE])
        self.assertEqual((digest.source, seen), ("llm", [("exo_gated", [Symptom.RAMP_LATE])]))
        self.assertLessEqual(estimate_tokens(digest.text), 250)

        def broken(paper: Paper, symptoms: Sequence[Symptom]) -> str:
            raise TimeoutError("server gone")

        with self.assertLogs("solarevo.paper_rag.digest", "ERROR"):
            digest = DigestWriter(kb, llm=broken).write(kb.get("exo_gated"), [])
        self.assertEqual((digest.source, digest.text.splitlines()[-1]), ("stored", "Mechanism: a stored digest."))
        self.assertEqual(DigestWriter(kb, llm=lambda paper, symptoms: "  ").write(kb.get("exo_base"), []).source, "extractive")


class TestPaSaHints(KBCase):
    def hints(self, **options: Any) -> PaSaHints:
        return PaSaHints(self.kb(), PaSaOptions(**options), outcomes="off")

    def test_two_new_papers_per_request_and_three_requests(self) -> None:
        hints = self.hints()
        shown: List[str] = []
        for _ in range(3):
            found = hints.request("start", [Symptom.RAMP_LATE, Symptom.REGIME_CONFLICT])
            ids = [item["id"] for item in found.meta["items"]]
            self.assertEqual(len(ids), 2)
            self.assertFalse(set(ids) & set(shown))
            shown += ids
            for digest in found.text.split("\n\n# "):
                self.assertLessEqual(estimate_tokens(digest), 250)
        self.assertEqual(shown[:2], ["exo_base", "moe_cn"])  # one per symptom first
        self.assertIsNone(hints.request("setback", [Symptom.RAMP_LATE]))
        hints.reset()
        again = hints.request("start", [Symptom.RAMP_LATE, Symptom.REGIME_CONFLICT])
        self.assertEqual([item["id"] for item in again.meta["items"]], shown[:2])

    def test_meta_says_how_each_paper_was_found(self) -> None:
        found = self.hints(per_request=6).request("start", [Symptom.RAMP_LATE])
        items = {item["id"]: item for item in found.meta["items"]}
        self.assertEqual((found.meta["source"], found.meta["symptoms"]), ("pasa", ["ramp_late"]))
        self.assertEqual({key: items["exo_base"][key] for key in ("title", "arxiv", "hop", "retrieval", "digest")},
                         {"title": "Exogenous Variable Transformer", "arxiv": "2402.00001", "hop": 1, "retrieval": "bm25", "digest": "extractive"})
        self.assertEqual((items["exo_gated"]["hop"], items["exo_gated"]["via"]), (2, "exo_base"))

    def test_nothing_new_is_not_counted(self) -> None:
        hints = self.hints(max_requests=1)
        self.assertIsNone(hints.request("start", [Symptom.WORSE_THAN_HINT]))
        self.assertIsNone(hints.request("start", []))
        self.assertIsNotNone(hints.request("start", [Symptom.PEAK_BIAS]))

    def test_query_rewriter_adds_queries_and_may_fail(self) -> None:
        calls: List[Any] = []

        def rewriter(symptoms: Any, trigger: str, shown: Any, context: Any) -> List[str]:
            calls.append((list(symptoms), trigger, list(shown), dict(context)))
            return ["sky camera, nowcasting"]

        hints = self.hints(per_request=10, query_rewriter=rewriter)
        found = hints.request("saturated", [Symptom.RAMP_LATE], context={"failed_hypotheses": ["cross attention"]})
        self.assertIn("semantic_only", [item["id"] for item in found.meta["items"]])
        self.assertEqual(calls, [([Symptom.RAMP_LATE], "saturated", [], {"failed_hypotheses": ["cross attention"]})])
        with self.assertLogs("solarevo.paper_rag.queries", "ERROR"):
            self.assertEqual(rewritten_queries(lambda *a: 1 / 0, [Symptom.RAMP_LATE], "start", [], {}), [])

    def test_the_same_request_gives_the_same_answer(self) -> None:
        first, second = (self.hints().request("start", [Symptom.RAMP_LATE]) for _ in range(2))
        self.assertEqual((first.text, first.meta), (second.text, second.meta))


class TestDenseIndex(unittest.TestCase):
    def test_search_and_neighbours(self) -> None:
        index = DenseIndex(["a", "b", "c"], [[1, 0], [0.9, 0.1], [0, 3]])
        self.assertEqual([hit[0] for hit in index.search([2, 0], 2)], ["a", "b"])
        self.assertEqual([hit[0] for hit in index.neighbours("a", 5)], ["b", "c"])
        self.assertEqual(index.search([1, 0, 0], 2), [])  # wrong dimension
        self.assertAlmostEqual(float(np.linalg.norm(index.mean(["a", "c", "unknown"]))), 1.0, places=5)
        with self.assertRaises(ValueError):
            DenseIndex(["a"], [[1, 0], [0, 1]])


if __name__ == "__main__":
    unittest.main()
