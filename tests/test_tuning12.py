"""Offline checks for the arXiv pilot. No source PDF, account or API key required."""

import tempfile
import unittest
from argparse import Namespace
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from solarevo_kb.builder import reader
from solarevo_kb.files import by_id, load
from solarevo_kb.provenance import validate_metadata
from solarevo_kb.release import verify_package

from scripts import reproduce_tuning12 as pilot


class TuningPilot(unittest.TestCase):
    def test_selection_is_reconciled_and_not_double_counted(self):
        chosen = pilot.select()
        data = by_id(pilot.REPORTS / "impact.jsonl")
        works = [data[p["paper_id"]] for p in chosen]
        self.assertEqual(
            Counter(w["domain"] for w in works),
            {"deep_learning_tuning": 6, "time_series": 3, "photovoltaic": 3},
        )
        self.assertTrue(all(w["rank"] * 3 <= w["domain_n"] and not w["is_retracted"] for w in works))
        self.assertEqual(len({w["openalex"] for w in works}), 12)
        self.assertTrue(all(len(w["matched_dois"]) >= 1 for w in works))

    def test_evidence_and_human_decisions(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            papers = pilot.curate(out, pilot.select())
            self.assertEqual(
                (out / "papers/papers.jsonl").read_bytes(), (pilot.DATA / "papers/papers.jsonl").read_bytes()
            )
            sources = by_id(out / "metadata/sources.jsonl")
            self.assertEqual(sources, by_id(pilot.DATA / "metadata/sources.jsonl"))
            self.assertEqual(sum(len(p.cites) for p in papers), 2)
            lock = load(pilot.DATA / "pdf-lock.json")
            for p in papers:
                row = sources[p.paper_id]
                self.assertEqual(row["pdf_sha256"], lock[p.arxiv_id])
                self.assertTrue(p.method_text and p.experiments_text and row["evidence"])
                self.assertEqual(len(p.digest.splitlines()), 3)
            validate_metadata(papers, pilot.DATA / "metadata")
            with self.assertRaisesRegex(ValueError, "人工复核"):
                validate_metadata(papers, pilot.DATA / "metadata", require_approval=True)

    def test_real_package_and_full_text_topics(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        work = Path(tmp.name)
        with redirect_stdout(StringIO()):
            pilot.run(Namespace(pdf_dir=None, online=False, inspect_only=False), work)
        root = work / "release" / pilot.NAME
        actual = verify_package(root, root.parent / (pilot.NAME + ".zip"))
        self.assertEqual(actual, load(work / "summary.json")["package"])
        # ZIP bytes include the checkout and runtime versions. Compare stable fields across machines.
        reference = load(pilot.REPORTS / "summary.json")["package"]
        for key in ("release_id", "files", "papers"):
            self.assertEqual(actual[key], reference[key])
        tests = load(pilot.EVAL / "tuning12.json")
        with reader(root / "kb") as hints:
            self.assertEqual(hints.kb.stats()["dangling_edges"], 0)
            self.assertEqual(hints.kb.stats()["papers"], 12)
            for topic in tests["topics"]:
                results = hints.kb.search(topic["terms"], limit=2)
                self.assertTrue(set(topic["accept"]) & {key for key, _ in results})
            self.assertFalse(hints.kb.search(["偏差"], limit=2))

    def test_positive_cases_and_separate_legacy_regression(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            path = Path(tmp)
            pilot.run(Namespace(pdf_dir=None, online=False, inspect_only=True), path)
            self.assertEqual(load(path / "verification.json"), load(pilot.REPORTS / "verification.json"))
            self.assertEqual(load(path / "queries.json"), load(pilot.REPORTS / "queries.json"))
            self.assertEqual(load(path / "combined/original_answers.json")["hit_at_2"], 11)
            self.assertEqual(load(path / "summary.json")["symptoms"]["default"]["hit_at_2"], 7)
