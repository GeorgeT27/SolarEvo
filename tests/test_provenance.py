"""Provenance checks over the historical pilot and isolated new releases."""

import argparse
import hashlib
import io
import json
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from solarevo_kb import provenance, snippets
from solarevo_kb.files import by_id, dump_rows

ROOT = Path(__file__).resolve().parents[1]
PAPERS = ROOT / "data/seed10"
METADATA = ROOT / "data/metadata"


class ProvenanceTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.sources = self.root / "input.jsonl"
        self.out = self.root / "metadata"
        self.papers = provenance.load_papers([PAPERS])
        self.rows = by_id(METADATA / "sources.jsonl")
        dump_rows(self.sources, self.rows.values())

    def test_legacy_pilot_preserves_historical_scope(self):
        report = provenance.validate_metadata(self.papers, METADATA)
        self.assertEqual(
            report, {"papers": 10, "sources": 10, "reviews": 10, "snippets": 3, "tested_snippets": 3}
        )

    def test_new_review_without_execution(self):
        report = provenance.generate_reviews(self.papers, self.sources, self.out)
        self.assertEqual(report["tested_snippets"], 0)
        self.assertEqual(by_id(self.out / "sources.jsonl"), self.rows)
        for pid, row in by_id(self.out / "reviews.jsonl").items():
            self.assertEqual(row["status"], "automated_checks_only")
            self.assertEqual(row["checks"]["PV_model_L1"], "not_run")
            self.assertEqual(row["checks"]["PV_training"], "not_run")
            self.assertIsNone(row["torch_cpu_test"])
            if pid in snippets.EXAMPLES:
                self.assertEqual(row["checks"]["gradient_cpu"], "not_run")
        with self.assertRaises(FileExistsError):
            provenance.generate_reviews(self.papers, self.sources, self.out)

    def test_without_code_and_truncated_digest(self):
        from solarevo.paper_rag import Paper

        p = Paper("demo", "Demo", abstract="方法描述", digest="long " * 1000 + "end")
        dump_rows(
            self.sources,
            [
                {
                    "paper_id": "demo",
                    "title": "Demo",
                    "year": None,
                    "source_url": "https://example.org/demo",
                    "evidence": "摘要",
                    "cites": [],
                }
            ],
        )
        report = provenance.generate_reviews([p], self.sources, self.out)
        self.assertEqual(report["snippets"], 0)
        row = by_id(self.out / "reviews.jsonl")["demo"]
        self.assertEqual(row["checks"]["digest_complete"], "truncated")
        self.assertIsNone(row["snippet_name"])

    def test_multiple_snippets_link_to_local_sources_without_running(self):
        from solarevo.paper_rag import CodeSnippet, Paper

        code = "raise RuntimeError('never run corpus code')"
        parts = tuple(CodeSnippet(name, code) for name in ("alpha", "beta"))
        p = Paper("demo", "Demo", abstract="方法描述", code_snippets=parts)
        items = [
            {
                "snippet_name": s.name,
                "sha256": hashlib.sha256(s.code.encode()).hexdigest(),
                "source_url": "local:tools/module.py",
                "license": "MIT",
            }
            for s in parts
        ]
        row = {
            "paper_id": "demo",
            "title": "Demo",
            "year": None,
            "snippets": items,
            "source_url": "https://example.org/demo",
            "evidence": "摘要",
            "cites": [],
        }
        dump_rows(self.sources, [row])
        report = provenance.generate_reviews([p], self.sources, self.out)
        self.assertEqual(report["snippets"], 2)
        self.assertEqual(report["tested_snippets"], 0)
        self.assertEqual(by_id(self.out / "reviews.jsonl")["demo"]["snippet_names"], ["alpha", "beta"])
        items[1]["snippet_name"] = "alpha"
        dump_rows(self.sources, [row])
        with self.assertRaisesRegex(ValueError, "snippet_name"):
            provenance.generate_reviews([p], self.sources, self.root / "wrong")

    def test_extract_code_link_and_conflicts(self):
        extraction = self.root / "extracted"
        snippets.extract(ROOT / "configs/snippets.example.json", self.papers, extraction)
        evidence = extraction / "metadata/snippets.jsonl"
        self.rows["patchtst"].pop("snippet")
        dump_rows(self.sources, self.rows.values())
        papers = provenance.load_papers([extraction / "papers"])
        report = provenance.generate_reviews(papers, self.sources, self.out, snippet_sources=evidence)
        self.assertEqual(report["snippets"], 3)
        merged = by_id(self.out / "sources.jsonl")
        self.assertEqual(merged["dlinear"]["snippet"]["license"], "LOCAL-ORIGINAL")
        self.assertIn("notes", merged["dlinear"]["snippet"])
        self.assertIn("file_sha256", merged["patchtst"]["snippet"])
        bad = by_id(evidence)
        bad["dlinear"]["sha256"] = "f" * 64
        dump_rows(evidence, bad.values())
        with self.assertRaisesRegex(ValueError, "冲突"):
            provenance.generate_reviews(papers, self.sources, self.root / "bad", snippet_sources=evidence)

    def test_external_cannot_claim_original_or_skip_license(self):
        from solarevo.paper_rag import CodeSnippet

        code = "def split_history(x): return x"
        snippet = CodeSnippet("split_history", code)
        papers = [replace(p, code_snippets=(snippet,)) if p.paper_id == "dlinear" else p for p in self.papers]
        required = {"snippet_name": snippet.name, "sha256": hashlib.sha256(code.encode()).hexdigest()}
        link = "https://example.org/project"
        for extra in (
            {},
            {"external_code": False},
            {"source_url": link, "license": "UNREVIEWED"},
            {"source_url": link, "license": "LOCAL-ORIGINAL"},
            {"source_url": link},
            {"source_url": link, "license": "MIT", "kind": "original_example"},
            {"source_url": "local:../other/code.py", "license": "MIT"},
        ):
            with self.subTest(extra=extra):
                self.rows["dlinear"]["snippet"] = {**required, **extra}
                dump_rows(self.sources, self.rows.values())
                with self.assertRaisesRegex(ValueError, "split_history"):
                    provenance.generate_reviews(papers, self.sources, self.out)
        self.rows["dlinear"]["snippet"] = {**required, "source_url": link, "license": "MIT"}
        dump_rows(self.sources, self.rows.values())
        self.assertEqual(provenance.generate_reviews(papers, self.sources, self.out)["tested_snippets"], 0)

    def test_inconsistent_sources_do_not_publish(self):
        invalid = [
            ("title", "wrong"),
            ("year", 2025.0),
            ("cites", []),
            ("evidence", " "),
            ("source_url", "http://example.org"),
            ("source_url", "https://user:secret@example.org"),
            ("source_url", "https://arxiv.org/abs/1234.5678"),
            ("source_url", False),
            ("citation_evidence", None),
            ("citation_source", "https:///empty"),
        ]
        for key, value in invalid:
            with self.subTest(key=key, value=value):
                rows = dict(self.rows)
                rows["pv_post"] = {**rows["pv_post"], key: value}
                dump_rows(self.sources, rows.values())
                with self.assertRaisesRegex(ValueError, key):
                    provenance.generate_reviews(self.papers, self.sources, self.out)
                self.assertFalse(self.out.exists())
        self.rows["dlinear"]["snippet"]["sha256"] = "0" * 64
        dump_rows(self.sources, self.rows.values())
        with self.assertRaisesRegex(ValueError, "sha256"):
            provenance.generate_reviews(self.papers, self.sources, self.out)

    def test_id_set_and_local_citations(self):
        rows = list(self.rows.values())
        for bad in (rows[1:], rows + [rows[0]], rows + [{**rows[0], "paper_id": "extra"}]):
            dump_rows(self.sources, bad)
            with self.assertRaisesRegex(ValueError, "ID"):
                provenance.generate_reviews(self.papers, self.sources, self.out)
        dump_rows(self.sources, [self.rows["pv_post"]])
        with self.assertRaisesRegex(ValueError, "库外 ID"):
            provenance.generate_reviews(
                [next(p for p in self.papers if p.paper_id == "pv_post")], self.sources, self.out
            )

    def test_bad_review_and_changed_content(self):
        provenance.generate_reviews(self.papers, self.sources, self.out)
        reviews = self.out / "reviews.jsonl"
        rows = by_id(reviews)
        changed = [replace(p, abstract="changed") if p.paper_id == "dlinear" else p for p in self.papers]
        with self.assertRaisesRegex(ValueError, "content_hash"):
            provenance.validate_metadata(changed, self.out)
        for key, value in (
            ("status", "approved"),
            ("estimated_tokens", 1000),
            ("snippet_name", "wrong"),
            ("torch_cpu_test", "2.9.1"),
            ("checks", {}),
        ):
            with self.subTest(key=key):
                bad = dict(rows)
                bad["dlinear"] = {**rows["dlinear"], key: value}
                dump_rows(reviews, bad.values())
                with self.assertRaises(ValueError):
                    provenance.validate_metadata(self.papers, self.out)
        rows.pop("dlinear")
        dump_rows(reviews, rows.values())
        with self.assertRaisesRegex(ValueError, "dlinear"):
            provenance.validate_metadata(self.papers, self.out)

    def test_invalid_test_result_is_not_accepted(self):
        examples = {
            "torch_cpu_test": "2.9.1",
            "examples": {"dlinear": {"name": "split_history", "sha256": "wrong"}},
        }
        with self.assertRaisesRegex(ValueError, "dlinear"):
            provenance.generate_reviews(self.papers, self.sources, self.out, examples)
        self.assertFalse(self.out.exists())

    def test_commands_offline(self):
        parser = argparse.ArgumentParser()
        provenance.register(parser.add_subparsers())
        commands = [
            ["review", "--papers", str(PAPERS), "--sources", str(self.sources), "--out", str(self.out)],
            ["check-metadata", "--papers", str(PAPERS), "--metadata", str(self.out)],
        ]
        with patch.object(snippets, "validate_examples") as validate:
            for argv in commands:
                args = parser.parse_args(argv)
                with redirect_stdout(io.StringIO()) as log:
                    self.assertEqual(args.handler(args), 0)
                self.assertEqual(json.loads(log.getvalue())["tested_snippets"], 0)
            validate.assert_not_called()

    @unittest.skipUnless(find_spec("torch"), "PyTorch optional")
    def test_real_cpu_results(self):
        result = snippets.validate_examples(self.papers)
        report = provenance.generate_reviews(self.papers, self.sources, self.out, result)
        self.assertEqual(report["tested_snippets"], 3)
        row = by_id(self.out / "reviews.jsonl")["dlinear"]
        self.assertEqual(row["torch_cpu_test"], result["torch_cpu_test"])
        self.assertEqual(row["checks"]["gradient_cpu"], "pass")
        self.assertEqual(row["status"], "automated_checks_only")


if __name__ == "__main__":
    unittest.main()
