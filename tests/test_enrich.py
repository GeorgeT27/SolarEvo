import argparse
import json
import tempfile
import unittest
from pathlib import Path

from solarevo.autoresearch.regions import Symptom
from solarevo.paper_rag import Paper, load_papers
from solarevo.paper_rag.digest import DigestWriter
from solarevo.tools.protocol import Region

from solarevo_kb.enrich import register, select_papers


class Selection(unittest.TestCase):
    def test_strict_order_and_in_library_citations(self):
        a = Paper("a", "First", abstract="A", cites=("c", "b"))
        b = Paper("b", "Second", abstract="B")
        result = select_papers([a, b], ["b", "a"])
        self.assertEqual([p.paper_id for p in result], ["b", "a"])
        self.assertEqual(result[1].cites, ("b",))
        self.assertEqual(a.cites, ("c", "b"))
        for papers, ids in [([a, a], ["a"]), ([a], ["a", "a"]), ([a], []), ([a], ["missing"]), ([a], "a")]:
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                select_papers(papers, ids)


class Enrichment(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "data"
        self.data.mkdir()
        self.src = self.data / "papers.jsonl"
        self.out = self.root / "output.jsonl"
        self.report = self.root / "report.json"
        self.config = self.root / "config.json"
        self.cli = argparse.ArgumentParser()
        register(self.cli.add_subparsers())

    def write(self, *records):
        self.src.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")

    def run_cli(self, *extra):
        args = self.cli.parse_args(
            ["enrich", str(self.data), "--out", str(self.out), "--report", str(self.report), *extra]
        )
        self.assertEqual(args.handler(args), 0)
        return load_papers([self.out]), json.loads(self.report.read_text(encoding="utf-8"))

    def test_filters_and_field_evidence(self):
        self.write(
            {
                "paper_id": "a",
                "title": "真实爬坡滞后",
                "method_text": "通过时间对齐检测滞后。",
                "cites": ["b", "c"],
                "year": "2024",
            },
            {"paper_id": "b", "title": "Prior", "abstract": "Lag", "year": 2021},
            {"paper_id": "c", "title": "Another", "abstract": "Future covariates"},
            {"paper_id": "d", "title": "Other", "abstract": "No match", "year": 2024},
            {"paper_id": "e", "title": "Excluded by ID", "abstract": "No match", "year": 2023},
        )
        papers, report = self.run_cli(
            "--ids",
            "a",
            "b",
            "c",
            "d",
            "--min-year",
            "2024",
            "--max-year",
            "2024",
            "--symptoms",
            "ramp_late",
            "--prune-cites",
        )
        self.assertEqual(report["excluded"], {"b": "year", "c": "year", "d": "symptoms", "e": "id"})
        entry = report["papers"]["a"]
        self.assertEqual(entry["out_of_subset_cites"], ["b", "c"])
        evidence = {r["symptom"]: r for r in entry["evidence"]}
        self.assertIn({"field": "title", "term": "滞后", "weight": 3}, evidence["ramp_late"]["matches"])
        self.assertEqual(papers[0].cites, ())
        self.assertIn(Symptom.RAMP_LATE, papers[0].symptoms)
        self.assertIn(Region.COVARIATE_FUSION, papers[0].regions)

    def test_repeated_and_alias_records(self):
        record = {"paper_id": "a", "title": "A Method", "abstract": "Example text."}
        self.write(
            record,
            record,
            {**record, "paper_id": "alt", "title": "a method!"},
            {"paper_id": "b", "title": "B", "abstract": "Other", "cites": ["alt", "a", "missing"]},
        )
        papers, report = self.run_cli()
        self.assertEqual(len(papers), 2)
        self.assertEqual(len(report["duplicates"]), 2)
        self.assertEqual(papers[1].cites, ("a", "missing"))

    def test_conflicts_do_not_publish(self):
        row = {"paper_id": "a", "title": "One", "abstract": "Example", "arxiv_id": "2201.01001"}
        for conflict in [
            {**row, "abstract": "Another"},
            {**row, "paper_id": "b", "arxiv_id": "2201.01001v2", "title": "New title"},
            {**row, "paper_id": "c", "arxiv_id": "2201.01002"},
        ]:
            self.write(row, conflict)
            with self.assertRaisesRegex(ValueError, "conflicting records"):
                self.run_cli()
            self.assertFalse(self.out.exists())

    def test_markdown_fallback_digest_and_noise(self):
        (self.data / "a.md").write_text(
            "---\ntitle: Long test\n---\n## Method\n"
            "Cross-attention integrates future covariates " + "and local features " * 600,
            encoding="utf-8",
        )
        self.write({"paper_id": "b", "title": "speaking clearly", "abstract": "Nothing relevant."})
        (a, b), info = self.run_cli()
        self.assertIn(Symptom.RAMP_LATE, a.symptoms)
        self.assertIn("Cross-attention", a.digest)
        self.assertEqual(len(a.digest.splitlines()), 3)
        self.assertTrue(DigestWriter().write(a, []).text.endswith(a.digest))
        self.assertFalse(info["papers"]["a"]["digest_clipped"])
        # "peak" in "speaking" should not trigger peak_bias.
        self.assertEqual(b.symptoms, ())
        self.assertEqual(b.regions, ())

    def test_preserve_curated_values_and_opt_in_replacement(self):
        self.write(
            {
                "paper_id": "a",
                "title": "Experiment",
                "abstract": "Capacity normalization.",
                "symptoms": ["mean_bias"],
                "regions": ["loss_head"],
                "digest": "已有人工摘要",
            }
        )
        (a,), _ = self.run_cli()
        self.assertEqual(a.digest, "已有人工摘要")
        self.assertEqual(a.symptoms, (Symptom.MEAN_BIAS,))
        self.assertEqual(a.regions, (Region.LOSS_HEAD,))
        (b,), _ = self.run_cli("--replace-tags", "--replace-digest")
        self.assertEqual(b.symptoms, (Symptom.STEADY_SKY_LEVEL,))
        self.assertIn("待复核", b.digest)

    def test_config_validation_and_custom_terms(self):
        self.write({"paper_id": "a", "title": "示例", "abstract": "损失漂移"})
        for bad in [{"extraterms": {}}, {"extra_terms": {"new_tag": ["unknown"]}}, {"max_tags": False}]:
            self.config.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                self.run_cli("--config", str(self.config))
        self.config.write_text(json.dumps({"extra_terms": {"overfitting": ["损失漂移"]}}))
        (p,), _ = self.run_cli("--config", str(self.config))
        self.assertEqual(p.symptoms, (Symptom.OVERFITTING,))

    def test_invalid_input_and_no_selection(self):
        self.write({"paper_id": "a", "title": "A", "abstract": "Only text."})
        for args in [
            ("--out", str(self.src)),
            ("--report", str(self.out)),
            ("--ids", "missing"),
            ("--min-year", "2020"),
            ("--min-year", "2023", "--max-year", "2021"),
        ]:
            with self.assertRaises(ValueError):
                self.run_cli(*args)
            self.assertFalse(self.out.exists())
        self.src.write_text('{"paper_id": "no-title"}\n')
        with self.assertRaisesRegex(ValueError, "papers.jsonl:1"):
            self.run_cli()


if __name__ == "__main__":
    unittest.main()
