import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from scripts.catalog_sources import sources_for
from solarevo.paper_rag import load_papers

from solarevo_kb import ROOT
from solarevo_kb.files import by_id
from solarevo_kb.provenance import validate_metadata

CATALOG = ROOT / "data" / "catalog30-metadata"


class CatalogMigration(unittest.TestCase):
    def test_rebuild_from_another_directory(self):
        with tempfile.TemporaryDirectory() as work:
            result = subprocess.run(
                [sys.executable, "-I", str(ROOT / "scripts/catalog_sources.py"), "--out", "metadata"],
                cwd=work,
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertEqual(json.loads(result.stdout)["edges"], 55)
            for file in ("sources.jsonl", "reviews.jsonl"):
                self.assertEqual((CATALOG / file).read_bytes(), (Path(work) / "metadata" / file).read_bytes())

    def test_every_evidence_field_is_a_literal_local_excerpt(self):
        papers = load_papers([ROOT / "data" / "papers"])
        self.assertEqual(validate_metadata(papers, CATALOG)["reviews"], 30)
        rows = by_id(CATALOG / "sources.jsonl")
        for row in rows.values():
            fields = [("source_url", "source_note"), ("evidence", "evidence_note")]
            if row["cites"]:
                fields.append(("citation_evidence", "citation_note"))
            for key, ref in fields:
                path, line = row[ref].split("#L")
                note = (ROOT / path).read_text(encoding="utf8").splitlines()[int(line) - 1]
                self.assertIn(row[key], note)
        self.assertTrue(rows["timexer"]["citation_source"].endswith(".pdf"))
        self.assertTrue(rows["autoformer"]["citation_source"].endswith(".pdf"))

    def test_mismatched_order_or_missing_references_are_rejected(self):
        papers = load_papers([ROOT / "data/papers/forecasting.jsonl"])
        source = ROOT / "data/references/forecasting.md"
        first, *rest = papers
        self.assertGreater(len(first.cites), 1)
        for cites in (first.cites[::-1], first.cites[1:]):
            with self.assertRaisesRegex(ValueError, "引用与笔记不符"):
                sources_for([replace(first, cites=cites), *rest], source)
