"""Content and review checks use temporary copies, never the pilot records themselves."""

import io
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from solarevo.paper_rag import load_papers

from solarevo_kb.builder import build_database, check_database
from solarevo_kb.enrich import _draft
from solarevo_kb.files import by_id, dump_rows
from solarevo_kb.provenance import generate_reviews, require_curated_digests, validate_metadata
from solarevo_kb.release import package

ROOT = Path(__file__).resolve().parents[1]
PAPERS = ROOT / "data/seed10"
SOURCES = ROOT / "data/metadata/sources.jsonl"
CASES = ROOT / "evaluation/seed10.json"


class ReleaseReviewTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.papers = load_papers([PAPERS])
        self.meta = self.root / "metadata"
        self.out = self.root / "release"

    def test_generated_drafts_stay_in_staging(self):
        corpus = self.root / "drafts.jsonl"
        drafts = [replace(p, digest=_draft(p, {})) for p in self.papers]
        dump_rows(corpus, (p.to_mapping() for p in drafts))
        generate_reviews(drafts, SOURCES, self.meta)
        build_database(corpus, self.root / "kb")
        with self.assertRaisesRegex(ValueError, "草稿"):
            check_database(corpus, self.root / "kb", CASES, strict=True)
        for strict in (False, True):
            with self.subTest(strict=strict), self.assertRaisesRegex(ValueError, "草稿"):
                package(corpus, CASES, self.meta, "v0.2.0-rc1", self.out, strict=strict)
            self.assertFalse(self.out.exists())
        for line in [*drafts[0].digest.splitlines(), "机制｜待确认", "试验｜待填写", "检查｜未知", "TBD"]:
            with self.subTest(line=line), self.assertRaisesRegex(ValueError, "草稿"):
                require_curated_digests([replace(drafts[0], digest=line)])

    def test_placeholder_evidence(self):
        source = self.root / "sources.jsonl"
        for key, value in (("evidence", "待补充"), ("citation_evidence", "待核实"), ("evidence", " tbd ")):
            rows = by_id(SOURCES)
            rows["pv_post"][key] = value
            dump_rows(source, rows.values())
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                generate_reviews(self.papers, source, self.meta)
            self.assertFalse(self.meta.exists())

    def test_automatic_checks_and_legacy_records_are_not_approvals(self):
        generate_reviews(self.papers, SOURCES, self.meta)
        for metadata in (self.meta, SOURCES.parent):
            with self.subTest(metadata=metadata), self.assertRaisesRegex(ValueError, "人工复核"):
                package(PAPERS, CASES, metadata, "v0.2.0", self.out)
            self.assertFalse(self.out.exists())

    def test_malformed_prerelease_suffixes(self):
        for version in ("v1.0.0-.", "v1.0.0--", "v1.0.0-rc..1"):
            with self.subTest(version=version), self.assertRaisesRegex(ValueError, "版本格式"):
                package(PAPERS, CASES, SOURCES.parent, version, self.out)

    def test_approval_is_per_paper_and_bound_to_source(self):
        generate_reviews(self.papers, SOURCES, self.meta, prepare_approvals=True)
        path = self.meta / "reviews.jsonl"
        rows = by_id(path)
        for row in rows.values():
            self.assertEqual(row["status"], "automated_checks_only")
            self.assertEqual(row["human_review"]["status"], "pending")
            row["human_review"].update(
                status="approved", reviewer="test-fixture", reviewed_at="2026-01-01", notes="Unit test only"
            )
        decision = rows["pv_post"]["human_review"]
        for key, bad in (
            ("status", "pending"),
            ("reviewer", ""),
            ("reviewed_at", "invalid"),
            ("reviewed_at", "2999-12-31"),
            ("notes", "TODO"),
        ):
            original = decision[key]
            decision[key] = bad
            dump_rows(path, rows.values())
            with self.subTest(key=key), self.assertRaises(ValueError):
                package(PAPERS, CASES, self.meta, "v0.2.0", self.out)
            self.assertFalse(self.out.exists())
            decision[key] = original
        dump_rows(path, rows.values())
        with redirect_stdout(io.StringIO()):
            result = package(PAPERS, CASES, self.meta, "v0.2.0", self.out, strict=True)
        self.assertEqual(result["papers"], 10)
        changed = [replace(p, digest=p.digest + "。") if p.paper_id == "pv_post" else p for p in self.papers]
        regenerated = self.root / "changed"
        generate_reviews(changed, SOURCES, regenerated, prepare_approvals=True)
        new_rows = by_id(regenerated / "reviews.jsonl")
        new_rows["pv_post"]["human_review"] = decision
        dump_rows(regenerated / "reviews.jsonl", new_rows.values())
        with self.assertRaisesRegex(ValueError, "pv_post.*重新复核"):
            validate_metadata(changed, regenerated)
        sources = by_id(self.meta / "sources.jsonl")
        sources["pv_post"]["citation_evidence"] += " 更换引文定位。"
        dump_rows(self.meta / "sources.jsonl", sources.values())
        with self.assertRaisesRegex(ValueError, "pv_post.*重新复核"):
            validate_metadata(self.papers, self.meta, require_approval=True)
