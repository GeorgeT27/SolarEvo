"""Integration checks against the frozen inputs, with mutations confined to temporary copies."""

import io
import os
import sqlite3
import subprocess
import sys
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import solarevo

from solarevo_kb import ROOT, vectors
from solarevo_kb.builder import build_database, check_database, reader
from solarevo_kb.files import dump, load, sha256
from solarevo_kb.release import package, verify_package
from solarevo.paper_rag import load_papers

PAPERS = ROOT / "data/seed10"
META = ROOT / "data/metadata"
CASES = ROOT / "evaluation/seed10.json"
VERSION = "v0.1.0-test"
NAME = "SolarEvo-KB-" + VERSION


class PipelineTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.temp = Path(tmp.name)
        self.kb = self.temp / "kb"

    def make_package(self, out, **kwargs):
        with redirect_stdout(io.StringIO()):
            return package(PAPERS, CASES, META, VERSION, out, strict=True, **kwargs)

    def test_rebuilt_package_and_regression(self):
        out = self.temp / "release"
        self.make_package(out)
        info = verify_package(out / NAME, out / (NAME + ".zip"))
        self.assertEqual(info["papers"], 10)
        build_database(PAPERS, self.kb)
        with redirect_stdout(io.StringIO()):
            res = check_database(PAPERS, self.kb, CASES, strict=True)
        self.assertEqual(res, load(ROOT / "reports/v0.1.0/verification.json"))
        self.assertEqual(res["default"]["top2"]["ramp_late"], ["timexer", "dilate"])
        self.assertFalse((self.kb / "paper_outcomes.jsonl").exists())

    def test_fails_on_stale_index_and_edges(self):
        for i, query in enumerate(
            [
                "UPDATE papers_fts SET title='bad' WHERE paper_id='dilate'",
                "DELETE FROM citation_edges WHERE src='dlinear'",
                "UPDATE papers SET content_hash='wrong' WHERE paper_id='dilate'",
                "DELETE FROM digests WHERE paper_id='dilate'",
            ]
        ):
            with self.subTest(query=query):
                kb = self.temp / str(i)
                build_database(PAPERS, kb)
                with closing(sqlite3.connect(kb / "papers.sqlite")) as con, con:
                    con.execute(query)
                with self.assertRaises(ValueError):
                    check_database(PAPERS, kb)

    def test_preserves_existing_and_rejects_strict_without_cases(self):
        build_database(PAPERS, self.kb)
        before = sha256(self.kb / "papers.sqlite")
        with self.assertRaises(FileExistsError):
            build_database(ROOT / "data/papers", self.kb)
        with self.assertRaisesRegex(ValueError, "cases"):
            check_database(PAPERS, self.kb, strict=True)
        self.assertEqual(sha256(self.kb / "papers.sqlite"), before)

    def test_failed_build_does_not_publish(self):
        vec = self.temp / "vectors"
        vectors.generate(load_papers([PAPERS]), vec)
        with self.assertRaises(ValueError):
            build_database(ROOT / "data/papers", self.kb, vec)
        self.assertFalse(self.kb.exists())
        bad_cases = self.temp / "cases.json"
        dump(bad_cases, {"ramp_late": {"accept": ["unknown"]}})
        with self.assertRaises(ValueError):
            package(PAPERS, bad_cases, META, VERSION, self.temp / "failed")
        self.assertFalse((self.temp / "failed").exists())

    def test_package_is_deterministic_and_detects_tampering(self):
        target = self.temp / "one"
        one = self.make_package(target)
        two = self.make_package(self.temp / "two")
        self.assertEqual(one, two)
        archive = target / (NAME + ".zip")
        with ZipFile(archive, "a") as z:
            z.writestr("../outside", "should not be extracted")
        with self.assertRaisesRegex(ValueError, "ZIP"):
            verify_package(target / NAME, archive)
        self.assertFalse((self.temp / "outside").exists())
        (target / NAME / "README.txt").write_text("changed", encoding="utf8")
        with self.assertRaisesRegex(ValueError, "哈希"):
            verify_package(target / NAME)

    def test_private_metadata_is_not_published(self):
        cases = load(CASES)
        cases["ramp_late"]["notes"] = "/Users/example/trace.jsonl"
        dump(self.temp / "cases.json", cases)
        with self.assertRaisesRegex(ValueError, "本机路径"), redirect_stdout(io.StringIO()):
            package(PAPERS, self.temp / "cases.json", META, VERSION, self.temp / "candidate")
        self.assertFalse((self.temp / "candidate").exists())

    def test_package_runner_detects_missing_vectors(self):
        vec = self.temp / "vec"
        vectors.generate(load_papers([PAPERS]), vec)
        self.make_package(self.temp / "dist", vector_dir=vec)
        root = self.temp / "dist" / NAME
        env = {**os.environ, "PYTHONPATH": str(Path(solarevo.__file__).resolve().parents[1])}

        def verify():
            return subprocess.run(
                [sys.executable, root / "verify.py"], env=env, cwd=self.temp, capture_output=True, text=True
            )

        result = verify()
        self.assertEqual(result.returncode, 0, result.stderr)
        with reader(root / "kb") as src:
            self.assertEqual(src.kb.stats()["paper_vectors"], 10)
        for filename in (*vectors.FILES, vectors.MANIFEST):
            (root / "kb" / filename).rename(self.temp / filename)
        with self.assertRaisesRegex(ValueError, "向量"):
            check_database(PAPERS, root / "kb")
        self.assertNotEqual(verify().returncode, 0)

    def test_cli_query_external_cwd(self):
        build_database(PAPERS, self.kb)
        env = {**os.environ, "SOLAREVO_ROOT": str(Path(solarevo.__file__).resolve().parents[1])}
        env.pop("PYTHONPATH", None)
        result = subprocess.run(
            [
                sys.executable,
                ROOT / "scripts/kb.py",
                "query",
                "--kb",
                self.kb,
                "--symptom",
                "ramp_late",
            ],
            cwd=self.temp,
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(result.stdout.startswith("timexer, dilate"))
