"""Offline AST, provenance and trusted CPU example checks."""

import argparse
from contextlib import redirect_stdout
from dataclasses import replace
import hashlib
from importlib.util import find_spec
import inspect
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

from solarevo.paper_rag import CodeSnippet, Paper, load_papers
from solarevo_kb import snippets

ROOT = Path(__file__).resolve().parents[1]


def minimal(pid="demo"):
    return Paper(pid, "测试记录", method_text="用于验证提取和记录关联")


class CodeTools(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "model.py"
        self.manifest = self.root / "spec.json"
        self.out = self.root / "out"
        self.entry = {
            "paper_id": "demo",
            "root": ".",
            "path": "model.py",
            "symbol": "Scale.forward",
            "license": "LOCAL-ORIGINAL",
            "source_url": "local:model.py",
        }
        self.source.write_text(
            "raise RuntimeError('the collector may not run source!')\n"
            "class Scale:\n"
            "    @staticmethod\n"
            "    def forward(x):\n"
            "        label = '中文'\n"
            "        return external_scale(x)\n"
            "def other():\n"
            "    pass\n",
            encoding="utf8",
        )

    def extract(self, entries=None, papers=None):
        entries = [self.entry] if entries is None else entries
        self.manifest.write_text(json.dumps({"snippets": entries}))
        return snippets.extract(self.manifest, papers or [minimal()], self.out)

    def test_dotted_decorator_and_provenance(self):
        self.assertEqual(self.extract()["added"], 1)
        (paper,) = load_papers([self.out / "papers"])
        (snippet,) = paper.code_snippets
        self.assertTrue(snippet.code.startswith("@staticmethod\ndef forward(x):"))
        self.assertNotIn("def other", snippet.code)
        self.assertNotIn("raise RuntimeError", snippet.code)
        meta = json.loads((self.out / "metadata/snippets.jsonl").read_text(encoding="utf8"))
        self.assertEqual(meta["lines"], [3, 6])
        self.assertEqual(meta["sha256"], hashlib.sha256(snippet.code.encode()).hexdigest())
        self.assertEqual(meta["file_sha256"], hashlib.sha256(self.source.read_bytes()).hexdigest())
        self.assertEqual(meta["static_check"]["external_names"], ["external_scale"])
        self.assertEqual(meta["status"], "pending_review")
        with self.assertRaises(ValueError):
            self.extract()

    def test_whole_class_and_non_ascii_end(self):
        self.source.write_text("class Scale:\n    name = '中文'  # comment\n", encoding="utf8")
        self.extract([{**self.entry, "symbol": "Scale"}])
        (snippet,) = load_papers([self.out / "papers"])[0].code_snippets
        self.assertEqual(snippet.code, "class Scale:\n    name = '中文'")

    def test_invalid_batch_is_not_published(self):
        for update in (
            {"symbol": "missing"},
            {"path": "../model.py"},
            {"paper_id": "missing"},
            {"commit": "HEAD"},
            {"sha256": "0" * 64},
            {"license": ""},
            {"typo": 1},
            {},
        ):
            with self.subTest(update=update), self.assertRaises(ValueError):
                self.extract([self.entry, {**self.entry, **update}])
            self.assertFalse(self.out.exists())
        conflict = replace(minimal(), code_snippets=(CodeSnippet("Scale.forward", "pass"),))
        with self.assertRaisesRegex(ValueError, "冲突"):
            self.extract(papers=[conflict])

    def test_ambiguous_and_invalid_sources(self):
        for bad in ["def f(:\n", "def f(): pass\ndef f(): pass\n"]:
            self.source.write_text(bad)
            with self.assertRaises(ValueError):
                self.extract([{**self.entry, "symbol": "f"}])

    @unittest.skipUnless(shutil.which("git"), "Git not available")
    def test_pinned_git_object_offline(self):
        repo = Path(os.environ.get("SOLAREVO_ROOT", ROOT.parent / "SolarEvo"))
        if not (repo / ".git").exists():
            self.skipTest("Optional integration requires a SolarEvo Git checkout")
        head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        entry = {
            **self.entry,
            "root": str(repo),
            "path": "solarevo/paper_rag/schema.py",
            "commit": head,
            "symbol": "CodeSnippet",
            "license": "UNREVIEWED",
        }
        self.extract([entry])
        (snippet,) = load_papers([self.out / "papers"])[0].code_snippets
        self.assertIn("class CodeSnippet:", snippet.code)
        meta = json.loads((self.out / "metadata/snippets.jsonl").read_text())
        self.assertEqual(meta["commit"], head)

    def test_static_audit_does_not_execute(self):
        marker = self.root / "executed"
        code = f"from pathlib import Path\nPath({str(marker)!r}).touch()"
        paper = replace(
            minimal(),
            code_snippets=(
                CodeSnippet("call", code),
                CodeSnippet("call", "pass"),
                CodeSnippet("bad", "return 1"),
            ),
        )
        report = snippets.audit([paper])
        self.assertEqual(report["errors"], 2)
        self.assertEqual(report["items"][0]["imports"], ["pathlib"])
        self.assertEqual(report["items"][2]["syntax"], "fail")
        self.assertFalse(marker.exists())

    def test_changed_example_rejected_before_torch(self):
        fn = snippets.EXAMPLES["issued_profile_residual"]
        marker = self.root / "do_not_execute"
        code = inspect.getsource(fn) + f"\nopen({str(marker)!r}, 'w')"
        paper = replace(minimal("issued_profile_residual"), code_snippets=(CodeSnippet(fn.__name__, code),))
        with self.assertRaisesRegex(ValueError, "issued_profile_features"):
            snippets.validate_examples([paper])
        self.assertFalse(marker.exists())

    def test_cli_extract_examples_and_repeat(self):
        command = argparse.ArgumentParser()
        snippets.register(command.add_subparsers())
        inputs = self.root / "papers.jsonl"
        inputs.write_text("".join(json.dumps(minimal(pid).to_mapping()) + "\n" for pid in snippets.EXAMPLES))
        args = command.parse_args(
            [
                "extract-code",
                "--manifest",
                str(ROOT / "configs/snippets.example.json"),
                "--papers",
                str(inputs),
                "--out",
                str(self.out),
            ]
        )
        with redirect_stdout(io.StringIO()):
            args.handler(args)
        extracted = load_papers([self.out / "papers"])
        self.assertEqual(len(extracted), 3)
        for p in extracted:
            self.assertEqual(
                p.code_snippets[0].code, inspect.getsource(snippets.EXAMPLES[p.paper_id]).strip()
            )
        second = snippets.extract(args.manifest, extracted, self.root / "second")
        self.assertEqual(second["added"], 0)
        report = self.root / "audit.json"
        args = command.parse_args(
            ["audit-code", "--papers", str(self.out / "papers"), "--report", str(report)]
        )
        with redirect_stdout(io.StringIO()):
            self.assertEqual(args.handler(args), 0)
        self.assertEqual(json.loads(report.read_text())["count"], 3)

    @unittest.skipUnless(find_spec("torch"), "Only dynamic checks require PyTorch")
    def test_trusted_examples_gradients(self):
        papers = [
            replace(minimal(pid), code_snippets=(CodeSnippet(fn.__name__, inspect.getsource(fn).strip()),))
            for pid, fn in snippets.EXAMPLES.items()
        ]
        result = snippets.validate_examples(papers)
        self.assertEqual(set(result["examples"]), set(snippets.EXAMPLES))
        for row in result["examples"].values():
            self.assertEqual(len(row["checks"]), 4)
            self.assertEqual(set(row["checks"].values()), {"pass"})


if __name__ == "__main__":
    unittest.main()
