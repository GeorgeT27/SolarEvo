"""Exercise ingestion from generated local fixtures. No external files or requests."""

import argparse
import hashlib
import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from email.message import Message
from pathlib import Path
from unittest.mock import patch

from solarevo_kb import ingest
from solarevo_kb.parser import parse_document


class IngestTest(unittest.TestCase):
    def setUp(self):
        space = tempfile.TemporaryDirectory()
        self.addCleanup(space.cleanup)
        self.root = Path(space.name)
        self.manifest = self.root / "inputs.jsonl"
        self.cache = self.root / "cache"
        self.out = self.root / "staged" / "papers.jsonl"
        self.index = self.cache / "index.jsonl"

    def entries(self, *rows):
        self.manifest.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")

    def run_offline(self):
        ingest.collect(self.manifest, self.cache)
        return ingest.parse(self.cache, self.out)

    def test_catalog_roundtrip(self):
        from solarevo.paper_rag import load_papers

        root = Path(__file__).resolve().parents[1]
        sources = ingest.collect(root / "configs" / "catalog.jsonl", self.cache)
        self.assertEqual(len(sources), 3)
        ingest.parse(self.cache, self.out)
        expected = {p.paper_id: p for p in load_papers([root / "data" / "papers"])}
        self.assertEqual(len(expected), 30)
        self.assertEqual({p.paper_id: p for p in load_papers([self.out])}, expected)

    def test_manifest_to_standard_papers(self):
        from solarevo.paper_rag import load_papers

        md = self.root / "paper.md"
        md.write_text(
            "---\ntitle: Paper one\nsymptoms: [ramp_late]\n---\n"
            "## 摘要\nA useful example.\n## Method\nA fusion layer.\n"
            "```python\ndef untouched():\n    raise RuntimeError()\n```\n",
            encoding="utf8",
        )
        html = self.root / "two.html"
        html.write_text(
            "<title>Web</title><h1>Title: Paper two</h1><script>ignored</script>"
            "<p>Abstract: example &amp; finding</p><h2>2. Methods</h2><p>Mean prediction.</p>"
            "<h2>3. Results</h2><p>Observed error.</p><footer>ignored</footer>"
            "<h2>References</h2><p>ignored</p>",
            encoding="utf8",
        )
        sha = hashlib.sha256(md.read_bytes()).hexdigest()
        one = {"path": md.name, "paper_id": "one", "sha256": sha}
        self.entries(one, one, {"path": html.name, "paper_id": "two"})
        ap = argparse.ArgumentParser()
        ingest.register(ap.add_subparsers())
        for args in (["collect", "--manifest", str(self.manifest)], ["parse", "--out", str(self.out)]):
            opts = ap.parse_args(args + ["--cache", str(self.cache)])
            opts.handler(opts)
        first, second = load_papers([self.out])
        self.assertEqual(first.code_snippets[0].name, "untouched")
        self.assertEqual(first.abstract, "A useful example.")
        self.assertEqual(second.title, "Paper two")
        self.assertEqual(second.abstract, "example & finding")
        self.assertEqual(second.method_text, "Mean prediction.")
        self.assertEqual(second.experiments_text, "Observed error.")
        self.assertNotIn("ignored", self.out.read_text())
        self.assertEqual(len(list((self.cache / "objects").iterdir())), 2)
        self.assertEqual(json.loads((self.cache / "parsed.jsonl").read_text().splitlines()[0])["sha256"], sha)
        previous = self.out.read_bytes()
        md.unlink()
        html.unlink()
        ingest.parse(self.cache, self.out)
        self.assertEqual(self.out.read_bytes(), previous)

    def test_plaintext_and_markdown(self):
        text = "标题\n摘要：利用气象预报。\n1. 引言\n不纳入\n2 方法\n融合温度。\n3 实验结果\n待评估。\n参考文献\n不纳入"
        (paper,) = parse_document(text.encode(), "txt", {"paper_id": "zh", "title": "标题"})
        self.assertEqual(
            (paper.abstract, paper.method_text, paper.experiments_text),
            ("利用气象预报。", "融合温度。", "待评估。"),
        )
        (paper,) = parse_document(b"# Example\n## Method\nForecasting.", "md", {"paper_id": "ex"})
        self.assertEqual(paper.title, "Example")
        self.assertEqual(paper.method_text, "Forecasting.")

    def test_multiple_records_and_inline(self):
        a = {"paper_id": "a", "title": "first", "abstract": "A"}
        b = {"paper_id": "b", "title": "second", "method_text": "B"}
        (self.root / "batch.jsonl").write_text(json.dumps(a) + "\n" + json.dumps(b))
        self.entries({"path": "batch.jsonl"})
        self.assertEqual([p["paper_id"] for p in self.run_offline()], ["a", "b"])
        self.entries(a, b)
        self.assertEqual([p["paper_id"] for p in self.run_offline()], ["a", "b"])
        self.entries({"path": "batch.jsonl"}, a)
        with self.assertRaisesRegex(ValueError, "重复的 paper_id"):
            self.run_offline()

    def test_hash_corruption_and_atomic_output(self):
        self.entries({"paper_id": "orig", "title": "original", "abstract": "saved"})
        self.run_offline()
        old_index = self.index.read_bytes()
        old_papers = self.out.read_bytes()
        raw = self.root / "src.txt"
        raw.write_text("material")
        self.entries({"path": raw.name, "sha256": "0" * 64})
        with self.assertRaisesRegex(ValueError, "sha256"):
            ingest.collect(self.manifest, self.cache)
        self.assertEqual(self.index.read_bytes(), old_index)
        (obj,) = (self.cache / "objects").iterdir()
        obj.write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "sha256"):
            ingest.parse(self.cache, self.out)
        self.assertEqual(self.out.read_bytes(), old_papers)
        with self.assertRaisesRegex(ValueError, "缓存目录之外"):
            ingest.parse(self.cache, self.index)

    def test_duplicate_hash_conflict(self):
        (self.root / "a.txt").write_text("sample")
        (self.root / "b.txt").write_text("sample")
        self.entries({"path": "a.txt", "paper_id": "a"}, {"path": "b.txt", "paper_id": "b"})
        with self.assertRaisesRegex(ValueError, "相同内容"):
            self.run_offline()

    def test_bad_input_rejected(self):
        self.manifest.write_text("not-json\n")
        with self.assertRaisesRegex(ValueError, "第 1 行"):
            self.run_offline()
        self.entries({"paper_id": "a", "title": "T", "abstract": "A", "extra": "bad"})
        with self.assertRaisesRegex(ValueError, "unknown keys"):
            self.run_offline()

    @patch("solarevo_kb.ingest.build_opener")
    @patch("solarevo_kb.ingest.socket.getaddrinfo", return_value=[(None, None, None, None, ("8.8.8.8", 443))])
    def test_disabled_by_default_and_online_replay(self, dns, opener):
        raw = b"<h1>Web title</h1><p>Abstract: Example.</p>"
        self.entries({"paper_id": "two", "url": "https://example.org/item"})
        with self.assertRaisesRegex(ValueError, "离线模式"):
            ingest.collect(self.manifest, self.cache)
        dns.assert_not_called()
        opener.assert_not_called()
        response = io.BytesIO(raw)
        response.headers = Message()
        response.headers["Content-Type"] = "text/html"
        opener.return_value.open.return_value = response
        ingest.collect(self.manifest, self.cache, online=True)
        (paper,) = self.run_offline()
        self.assertEqual(paper["abstract"], "Example.")
        self.assertEqual(paper["title"], "Web title")
        opener.return_value.open.assert_called_once()
        dns.assert_called_once()

    @patch("solarevo_kb.ingest._download", return_value=(b"%PDF-1.4\n", "application/pdf"))
    def test_arxiv_and_refresh(self, download):
        self.entries({"arxiv_id": "2402.19072v1", "paper_id": "paper", "title": "Test"})
        ingest.collect(self.manifest, self.cache, online=True)
        download.assert_called_once_with("https://arxiv.org/pdf/2402.19072v1")
        self.assertEqual(json.loads(self.index.read_text())["format"], "pdf")
        ingest.collect(self.manifest, self.cache, online=True, refresh=True)
        self.assertEqual(download.call_count, 2)
        with self.assertRaisesRegex(ValueError, "online"):
            ingest.collect(self.manifest, self.cache, refresh=True)

    @patch("solarevo_kb.ingest._download", return_value=(b"%PDF-1.4\n", "application/pdf"))
    def test_arxiv_candidate_inline_or_pdf(self, download):
        source = "https://arxiv.org/abs/2402.19072v2"
        candidate = dict(arxiv_id="2402.19072v2", title="Test", abstract="Summary", source_url=source)
        self.entries(candidate)
        (inline,) = ingest.collect(self.manifest, self.cache, online=True)
        self.assertEqual(inline["format"], "json")
        (paper,) = ingest.parse(self.cache, self.out)
        self.assertEqual(paper["paper_id"], "arxiv_2402.19072")
        self.assertNotIn("warning", json.loads((self.cache / "parsed.jsonl").read_text()))
        with self.assertRaisesRegex(ValueError, "离线模式"):
            ingest.collect(self.manifest, self.cache, arxiv_pdf=True)
        download.assert_not_called()

        ap = argparse.ArgumentParser()
        ingest.register(ap.add_subparsers())
        args = ap.parse_args(
            [
                "collect",
                "--manifest",
                str(self.manifest),
                "--cache",
                str(self.cache),
                "--arxiv-pdf",
                "--online",
            ]
        )
        args.handler(args)
        (pdf,) = ingest.collect(self.manifest, self.cache, arxiv_pdf=True)
        download.assert_called_once_with("https://arxiv.org/pdf/2402.19072v2")
        self.assertEqual((pdf["format"], pdf["source_url"]), ("pdf", source))
        self.assertEqual(pdf["fields"]["paper_id"], paper["paper_id"])
        self.assertEqual(pdf["fields"]["arxiv_id"], candidate["arxiv_id"])
        with patch("solarevo_kb.parser._pdf_text", return_value=("Abstract: Other\nMethod\nFusion.", "")):
            (record,) = ingest.parse(self.cache, self.out)
        self.assertEqual((record["abstract"], record["method_text"]), ("Summary", "Fusion."))
        self.assertNotIn("warning", json.loads((self.cache / "parsed.jsonl").read_text()))

        self.entries({**candidate, "paper_id": "custom"})
        (pdf,) = ingest.collect(self.manifest, self.cache, arxiv_pdf=True)
        self.assertEqual(pdf["fields"]["paper_id"], "custom")
        self.entries({"arxiv_id": "cs/9201001v3"})
        (bare,) = ingest.collect(self.manifest, self.cache, online=True)
        self.assertEqual(bare["fields"]["paper_id"], "arxiv_cs_9201001")

    @patch("solarevo_kb.ingest._download", return_value=(b"<html>error</html>", "text/html"))
    def test_arxiv_pdf_rejects_conflicts_and_download_errors(self, download):
        candidate = dict(arxiv_id="2402.19072v2", title="Test", abstract="Summary")
        for extra in (
            {"path": "local.pdf"},
            {"url": "https://example.org"},
            {"format": "html"},
            {"method_text": "M"},
            {"experiments": "E"},
            {"arxiv_id": "invalid"},
            {"arxiv_id": None},
        ):
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, "arxiv"):
                self.entries({**candidate, **extra})
                ingest.collect(self.manifest, self.cache, arxiv_pdf=True, online=True)
        download.assert_not_called()
        self.entries(candidate)
        ingest.collect(self.manifest, self.cache)
        previous = self.index.read_bytes()
        with self.assertRaisesRegex(ValueError, "PDF"):
            ingest.collect(self.manifest, self.cache, arxiv_pdf=True, online=True)
        self.assertEqual(previous, self.index.read_bytes())

    def test_incomplete_full_text_warns_without_changing_paper(self):
        for fmt, content in (("html", b"<h2>Abstract</h2>Sample text."), ("pdf", b"%PDF-1.4\n")):
            (self.root / f"test.{fmt}").write_bytes(content)
            self.entries({"path": f"test.{fmt}", "paper_id": "test", "title": "Test"})
            ingest.collect(self.manifest, self.cache)
            with (
                patch("solarevo_kb.parser._pdf_text", return_value=("Abstract: Summary", "")),
                redirect_stdout(io.StringIO()) as messages,
            ):
                ingest._parse_cmd(argparse.Namespace(cache=self.cache, out=self.out))
            self.assertIn("未解析出方法正文", messages.getvalue())
            self.assertNotIn("warning", json.loads(self.out.read_text()))
            source = json.loads((self.cache / "parsed.jsonl").read_text())
            self.assertEqual(source["warning"], "missing_method_text")

    def test_reject_non_public_hosts(self):
        for url in ["file:///tmp/input", "http://example.com", "https://user:pass@host/"]:
            with self.assertRaises(ValueError):
                ingest._url(url)
        with (
            patch(
                "solarevo_kb.ingest.socket.getaddrinfo",
                return_value=[(None, None, None, None, ("127.0.0.1", 443))],
            ),
            self.assertRaisesRegex(ValueError, "公网"),
        ):
            ingest._PublicRedirect().redirect_request(None, None, 302, "", {}, "https://localhost/p")

    @unittest.skipUnless(importlib.util.find_spec("pypdf"), "install pypdf to test PDF text")
    def test_read_pdf_and_reject_scan(self):
        from pypdf import PdfWriter
        from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

        writer = PdfWriter()
        page = writer.add_blank_page(width=612, height=792)
        blank = io.BytesIO()
        writer.write(blank)
        fields = {"title": "Test", "paper_id": "pdf_test"}
        with self.assertRaisesRegex(ValueError, "OCR"):
            parse_document(blank.getvalue(), "pdf", fields)
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
        )
        data = DecodedStreamObject()
        data.set_data(
            b"BT /F1 12 Tf 40 700 Td (Abstract: Summary text.) Tj "
            b"0 -24 Td (Method) Tj 0 -24 Td (Simple baseline.) Tj ET"
        )
        page[NameObject("/Contents")] = data
        writer.write(self.root / "article.pdf")
        self.entries({"path": "article.pdf", **fields})
        (record,) = self.run_offline()
        self.assertEqual(record["abstract"], "Summary text.")
        self.assertEqual(record["method_text"], "Simple baseline.")


if __name__ == "__main__":
    unittest.main()
