"""Section boundaries for papers that name their architecture in a heading."""

import unittest
from unittest.mock import patch

from solarevo_kb.parser import parse_document


class MethodSectionTest(unittest.TestCase):
    def test_numbered_method_after_introduction(self):
        for heading in ("2. PatchTST Model Architecture", "III. Proposed Framework", "2.1 Forecast Model"):
            with self.subTest(heading=heading):
                text = (
                    f"Abstract\nBrief summary.\n1. Introduction\nBackground.\n{heading}\nUse patch embedding.\n"
                    "3. Experiments\nMAE.\nAcknowledgments\nThanks.\nReferences\n4. Other Model\nIgnored."
                )
                with patch("solarevo_kb.parser._pdf_text", return_value=(text, "Paper")):
                    (paper,) = parse_document(b"", "pdf", {"paper_id": "example"})
                self.assertEqual(paper.abstract, "Brief summary.")
                self.assertEqual(paper.method_text, "Use patch embedding.")
                self.assertEqual(paper.experiments_text, "MAE.")

    def test_html_heading_and_title(self):
        html = (
            b"<h1>PV Forecast Model</h1><h2>Abstract</h2><p>Brief summary.</p>"
            b"<h2>Introduction</h2><p>Background.</p><h2>2. Proposed PatchTST Architecture</h2>"
            b"<p>Use patch embedding.</p><h2>Results</h2><p>MAE.</p>"
        )
        (paper,) = parse_document(html, "html", {"paper_id": "example"})
        self.assertEqual(paper.title, "PV Forecast Model")
        self.assertEqual(paper.method_text, "Use patch embedding.")
        self.assertEqual(paper.experiments_text, "MAE.")

    def test_related_and_future_work_do_not_become_method_or_results(self):
        text = (
            b"3.2 Forecasting Models\nForecast with lags.\n4 Related work\nOther methods.\n"
            b"5 Experiments\nMAE.\n6 Future Work\nMore datasets.\n7 Conclusions"
        )
        (paper,) = parse_document(text, "txt", {"title": "Study", "paper_id": "case"})
        self.assertEqual(paper.method_text, "Forecast with lags.")
        self.assertEqual(paper.experiments_text, "MAE.")

    def test_markdown_and_prose(self):
        md = (
            b"# Forecast Model\n## Introduction\nTest the model\nin several regions.\n"
            b"2. The method was tested.\n[3] Published Model\n"
            b"## PatchTST Method\nUse patch embedding.\n## References\n## Prior Model\nIgnored."
        )
        (paper,) = parse_document(md, "md", {"paper_id": "example"})
        self.assertEqual(paper.title, "Forecast Model")
        self.assertEqual(paper.method_text, "Use patch embedding.")
