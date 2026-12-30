"""Exercise public arXiv discovery and ingestion entirely with local Atom fixtures."""

import io
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

from solarevo_kb import cli, ingest
from solarevo_kb.files import by_id, load


def feed(*entries):
    header = '<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">'
    xml = header + "".join(entries) + "</feed>"
    return io.BytesIO(xml.encode())


def entry(identifier, title, abstract, extra=""):
    return f"""<entry>
        <id>http://arxiv.org/abs/{identifier}</id>
        <title>{title}</title><summary>{abstract}</summary>
        <published>2022-04-01T10:00:00Z</published>
        <updated>2023-04-01T10:00:00Z</updated>
        <author><name>Test Author</name></author>
        {extra}
    </entry>"""


CROSS = entry("2204.00001v2", "PV power forecasting", "We evaluate LSTM hyperparameter tuning.")


class ArxivDiscovery(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.out = self.root / "results"
        self.enterContext(patch("socket.getaddrinfo", side_effect=AssertionError("network disabled")))
        self.enterContext(patch.dict(os.environ, {"OPENALEX_API_KEY": "fake-key"}))
        self.fetch = self.enterContext(patch("solarevo_kb.arxiv.urlopen"))
        self.sleep = self.enterContext(patch("solarevo_kb.arxiv.time.sleep"))

    def execute(self, *domains):
        args = [
            "discover",
            "--online",
            "--provider",
            "arxiv",
            "--per-domain",
            "3",
            "--out",
            str(self.out),
            "--domains",
            *domains,
        ]
        self.stderr = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(self.stderr):
            return cli.main(args)

    def test_single_domain_versioned_metadata_and_ingestion(self):
        self.fetch.return_value = feed(
            entry(
                "cs/9201001v3",
                "Time-Series Prediction",
                "Example &amp; evaluation.",
                "<arxiv:doi>10.0000/test</arxiv:doi><arxiv:journal_ref>Sample 1, 2023</arxiv:journal_ref>",
            ),
            entry("2204.00002v1", "Extraneous result", "A different topic."),
        )
        self.assertEqual(self.execute("time_series"), 0, self.stderr.getvalue())
        self.fetch.assert_called_once()
        request = self.fetch.call_args.args[0]
        url = urlsplit(request.full_url)
        self.assertEqual((url.scheme, url.hostname, url.path), ("https", "export.arxiv.org", "/api/query"))
        params = parse_qs(url.query)
        self.assertEqual(params["max_results"], ["3"])
        self.assertIn("time series", params["search_query"][0].lower())
        self.assertNotIn("fake-key", request.full_url)
        self.assertFalse(request.has_header("Authorization"))
        report = load(self.out / "report.json")
        self.assertEqual(report["source"], "arXiv")
        self.assertEqual(report["counts"], {"time_series": 1})
        info = report["papers"]["arxiv_cs_9201001"]
        self.assertIsNone(info["cited_by_count"])
        self.assertEqual(info["doi"], "10.0000/test")
        self.assertEqual(info["journal_ref"], "Sample 1, 2023")
        manifest = by_id(self.out / "manifest.jsonl")
        self.assertFalse({"doi", "journal_ref"}.intersection(manifest["arxiv_cs_9201001"]))
        cache = self.root / "cache"
        sources = ingest.collect(self.out / "manifest.jsonl", cache)
        self.assertEqual(sources[0]["source_url"], "https://arxiv.org/abs/cs/9201001v3")
        (paper,) = ingest.parse(cache, self.root / "papers.jsonl")
        self.assertEqual(paper["arxiv_id"], "cs/9201001v3")
        self.assertEqual(paper["year"], 2022)
        self.assertEqual(paper["abstract"], "Example & evaluation.")

    def test_cross_domain_overlap_and_request_spacing(self):
        self.fetch.side_effect = [feed(CROSS), feed(CROSS)]
        self.assertEqual(self.execute("photovoltaic", "deep_learning_tuning"), 0, self.stderr.getvalue())
        self.assertEqual(self.fetch.call_count, 2)
        self.assertGreaterEqual(sum(c.args[0] for c in self.sleep.call_args_list), 2.9)
        report = load(self.out / "report.json")
        self.assertEqual(report["counts"], {"photovoltaic": 1, "deep_learning_tuning": 1})
        self.assertEqual(
            report["papers"]["arxiv_2204.00001"]["retrieved_by"],
            {"photovoltaic": 1, "deep_learning_tuning": 1},
        )
        self.assertEqual(list(by_id(self.out / "manifest.jsonl")), ["arxiv_2204.00001"])

    def test_withdrawn_records_only_appear_in_report(self):
        self.fetch.return_value = feed(
            entry(
                "2204.00002v1",
                "PV power forecasting",
                "Forecasts",
                "<arxiv:comment>Withdrawn by authors.</arxiv:comment>",
            ),
            entry("2204.00003v1", "PV power forecasting", "This paper has been withdrawn."),
            CROSS,
        )
        self.assertEqual(self.execute("photovoltaic"), 0, self.stderr.getvalue())
        report = load(self.out / "report.json")
        self.assertEqual(report["fetched"], {"photovoltaic": 3})
        for key in ("arxiv_2204.00002", "arxiv_2204.00003"):
            self.assertEqual(report["papers"][key]["status"], "withdrawal_notice")
        self.assertEqual(list(by_id(self.out / "manifest.jsonl")), ["arxiv_2204.00001"])

    def test_empty_feed_is_valid(self):
        self.fetch.return_value = feed()
        self.assertEqual(self.execute("time_series"), 0, self.stderr.getvalue())
        report = load(self.out / "report.json")
        self.assertEqual(report["selected"], 0)
        self.assertEqual(report["fetched"], {"time_series": 0})
        self.assertEqual((self.out / "manifest.jsonl").read_bytes(), b"")

    def test_rate_limit_stops_requests_and_keeps_no_partial_result(self):
        self.fetch.side_effect = [
            feed(CROSS),
            HTTPError("https://export.arxiv.org/api/query", 429, "limit", {"Retry-After": "42"}, None),
        ]
        self.assertEqual(self.execute("photovoltaic", "time_series", "deep_learning_tuning"), 1)
        self.assertRegex(self.stderr.getvalue(), r"arXiv.*429.*42")
        self.assertEqual(self.fetch.call_count, 2)
        self.assertFalse(self.out.exists())

    def test_provider_requires_online(self):
        with redirect_stderr(io.StringIO()) as stderr:
            result = cli.main(
                ["discover", "--local", str(self.root), "--provider", "arxiv", "--out", str(self.out)]
            )
        self.assertEqual(result, 1)
        self.assertIn("--provider", stderr.getvalue())
        self.fetch.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_invalid_response_never_publishes_partial_result(self):
        atom_error = """<entry>
          <id>http://arxiv.org/api/errors#incorrect_id_format_for_1234.56789X</id>
          <title>Error</title><summary>incorrect id format</summary>
        </entry>"""
        for error in [feed(atom_error), io.BytesIO(b"<feed>")]:
            with self.subTest(error=error):
                self.fetch.side_effect = [feed(CROSS), error]
                self.assertEqual(self.execute("photovoltaic", "deep_learning_tuning"), 1)
                self.assertFalse(self.out.exists())
