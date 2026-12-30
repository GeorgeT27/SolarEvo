"""Domain rules and ingestion round trips. Network calls use in-memory fixtures."""

import argparse
import io
import json
import os
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

from solarevo_kb import ROOT, discovery, ingest
from solarevo_kb.files import by_id, load


class DomainFilter(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.out = self.base / "results"
        self.config = ROOT / "configs/discovery.yaml"
        self.rules = discovery.read_domains(self.config)
        self.parser = argparse.ArgumentParser()
        discovery.register(self.parser.add_subparsers())

    def execute(self, *options):
        args = self.parser.parse_args(["discover", "--out", str(self.out), *options])
        with redirect_stdout(io.StringIO()):
            self.assertEqual(args.handler(args), 0)
        return load(self.out / "report.json")

    def test_relevance(self):
        cases = [
            ("Time-Series Analysis", "", ["time_series"]),
            ("多变量时间序列建模", "", ["time_series"]),
            ("太阳辐照度的短期预报", "", ["photovoltaic"]),
            ("Neural networks", "Hyper-parameter tuning", ["deep_learning_tuning"]),
            ("深度学习模型自动调参", "", ["deep_learning_tuning"]),
            ("PV power forecasting", "LSTM hyperparameter search", ["photovoltaic", "deep_learning_tuning"]),
            ("光伏发电功率预测", "基于时间序列的神经网络超参数优化", list(self.rules)),
            ("PV cell materials", "Higher photovoltaic conversion efficiency", []),
            ("Optimization of neural networks", "Dropout for generalization", []),
            ("Hyperparameter search", "Tuning a random forest", []),
            ("Time", "Series and predictions", []),
            ("CPU utilization", "Prediction with HPO and CNNsfoo", []),
        ]
        for title, abstract, expected in cases:
            with self.subTest(title=title):
                self.assertEqual(list(discovery.match_domains(title, abstract, self.rules)), expected)

    def test_configuration(self):
        path = self.base / "new.yaml"
        path.write_text("domains:\n  wind:\n    - [wind power, 风电]\n    - [forecast, 预测]\n")
        rules = discovery.read_domains(path)
        self.assertIn("wind", discovery.match_domains("风电功率预测", "", rules))
        with self.assertRaisesRegex(ValueError, "未知领域"):
            discovery.read_domains(path, ["unknown"])
        for bad in ["{}", "domains: {a: []}", "domains: {a: [text]}", "domains: {a: [[null]]}"]:
            path.write_text(bad)
            with self.assertRaises(ValueError):
                discovery.read_domains(path)

    @patch("solarevo_kb.discovery.urlopen", side_effect=AssertionError("unexpected network access"))
    def test_catalog_no_network(self, _):
        report = self.execute("--local", str(ROOT / "data/papers"))
        self.assertEqual(report["examined"], 30)
        self.assertEqual(report["selected"], 28)
        self.assertEqual(
            list(report["papers"]["peak_attention"]["domains"]), ["photovoltaic", "deep_learning_tuning"]
        )
        self.assertEqual(report["papers"]["dropout"]["status"], "outside_domains")
        self.assertEqual(report["papers"]["sparse_moe"]["status"], "outside_domains")
        self.assertEqual(len(by_id(self.out / "manifest.jsonl")), 28)

    def test_specific_domain_and_existing_directory(self):
        args = ["--local", str(ROOT / "data/papers"), "--domains", "deep_learning_tuning"]
        self.assertEqual(self.execute(*args)["counts"], {"deep_learning_tuning": 1})
        self.assertEqual(list(by_id(self.out / "manifest.jsonl")), ["peak_attention"])
        with self.assertRaises(FileExistsError):
            self.execute(*args)

    @patch.dict(os.environ, {"OPENALEX_API_KEY": "dummy-test-key"})
    @patch("solarevo_kb.discovery.urlopen")
    def test_online_query_and_manifest(self, fetch):
        def work(key, title, **more):
            return {
                "id": f"https://openalex.org/{key}",
                "doi": f"https://doi.org/10.0000/{key}",
                "title": title,
                "publication_year": 2024,
                "cited_by_count": 5,
                "abstract_inverted_index": {"tuning": [1], "Hyperparameter": [0]},
                **more,
            }

        articles = [
            work("W1", "LSTM for PV power forecasting"),
            work("W2", "Unrelated model"),
            work("W3", "Neural network", is_retracted=True),
            work("W4", "Neural network", doi=None),
            work("W5", "Solar forecasting", abstract_inverted_index=None),
            work("W6", "PV power forecasting", cited_by_count=52),
        ]
        fetch.side_effect = [io.BytesIO(json.dumps({"results": articles}).encode()) for _ in range(2)]
        report = self.execute("--online", "--domains", "photovoltaic", "deep_learning_tuning")
        self.assertEqual(fetch.call_count, 2)
        req = fetch.call_args.args[0]
        params = parse_qs(urlsplit(req.full_url).query)
        self.assertIn(" AND ", params["search.title_and_abstract"][0])
        self.assertIn('"LSTM"', params["search.title_and_abstract"][0])
        self.assertEqual(params["sort"], ["cited_by_count:desc"])
        self.assertNotIn("dummy-test-key", req.full_url + json.dumps(report))
        self.assertEqual(report["papers"]["openalex_W5"]["status"], "missing_text")
        self.assertEqual(report["counts"], {"photovoltaic": 2, "deep_learning_tuning": 1})
        cache = self.base / "cache"
        ingest.collect(self.out / "manifest.jsonl", cache)
        rows = ingest.parse(cache, self.base / "papers.jsonl")
        self.assertEqual([r["paper_id"] for r in rows], ["openalex_W6", "openalex_W1"])
        self.assertEqual(rows[1]["abstract"], "Hyperparameter tuning")

    @patch("solarevo_kb.discovery.urlopen")
    def test_rate_limit_keeps_no_partial_result(self, fetch):
        fetch.side_effect = [
            io.BytesIO(b'{"results":[]}'),
            HTTPError("https://api.openalex.org/works", 429, "limit", {"Retry-After": "42"}, None),
        ]
        with self.assertRaisesRegex(ValueError, "429.*42"):
            self.execute("--online")
        self.assertFalse(self.out.exists())
        self.assertEqual(fetch.call_count, 2)
