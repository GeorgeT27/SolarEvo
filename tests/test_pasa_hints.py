"""The offline PaSa knowledge base inside episodes: chosen by the factory, injected through ResearchContext,
credited after the episode, stripped from the SFT data, and reached from the command line."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, List, Optional, Sequence

from runtime_fixtures import act, finish, patch, verify
from test_autoresearch import Episode, with_regime
from test_cli import CliCase
from test_paper_kb import CORPUS, write_jsonl

from solarevo.autoresearch.regions import Symptom
from solarevo.episode import ConfigError, EpisodeConfig
from solarevo.paper_rag import CardError, OutcomeLedger, PaperHints, PaSaHints, PaSaOptions, PaperKB, build_kb, load_hint_source
from solarevo.runtime.external_hints import ExternalHints
from solarevo.runtime.sft_export import convert_trace_file
from solarevo.runtime.trace_logger import TraceLogger

CARD = "---\ntitle: \"Cross attention for known future weather\"\nsymptoms: [ramp_late]\n---\nAttend to future irradiance.\n"
RAMP = {"exp_0": {"summary": with_regime("cloudy_ramp", ramp_lag_steps=3, shift_share_pct=40)}}


def make_kb(root: Path) -> Path:
    out = root / "pv_paper_kb"
    build_kb([write_jsonl(root / "papers.jsonl", CORPUS)], out)
    return out


class TestFactory(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_the_directory_decides(self) -> None:
        kb = make_kb(self.root)
        source = load_hint_source(kb)
        self.addCleanup(source.kb.close)
        self.assertIsInstance(source, PaSaHints)
        cards = self.root / "cards"
        cards.mkdir()
        (cards / "cross.md").write_text(CARD, encoding="utf-8")
        self.assertIsInstance(load_hint_source(cards), PaperHints)
        with self.assertRaisesRegex(CardError, "No cards"):
            load_hint_source(self.root / "empty_or_absent")
        (kb / "papers.sqlite").write_bytes(b"garbage, not a database")
        with self.assertRaises(CardError):
            load_hint_source(kb)

    def test_episode_config(self) -> None:
        kb = str(make_kb(self.root))
        source = EpisodeConfig(paper_kb=kb, paper_outcomes="write", episode_id="e7").hint_source()
        self.addCleanup(source.kb.close)
        self.assertEqual((source.outcome_mode, source.episode_id, source.split_group), ("write", "e7", "held_in"))
        for split in ("dev", "ood"):  # evaluation stations neither write nor see outcomes
            source = EpisodeConfig(paper_kb=kb, paper_outcomes="write", split_group=split).hint_source()
            self.addCleanup(source.kb.close)
            self.assertEqual((source.outcome_mode, source.ledger), ("off", None))
        self.assertEqual(EpisodeConfig(paper_kb=kb).paper_cards(), [])
        self.assertIsNone(EpisodeConfig().hint_source())
        with self.assertRaisesRegex(ConfigError, "paper_kb: No cards"):
            EpisodeConfig(paper_kb=str(self.root)).hint_source()


class TwoArgumentSource:
    """A source of the original protocol: passing context= to it would fail."""

    def __init__(self) -> None:
        self.calls: List[str] = []

    def reset(self) -> None:
        pass

    def request(self, trigger: str, symptoms: Sequence[Symptom]) -> Optional[ExternalHints]:
        self.calls.append(trigger)
        return ExternalHints("A plain note.", {"source": "test", "items": []})


class PaSaEpisode(Episode):
    def setUp(self) -> None:
        super().setUp()
        self.kb_dir = make_kb(self.root)

    def pasa(self, outcomes: str = "off", split_group: str = "held_in", **options: Any) -> PaSaHints:
        kb = PaperKB(self.kb_dir)
        self.addCleanup(kb.close)
        return PaSaHints(kb, PaSaOptions(**options), outcomes=outcomes, episode_id="e", split_group=split_group)

    def ledger(self) -> OutcomeLedger:
        return OutcomeLedger(self.kb_dir / "paper_outcomes.jsonl")


class TestInEpisode(PaSaEpisode):
    def test_hints_reach_the_prompt_and_the_trace(self) -> None:
        self.start(hints=self.pasa(), diagnoses=RAMP)
        self.assertIn("# Exogenous Variable Transformer", self.prompt())
        self.assertIn("<external_hints>", self.prompt())
        self.trial(0.03)
        self.env.step(act(finish("exp_1")))
        meta = self.env.episode_record()["segments"][0]["external_hints_meta"]
        self.assertEqual((meta["source"], meta["trigger"], meta["symptoms"]), ("pasa", "start", ["ramp_late"]))
        self.assertEqual(meta["items"][0]["id"], "exo_base")
        self.assertEqual(len(meta["items"]), 2)

    def test_context_goes_only_to_sources_that_ask_for_it(self) -> None:
        calls: List[Any] = []

        def rewriter(symptoms: Any, trigger: str, shown: Any, context: Any) -> List[str]:
            calls.append((trigger, list(shown), context))
            return []

        self.start(hints=self.pasa(query_rewriter=rewriter), diagnoses=RAMP)
        self.trial(0.03)
        self.trial(0.031, clear=6.0, ramp=10.0)  # a structural conflict asks again
        self.assertEqual([call[0] for call in calls], ["start", "structural_conflict"])
        self.assertEqual(calls[0][2]["trials"], [])
        trigger, shown, context = calls[1]
        self.assertEqual(len(shown), 2)
        self.assertEqual([row["exp_id"] for row in context["trials"]], ["exp_1", "exp_2"])
        self.assertEqual(context["trials"][0]["hypothesis"], "Add ramp gating for cloudy segments.")
        self.assertEqual(context["current_exp_id"], "exp_2")

        plain = TwoArgumentSource()
        self.start(hints=plain, diagnoses=RAMP)
        self.assertEqual(plain.calls, ["start"])
        self.assertIn("A plain note.", self.prompt())

    def test_settle_credits_the_shown_papers(self) -> None:
        self.start(hints=self.pasa(outcomes="write"), diagnoses=RAMP)
        self.trial(0.03)  # +0.030, split between the two papers shown
        self.trial(0.031)  # +0.001, within the noise
        self.assertEqual(self.env._context_provider.settle(self.ctx, self.env.segments), 4)
        outcomes = self.ledger().read()
        self.assertEqual([(o.paper_id, o.delta_gain, o.exp_id) for o in outcomes][::2], [("exo_base", 0.015, "exp_1"), ("exo_base", 0.0, "exp_2")])
        first = outcomes[0]
        self.assertEqual((first.symptoms, first.split_group, first.episode_id, first.region), (("ramp_late",), "held_in", "e", "loss_head"))
        self.assertEqual(first.patch_summary, "Add ramp gating for cloudy segments.")
        self.assertEqual(outcomes[2].patch_summary, "")
        self.assertGreater(self.ledger().weight("exo_base", "ramp_late"), 1.0)

    def test_losses_count_and_failures_do_not(self) -> None:
        self.start(hints=self.pasa(outcomes="write"), diagnoses=RAMP)
        self.trial(-0.03)
        self.env._context_provider.settle(self.ctx, self.env.segments)
        self.assertLess(self.ledger().weight("exo_base"), 1.0)

    def test_nothing_is_written_unless_asked_and_on_the_training_split(self) -> None:
        for outcomes, split in (("read", "held_in"), ("write", "dev"), ("off", "held_in")):
            self.start(hints=self.pasa(outcomes=outcomes, split_group=split), diagnoses=RAMP)
            self.trial(0.03)
            self.assertEqual(self.env._context_provider.settle(self.ctx, self.env.segments), 0)
        self.assertFalse(self.ledger().path.exists())
        self.start(hints=TwoArgumentSource(), diagnoses=RAMP)  # a source without settle
        self.assertEqual(self.env._context_provider.settle(self.ctx, self.env.segments), 0)


class TestExperienceStripping(PaSaEpisode):
    def record(self, *reasonings: str) -> Path:
        self.start(hints=self.pasa(), diagnoses=RAMP)
        self.results.append((0.03, 5.0, 11.0))
        turns = [patch("class M6Model:\n    b = 1\n"), verify("l1"), verify("l2"), finish("exp_1")]
        for turn, reasoning in zip(turns, [*reasonings, *["The ramp is late by three steps."] * 4]):
            self.env.step({"role": "assistant", "content": None, "reasoning_content": reasoning, "tool_calls": [turn]})
        path = self.root / "trace.jsonl"
        path.unlink(missing_ok=True)
        TraceLogger(path).write(self.env.episode_record())
        return path

    def export(self, trace: Path, **options: Any) -> List[Any]:
        output = self.root / "sft.jsonl"
        convert_trace_file(trace, output, **options)
        return [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

    def test_digests_are_stripped(self) -> None:
        trace = self.record()
        self.assertIn("Exogenous Variable Transformer", trace.read_text(encoding="utf-8"))
        samples = self.export(trace)
        self.assertEqual(len(samples), 2)
        text = json.dumps(samples, ensure_ascii=False)
        self.assertNotRegex(text, r"Exogenous Variable Transformer|external_hints|2402\.00001|initialised at zero|ExoCrossAttention")
        self.assertIn("The ramp is late by three steps.", text)
        self.assertIn("initialised at zero", json.dumps(self.export(trace, strip_external_hints=False)))

    def test_samples_that_cite_a_retrieved_paper_are_dropped(self) -> None:
        trace = self.record("As in Exogenous Variable Transformer, attend to the covariates.")
        with self.assertLogs("solarevo.runtime.sft_export", "WARNING"):
            self.assertEqual(len(self.export(trace)), 1)
        trace = self.record("See arXiv 2402.00001.")
        with self.assertLogs("solarevo.runtime.sft_export", "WARNING"):
            self.assertEqual(len(self.export(trace)), 1)


class TestCommandLine(CliCase):
    def kb(self) -> str:
        return str(make_kb(self.root))

    def prompts(self) -> List[str]:
        return [message["content"] for message in self.records()[-1]["segments"][0]["messages"][:2]]

    def test_build_and_check(self) -> None:
        source = write_jsonl(self.root / "papers.jsonl", CORPUS)
        out = str(self.root / "kb_built")
        code, stdout, err = self.cli("build-paper-kb", str(source), "--out", out)
        self.assertEqual(code, 0, err)
        self.assertEqual((json.loads(stdout)["added"], json.loads(stdout)["edges"]), (len(CORPUS), 4))
        self.assertEqual(json.loads(self.cli("build-paper-kb", str(source), "--out", out)[1])["unchanged"], len(CORPUS))
        code, stdout, _ = self.cli("check-paper-kb", out)
        self.assertEqual(code, 0)
        self.assertRegex(stdout, r"papers 16 +edges 3 +dangling_edges 1")
        self.assertRegex(stdout, r"ramp_late +\d+ matching +1 tagged")
        self.assertRegex(stdout, r"no paper for:.*worse_than_hint")
        (self.root / "bad.jsonl").write_text('{"paper_id": "x"}\n', encoding="utf-8")
        code, _, err = self.cli("build-paper-kb", str(self.root / "bad.jsonl"), "--out", out)
        self.assertEqual(code, 2)
        self.assertIn("bad.jsonl:1: needs a title", err)

    def test_run_with_a_knowledge_base(self) -> None:
        code, _, err = self.run_cli("--enable-sensitivity-probe", "--paper-kb", self.kb())
        self.assertEqual(code, 0, err)
        meta = self.records()[0]["segments"][0]["external_hints_meta"]
        self.assertEqual(meta["source"], "pasa")
        title = meta["items"][0]["title"]
        self.assertIn(f"# {title}", self.prompts()[1])
        output = self.root / "sft.jsonl"
        self.assertEqual(self.cli("export-sft", str(self.trace), str(output))[0], 0)
        self.assertNotIn(title, output.read_text(encoding="utf-8"))
        self.assertFalse((Path(self.kb()) / "paper_outcomes.jsonl").exists())  # read is the default

    def test_outcomes_are_recorded_on_request_and_only_on_the_training_split(self) -> None:
        kb = self.kb()
        ledger = Path(kb) / "paper_outcomes.jsonl"
        self.assertEqual(self.run_cli("--enable-sensitivity-probe", "--paper-kb", kb, "--paper-outcomes", "write", "--split-group", "dev")[0], 0)
        self.assertFalse(ledger.exists())
        code, _, err = self.run_cli("--enable-sensitivity-probe", "--paper-kb", kb, "--paper-outcomes", "write")
        self.assertEqual(code, 0, err)
        records = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(records), 2)
        self.assertEqual({record["split_group"] for record in records}, {"held_in"})
        self.assertAlmostEqual(sum(record["delta_gain"] for record in records), 0.01)

    def test_bad_outcome_modes_are_usage_errors(self) -> None:
        code, _, err = self.run_cli(paper_outcomes="sometimes")
        self.assertEqual(code, 2)
        self.assertIn("paper_outcomes", err)


if __name__ == "__main__":
    unittest.main()
