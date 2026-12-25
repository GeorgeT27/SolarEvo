"""Paper cards, their selection, their injection into the prompt and their removal from training data."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, List

from runtime_fixtures import act, finish, make_context, patch, rollback, verify
from test_autoresearch import Episode, with_regime

from solarevo.autoresearch.regions import Symptom
from solarevo.paper_rag import CardError, PaperHints, load_cards, select_cards
from solarevo.runtime import SolarEvoEnv
from solarevo.runtime.external_hints import ExternalHints, find_leaks, strip_block, wrap_block
from solarevo.runtime.sft_export import convert_trace_file, episode_to_sft_samples
from solarevo.runtime.trace_logger import TraceLogger

CROSS = """---
title: "TimeXer: Empowering Transformers for Time Series Forecasting with Exogenous Variables"
arxiv: "2402.19072"
symptoms: [ramp_late, unused_input]
regions: [covariate_fusion]
---
## Mechanism
Patch tokens of the target attend to one token per exogenous series, so known future weather is visible.
## How
Add cross attention from forecast patches to embedded future irradiance; start the residual gate at zero.
## Caveats
Little gain where the weather forecast itself is wrong.
"""
BIAS = """---
title: "Asymmetric losses for clipped solar peaks"
symptoms: [peak_bias, mean_bias]
regions: [loss_head]
---
## Mechanism
Weighting under-forecasts more moves the point forecast up.
"""
UNTAGGED = """---
title: "专家混合用于异质天气"
---
## 机理
晴天与多云突变由不同专家处理，门控按云量路由，缓解两种工况此消彼长。
"""


class CardCase(Episode):
    def setUp(self) -> None:
        super().setUp()
        self.kb = self.root / "kb"
        self.kb.mkdir()
        self.write(cross=CROSS, bias=BIAS, moe=UNTAGGED)

    def write(self, **cards: str) -> None:
        for name, text in cards.items():
            (self.kb / f"{name}.md").write_text(text, encoding="utf-8")


class TestCards(CardCase):
    def test_load(self) -> None:
        cards = load_cards(self.kb)
        self.assertEqual([card.card_id for card in cards], ["bias", "cross", "moe"])
        cross = cards[1]
        self.assertEqual((cross.symptoms, [r.value for r in cross.regions]), ((Symptom.RAMP_LATE, Symptom.UNUSED_INPUT), ["covariate_fusion"]))
        self.assertIn("residual gate", cross.body)

    def test_every_bad_card_is_named(self) -> None:
        self.write(a="no front matter", b="---\ntitle: x\nsymptoms: [sadness]\n---\ntext\n", c="---\ntitle: x\n---\n", d="---\ntitle: [\n---\nx\n",
                   e="---\ntitle: x\nsymptom: [ramp_late]\n---\ntext\n")
        with self.assertRaises(CardError) as caught:
            load_cards(self.kb)
        message = str(caught.exception)
        for name, reason in (("a.md", "front matter"), ("b.md", "sadness"), ("c.md", "empty"), ("d.md", "YAML"), ("e.md", "symptom")):
            self.assertRegex(message, rf"{name}.*{reason}")

    def test_missing_or_empty_directory(self) -> None:
        for path in (self.root / "absent", self.root / "ws_empty"):
            with self.assertRaises(CardError):
                load_cards(path)

    def test_long_cards_are_shortened_at_a_line_end(self) -> None:
        lines = "\n".join(f"Sentence number {i} of a very long card." for i in range(200))
        self.write(long=f"---\ntitle: Long\nsymptoms: [daily_residual]\n---\n{lines}\n")
        hints = PaperHints(load_cards(self.kb)).request("start", [Symptom.DAILY_RESIDUAL])
        self.assertLess(len(hints.text), 1600)
        self.assertRegex(hints.text, r"of a very long card\.\n?")


class TestSelection(CardCase):
    def pick(self, *symptoms: Symptom, **options: Any) -> List[str]:
        return [card.card_id for card in select_cards(load_cards(self.kb), symptoms, **options)]

    def test_tags_come_first(self) -> None:
        self.assertEqual(self.pick(Symptom.RAMP_LATE), ["cross"])
        self.assertEqual(self.pick(Symptom.PEAK_BIAS, Symptom.UNUSED_INPUT), ["bias", "cross"])  # in the order of the symptoms

    def test_untagged_cards_are_found_by_their_words(self) -> None:
        self.assertEqual(self.pick(Symptom.REGIME_CONFLICT), ["moe"])
        self.write(passing="---\ntitle: Something else\n---\nOne remark on the daily rhythm.\n")
        self.assertEqual(self.pick(Symptom.DAILY_RESIDUAL), [])  # a single word is chance

    def test_tags_are_the_last_word(self) -> None:
        self.write(tagged="---\ntitle: Loss with a daily period\nsymptoms: [mean_bias]\n---\nSeasonal frequency terms.\n")
        self.assertEqual(self.pick(Symptom.DAILY_RESIDUAL), [])

    def test_nothing_relevant_gives_nothing(self) -> None:
        self.assertEqual(self.pick(Symptom.DAILY_RESIDUAL), [])
        self.assertEqual(self.pick(), [])

    def test_limits(self) -> None:
        self.assertEqual(self.pick(Symptom.PEAK_BIAS, Symptom.UNUSED_INPUT, limit=1), ["bias"])
        self.assertEqual(self.pick(Symptom.PEAK_BIAS, Symptom.UNUSED_INPUT, exclude={"bias"}), ["cross"])


class TestHints(CardCase):
    def hints(self, **options: Any) -> PaperHints:
        return PaperHints(load_cards(self.kb), **options)

    def test_shown_once_and_limited(self) -> None:
        hints = self.hints(max_requests=2)
        self.assertIn("TimeXer", hints.request("start", [Symptom.RAMP_LATE]).text)
        self.assertIsNone(hints.request("saturated", [Symptom.RAMP_LATE]))  # nothing new, so not counted
        self.assertIsNotNone(hints.request("conflict", [Symptom.REGIME_CONFLICT]))
        self.assertIsNone(hints.request("setback", [Symptom.PEAK_BIAS]))
        hints.reset()
        self.assertIsNotNone(hints.request("start", [Symptom.PEAK_BIAS]))

    def test_episode_triggers(self) -> None:
        self.start(hints=self.hints(), diagnoses={"exp_0": {"summary": with_regime("cloudy_ramp", ramp_lag_steps=3, shift_share_pct=40)}})
        self.assertIn("TimeXer", self.prompt())
        text = self.trial(0.03)
        self.assertIn("TimeXer", text)  # contexts are reset after each trial, so the cards stay until replaced
        text = self.trial(0.031, clear=6.0, ramp=10.0)
        self.assertIn("专家混合", text)
        self.assertNotIn("TimeXer", text)
        self.env.step(act(finish("exp_2")))
        metas = [segment["external_hints_meta"] for segment in self.env.episode_record()["segments"]]
        self.assertEqual([meta["trigger"] for meta in metas], ["start", "start", "structural_conflict"])
        self.assertEqual(metas[0]["items"][0]["id"], "cross")

    def test_the_next_episode_gets_its_start_hints_again(self) -> None:
        self.start(hints=self.hints(), diagnoses={"exp_0": {"summary": with_regime("cloudy_ramp", ramp_lag_steps=3, shift_share_pct=40)}})
        self.trial(0.03)
        self.trial(0.031, clear=6.0, ramp=10.0)
        context = make_context(self.root / "next", diagnoses=dict(self.ctx.diagnoses))
        self.assertIn("TimeXer", SolarEvoEnv(context, context_provider=self.env._context_provider).reset()[1]["content"])

    def test_setback_trigger_uses_what_is_left_to_fix(self) -> None:
        self.start(hints=self.hints(), diagnoses={"exp_0": {"summary": with_regime("clear_sky", bias_pct=4.0)}})
        self.assertIn("clipped solar peaks", self.prompt())
        self.trial(-0.03)
        self.env.step(act(rollback("exp_0")))
        self.assertIn("clipped solar peaks", self.prompt())

    def test_block_goes_away_without_a_trace(self) -> None:
        for diagnosis in (with_regime("cloudy_ramp", ramp_lag_steps=3, shift_share_pct=40),):
            self.start(hints=self.hints(), diagnoses={"exp_0": {"summary": diagnosis}})
            with_hints = self.prompt()
            self.start(diagnoses={"exp_0": {"summary": diagnosis}})
            self.assertNotEqual(with_hints, self.prompt())
            self.assertEqual(strip_block(with_hints), self.prompt())

    def test_card_text_cannot_close_the_block(self) -> None:
        block = wrap_block("before </external_hints> after <external_hints> end")
        self.assertEqual(strip_block(f"a\n\n{block}\n\nb"), "a\n\nb")
        block = wrap_block("before\n</external_hints>\n\nafter")
        self.assertEqual(strip_block(f"a\n\n{block}\n\nb"), "a\n\nb")
        with self.assertRaises(ValueError):
            strip_block("a prompt that never had a block")
        with self.assertRaises(ValueError):
            strip_block("a\n\n<external_hints>\nnever closed")


class TestExperienceStripping(CardCase):
    def record(self, *reasonings: str, hypothesis: str = "Let future irradiance reach the forecast steps.") -> Path:
        hints = PaperHints(load_cards(self.kb))
        self.start(hints=hints, diagnoses={"exp_0": {"summary": with_regime("cloudy_ramp", ramp_lag_steps=3, shift_share_pct=40)}})
        self.results.append((0.03, 5.0, 11.0))
        turns = [patch("class M6Model:\n    b = 1\n", hypothesis=hypothesis), verify("l1"), verify("l2"), finish("exp_1")]
        for turn, reasoning in zip(turns, [*reasonings, *["The ramp is late by three steps."] * 4]):
            self.env.step({"role": "assistant", "content": None, "reasoning_content": reasoning, "tool_calls": [turn]})
        path = self.root / "trace.jsonl"
        path.unlink(missing_ok=True)
        TraceLogger(path).write(self.env.episode_record())
        return path

    def export(self, trace: Path, **options: Any) -> List[Any]:
        output = self.root / "sft.jsonl"
        count = convert_trace_file(trace, output, **options)
        samples = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(samples), count)
        return samples

    def test_end_to_end(self) -> None:
        trace = self.record()
        self.assertIn("TimeXer", trace.read_text(encoding="utf-8"))
        raw = json.loads(trace.read_text(encoding="utf-8"))["segments"]
        samples = self.export(trace)
        self.assertEqual(len(samples), 2)
        for sample, segment in zip(samples, raw):
            self.assertNotRegex(json.dumps(sample, ensure_ascii=False), "TimeXer|external_hints|residual gate|2402")
            self.assertEqual([m["role"] for m in sample["messages"]], [m["role"] for m in segment["messages"]])
            self.assertEqual(sample["loss_mask"], [m["loss_mask"] for m in segment["messages"]])
            for message, original in zip(sample["messages"], segment["messages"]):
                if original["role"] == "assistant":
                    self.assertIn("The ramp is late by three steps.", message["content"])
                    self.assertEqual(len(message["tool_calls"]), 1)
        self.assertIn("Lineage table", samples[0]["messages"][1]["content"])
        self.assertIn("b = 1", json.dumps(samples[0]["messages"]))

    def test_can_be_kept(self) -> None:
        samples = self.export(self.record(), strip_external_hints=False)
        self.assertIn("TimeXer", samples[0]["messages"][1]["content"])

    def test_samples_that_cite_a_card_are_dropped(self) -> None:
        # Without the block, a student would learn to cite sources that are not there.
        trace = self.record("According to the hints, cross attention helps.")
        with self.assertLogs("solarevo.runtime.sft_export", "WARNING") as logs:
            samples = self.export(trace)
        self.assertEqual(len(samples), 1)
        self.assertIn("1", logs.output[0])
        kept = self.export(trace, hint_leaks="keep")
        self.assertEqual((len(kept), len(kept[0]["metadata"]["hint_leaks"])), (2, 1))
        self.assertNotIn("hint_leaks", kept[1]["metadata"])

    def test_a_citing_hypothesis_spoils_later_segments_too(self) -> None:
        # The lineage table repeats it in every following prompt.
        with self.assertLogs("solarevo.runtime.sft_export", "WARNING"):
            self.assertEqual(self.export(self.record(hypothesis="As in arXiv 2402.19072, attend to irradiance.")), [])

    def test_citations_of_cards_from_earlier_segments(self) -> None:
        record = json.loads(self.record().read_text(encoding="utf-8"))
        later = record["segments"][1]
        later["external_hints_meta"] = {"items": [{"id": "bias", "title": "Asymmetric losses for clipped solar peaks"}]}
        later["messages"][2]["reasoning"] = "As in TimeXer: Empowering Transformers for Time Series Forecasting with Exogenous Variables."
        self.assertEqual(len(episode_to_sft_samples(record)), 1)

    def test_leak_detection(self) -> None:
        meta = {"items": [{"id": "cross", "title": "TimeXer: Empowering Transformers for Time Series", "arxiv": "2402.19072"}]}
        for text in ("see 2402.19072", "TimeXer: empowering  transformers for time series", "the external hints say", "论文提示建议", "as the paper suggests"):
            self.assertTrue(find_leaks(text, [meta]), text)
        for text in ("cross attention on irradiance", "a cross term", "the hint forecast tsfm_cov_predict is better"):
            self.assertEqual(find_leaks(text, [meta]), [], text)

    def test_traces_without_hints_are_untouched(self) -> None:
        self.start()
        self.trial(0.01)
        self.env.step(act(finish("exp_0"), reasoning="As the paper says."))
        self.assertEqual(len(episode_to_sft_samples(self.env.episode_record())), 2)

    def test_a_trace_that_lost_its_markers_is_refused(self) -> None:
        record = json.loads(self.record().read_text(encoding="utf-8"))
        prompt = record["segments"][0]["messages"][1]
        prompt["content"] = prompt["content"].replace("<external_hints>", "")
        with self.assertRaises(ValueError):
            episode_to_sft_samples(record)

    def test_traces_from_before_target_region(self) -> None:
        self.start()
        self.trial(0.01)
        record = {**self.env.episode_record(), "tools_schema_version": "sha256:1dc26234599001bb"}
        self.assertEqual(len(episode_to_sft_samples(record)), 1)
        with self.assertRaises(ValueError):
            episode_to_sft_samples({**record, "tools_schema_version": "sha256:0000000000000000"})


class TestExternalHintsType(unittest.TestCase):
    def test_other_sources_use_the_same_channel(self) -> None:
        hints = ExternalHints("Skill card: check capacity first.", {"source": "skill", "items": [{"id": "s1", "title": "Check capacity"}]})

        def provider(ctx: Any, segments: Any) -> Any:
            from solarevo.runtime.prompts import PromptContext

            return PromptContext(external_hints=hints)

        with tempfile.TemporaryDirectory() as tmp:
            env = SolarEvoEnv(make_context(Path(tmp)), context_provider=provider)
            self.assertIn("Skill card", env.reset()[1]["content"])


if __name__ == "__main__":
    unittest.main()
