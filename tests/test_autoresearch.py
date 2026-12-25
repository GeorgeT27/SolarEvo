"""Attribution, marginal-gain ledger, conflicts, contrasts, noise and the prompt they end up in."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional

from runtime_fixtures import BROKEN, MODEL_REL, act, call, finish, make_context, patch, rollback, verify

from solarevo.autoresearch.attribution import attribute, render_findings, undertrained_note
from solarevo.autoresearch.noise import estimate_noise
from solarevo.autoresearch.policy_prompts import DUAL_TRACK_PROMPT
from solarevo.autoresearch.reflection import contrast
from solarevo.autoresearch.regions import SYMPTOM_REGIONS, Symptom, infer_region
from solarevo.autoresearch.research_context import ResearchContext
from solarevo.autoresearch.roi_ledger import Noise, Status, Trial, build_ledger, render_ledger
from solarevo.runtime import SolarEvoEnv
from solarevo.runtime.prompts import SYSTEM_PROMPT
from solarevo.tools import ToolRegistry
from solarevo.tools.protocol import Region
from solarevo.verifiers.l2_proxy_runner import L2ProxyConfig

BOARDS = ("ods_ultra_short", "ods_short", "nanwang_ultra_short", "nanwang_short")


def summary(clear: float = 5.0, ramp: float = 12.0, **changes: Any) -> Dict[str, Any]:
    """A diagnosis whose clear-sky and ramp errors are all timing errors that nothing marks as fixable."""
    phase = {"bias2": 0, "amplitude": 0, "phase": 100}
    overall = math.sqrt(0.7 * clear**2 + 0.3 * ramp**2)
    result = {
        "meta": {"exp_id": "exp_0"},
        "scores": dict.fromkeys(BOARDS, 80.0),
        "regime_breakdown": {
            "overall": {"nrmse_pct": overall, "bias_pct": 0.0},
            "clear_sky": {"nrmse_pct": clear, "bias_pct": 0.0, "ratio": 0.7, "mse_share_pct": phase},
            "cloudy_ramp": {"nrmse_pct": ramp, "bias_pct": 0.0, "ratio": 0.3, "mse_share_pct": phase, "ramp_lag_steps": 0},
        },
        "horizon_decay": {"nrmse_pct": {"ultra_short_1_16": 6.0, "d1_17_96": overall, "d2_97_192": overall}, "d2_to_ultra_ratio": 1.0},
        "tail_and_physics": {"high_power_peak_bias_pct": 0.0, "top_5pct_mse_share": 0.4},
        "residual_dynamics": {"acf_lag96": 0.0},
    }
    for name, value in changes.items():
        section, _, key = name.partition("__")
        result[section] = {**result.get(section, {}), key: value} if key else value
    return result


def with_regime(regime: str, **values: Any) -> Dict[str, Any]:
    result = summary()
    result["regime_breakdown"][regime].update(values)
    return result


class TestRegions(unittest.TestCase):
    MODEL = (
        "class M6Model(nn.Module):\n    def __init__(self, cfg):\n        self.x = 1\n"
        "    def _future_grid(self, x):\n        return x\n"
        "    def forward(self, batch_dict):\n        h = self.x\n        return h\n"
        "    def compute_loss(self, p, y):\n        e = p - y\n        return e.abs().mean()\n"
        "class _AxialBlock(nn.Module):\n    def forward(self, h):\n        return h\n"
    )

    def region(self, old: str, new: str, action: str = "Follow-up", hypothesis: str = "It should help.", path: str = MODEL_REL) -> Region:
        self.assertIn(old, self.MODEL)
        return infer_region(path, self.MODEL, self.MODEL.replace(old, new, 1), action, hypothesis)

    def test_location_of_the_edit_decides(self) -> None:
        # All of these are edits of transformer_models.py, so the file name says nothing.
        self.assertEqual(self.region("e = p - y", "e = (p - y) * 2"), Region.LOSS_HEAD)
        self.assertEqual(self.region("        return x\n", "        return x * 2\n"), Region.COVARIATE_FUSION)
        self.assertEqual(self.region("def forward(self, h):\n        return h", "def forward(self, h):\n        return h + h"), Region.BACKBONE_BLOCK)
        self.assertEqual(self.region("h = self.x", "h = self.experts[0](self.x) * self.gate"), Region.MACRO_TOPOLOGY)

    def test_configuration_keys(self) -> None:
        def yaml(old: str, new: str) -> Region:
            return infer_region("forecast_backbones/exp_m6/config/configs.yaml", old, new, "Follow-up", "A change of settings.")

        self.assertEqual(yaml("model:\n  d_model: 256\n", "model:\n  d_model: 128\n"), Region.REGULARIZATION_CAPACITY)
        self.assertEqual(yaml("  fc_dropout: 0.2\n", "  fc_dropout: 0.4\n"), Region.REGULARIZATION_CAPACITY)
        self.assertEqual(yaml("  revin: 1\n", "  revin: 0\n"), Region.NORM_EMBED)
        self.assertEqual(yaml("  loss_type: mse\n", "  loss_type: huber\n"), Region.LOSS_HEAD)

    def test_hypothesis_and_action_are_the_fallback(self) -> None:
        self.assertEqual(self.region("self.x = 1", "self.x = 2", hypothesis="Cross attention on future NWP irradiance."), Region.COVARIATE_FUSION)
        self.assertEqual(self.region("self.x = 1", "self.x = 2", "Composition"), Region.MACRO_TOPOLOGY)
        self.assertEqual(self.region("self.x = 1", "self.x = 2"), Region.BACKBONE_BLOCK)
        self.assertEqual(infer_region("forecast_backbones/exp_m6/nw_pv_loss.py", "a = 1\n", "a = 2\n", "Follow-up", "x"), Region.LOSS_HEAD)

    def test_label_in_the_tool_call(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ctx = make_context(Path(tmp))
            arguments = json.loads(patch()["function"]["arguments"])
            response = ToolRegistry(ctx).dispatch("apply_patch", {**arguments, "target_region": "loss_head"})
            self.assertTrue(response.ok)
            self.assertEqual(ctx.lineage["exp_1"].target_region, "loss_head")
            response = ToolRegistry(ctx).dispatch("apply_patch", {**arguments, "target_region": "everything"})
            self.assertEqual(response.error["code"], "INVALID_TARGET_REGION")
            self.assertEqual(ctx.current_exp_id, "exp_1")

    def test_every_symptom_names_a_region(self) -> None:
        self.assertEqual(set(SYMPTOM_REGIONS), set(Symptom))


class TestAttribution(unittest.TestCase):
    def symptoms(self, diagnosis: Dict[str, Any], **options: Any) -> List[Symptom]:
        return [finding.symptom for finding in attribute(diagnosis, **options)]

    def test_unavoidable_error_is_no_symptom(self) -> None:
        # Cloudy is always harder than clear sky, also for the best possible forecast.
        self.assertEqual(self.symptoms(summary(clear=2.0, ramp=20.0)), [])

    def test_each_symptom(self) -> None:
        cases = {
            Symptom.MEAN_BIAS: with_regime("clear_sky", bias_pct=4.0),
            Symptom.STEADY_SKY_LEVEL: with_regime("clear_sky", rescale_share_pct=60),
            Symptom.RAMP_AMPLITUDE: with_regime("cloudy_ramp", rescale_share_pct=50),
            Symptom.RAMP_LATE: with_regime("cloudy_ramp", ramp_lag_steps=3, shift_share_pct=40),
            Symptom.PEAK_BIAS: summary(tail_and_physics__high_power_peak_bias_pct=-14.0),
            Symptom.DAY_TWO_DECAY: summary(horizon_decay__nrmse_pct={"ultra_short_1_16": 5.0, "d1_17_96": 6.0, "d2_97_192": 9.0}),
            Symptom.DAILY_RESIDUAL: summary(residual_dynamics__acf_lag96=0.6),
            Symptom.OVERFITTING: summary(training_dynamics={"train_loss_final": 0.1, "eval_loss_best": 0.2, "overfit_gap": 0.2, "trend": "overfitting"}),
            Symptom.WORSE_THAN_HINT: summary(prompt_baseline={"nrmse_pct": 5.0, "cloudy_ramp_skill_pct": -30.0, "clear_sky_skill_pct": 10.0}),
        }
        for symptom, diagnosis in cases.items():
            with self.subTest(symptom):
                self.assertEqual(self.symptoms(diagnosis), [symptom])

    def test_ranked_by_what_a_fix_could_gain(self) -> None:
        diagnosis = with_regime("clear_sky", bias_pct=2.0)
        diagnosis["residual_dynamics"]["acf_lag96"] = 0.8
        findings = attribute(diagnosis)
        self.assertEqual([finding.symptom for finding in findings], [Symptom.DAILY_RESIDUAL, Symptom.MEAN_BIAS])
        # Removing the offset leaves MSE - 0.7 * 2^2.
        mse = 0.7 * 25 + 0.3 * 144
        self.assertAlmostEqual(findings[1].ceiling_pct, 100 * (1 - math.sqrt(1 - 0.7 * 4 / mse)), places=6)

    def test_ceiling_of_a_model_below_its_input_forecast(self) -> None:
        (finding,) = attribute(summary(prompt_baseline={"cloudy_ramp_skill_pct": -30.0}))
        ramp = 0.3 * 144  # its error would shrink by the factor 1.3, down to that of the hint
        self.assertAlmostEqual(finding.ceiling_pct, 100 * (1 - math.sqrt(1 - ramp * (1 - 1 / 1.69) / (17.5 + ramp))), places=6)

    def test_day_two_evidence(self) -> None:
        horizon = {"nrmse_pct": {"ultra_short_1_16": 5.0, "d1_17_96": 6.0, "d2_97_192": 9.0}, "d2_to_ultra_ratio": 1.8}
        (finding,) = attribute(summary(horizon_decay=horizon))
        self.assertIn("1.80", finding.evidence)
        self.assertAlmostEqual(finding.ceiling_pct, 100 * (1 - math.sqrt(1 - 0.5 * 45 / 60.7)), places=6)

    def test_unused_inputs_from_the_probe(self) -> None:
        probe = {"inputs": [{"name": "general_ghi_predict", "status": "unused", "drop": 0.0},
                            {"name": "tsfm_cov_predict", "status": "not_read"}, {"name": "observe_power", "status": "used", "drop": 9.0}]}
        (finding,) = attribute(summary(), probe=probe)
        self.assertEqual(finding.symptom, Symptom.UNUSED_INPUT)
        self.assertIn("general_ghi_predict", finding.evidence)
        self.assertNotIn("observe_power", finding.evidence)
        for item in probe["inputs"]:
            item["status"] = "unused"
        self.assertEqual(attribute(summary(), probe=probe), [])  # an untrained model uses nothing

    def test_a_probe_without_any_used_input_is_reported(self) -> None:
        def note(*statuses: str) -> str:
            return undertrained_note({"inputs": [{"name": f"x{i}", "status": status} for i, status in enumerate(statuses)]})

        self.assertIn("undertrained", note("unused", "not_read"))
        for statuses in ((), ("unused", "used"), ("unused", "harmful")):
            self.assertEqual(note(*statuses), "", statuses)
        self.assertEqual(undertrained_note(None), "")

    def test_incomplete_or_foreign_diagnoses(self) -> None:
        self.assertEqual(attribute({}), [])
        self.assertEqual(attribute({"station": "s1", "regime_breakdown": "n/a"}), [])
        self.assertEqual(render_findings("exp_0", []), "")

    def test_a_regime_that_does_not_occur_is_not_mentioned(self) -> None:
        diagnosis = with_regime("clear_sky", bias_pct=4.0)
        del diagnosis["regime_breakdown"]["cloudy_ramp"]
        self.assertEqual(attribute(diagnosis)[0].evidence, "bias clear +4.0")

    def test_text_is_short(self) -> None:
        diagnosis = with_regime("cloudy_ramp", ramp_lag_steps=3, shift_share_pct=40, bias_pct=6.0, rescale_share_pct=35)
        diagnosis["residual_dynamics"]["acf_lag96"] = 0.6
        diagnosis["tail_and_physics"]["high_power_peak_bias_pct"] = -14.0
        text = render_findings("exp_2", attribute(diagnosis))
        self.assertIn("exp_2", text)
        self.assertLess(len(text), 620)
        self.assertEqual(text.count("\n- "), 3)

    def test_real_diagnoses_of_forecasts_of_known_quality(self) -> None:
        try:
            import numpy as np
            import pandas as pd
        except ImportError:
            self.skipTest("needs numpy and pandas")
        from solarevo.diagnose.pv_diagnose import build_diagnosis

        rng = np.random.default_rng(0)
        size, steps = 40 * 96 + 193, 192
        hour = (np.arange(size) % 96) / 4
        clear = 0.8 * np.clip(np.sin((hour - 6) / 12 * np.pi), 0, None)
        cloudy = np.repeat(rng.random(44) < 0.4, 96)[:size]
        noise = np.zeros(size)
        for t in range(1, size):
            noise[t] = 0.8 * noise[t - 1] + rng.normal(0, 0.2)
        true = clear * np.where(cloudy, np.clip(0.6 + noise, 0.1, 1), 1)
        best = clear * np.where(cloudy, 0.6, 1)  # knows the weather, not the single clouds
        issued = np.arange(0, 40 * 96, 4)
        index = issued[:, None] + 1 + np.arange(steps)

        def findings(forecast: Any) -> Dict[Symptom, float]:
            table = pd.DataFrame({
                "station": "A", "timestamp_win": pd.Timestamp("2026-05-01") + pd.to_timedelta(issued * 15, unit="min"), "cap": 100.0,
                "observe_power_future": list(100 * true[index]), "observe_power_predict": list(100 * forecast)})
            return {f.symptom: f.ceiling_pct for f in attribute(build_diagnosis(table)["summary"])}

        ideal = findings(best[index])
        biased = findings(best[index] + 0.1 * (clear[index] > 0))
        self.assertEqual(ideal, {})  # nothing left to fix, although its cloudy error is five times its clear-sky error
        self.assertEqual(max(biased, key=biased.get), Symptom.MEAN_BIAS, biased)
        self.assertGreater(biased[Symptom.MEAN_BIAS], 20)


def trial(exp_id: str, gain: Optional[float], *regions: Region, base: str = "exp_0", **fields: Any) -> Trial:
    return Trial(exp_id=exp_id, base_exp_id=base, regions=regions or (Region.LOSS_HEAD,), marginal_gain=gain, **fields)


class TestLedger(unittest.TestCase):
    def status(self, *gains: Optional[float]) -> Status:
        trials = [trial(f"exp_{i}", gain) for i, gain in enumerate(gains, 1)]
        return build_ledger(trials, significance_delta=0.002)[Region.LOSS_HEAD].status

    def test_status(self) -> None:
        for gains, expected in (
            ((), Status.UNEXPLORED), ((None,), Status.FAILED), ((-0.01,), Status.FAILED), ((0.03,), Status.ACTIVE),
            ((0.001,), Status.ACTIVE),  # one flat first try proves little
            ((0.001, -0.001), Status.SATURATED), ((0.03, 0.001), Status.SATURATED), ((0.03, 0.001, 0.02), Status.ACTIVE),
            ((0.03, None), Status.ACTIVE), ((0.03, 0.001, None), Status.SATURATED), ((0.03, -0.02), Status.ACTIVE),
        ):
            with self.subTest(gains):
                self.assertEqual(self.status(*gains), expected)

    def test_text(self) -> None:
        trials = [trial("exp_1", 0.03, Region.COVARIATE_FUSION), trial("exp_2", 0.001, Region.COVARIATE_FUSION), trial("exp_3", None)]
        text = render_ledger(build_ledger(trials, 0.002), 0.002)
        self.assertRegex(text, r"covariate_fusion: 2 tries, best \+0\.0300, last \+0\.0010, saturated")
        self.assertRegex(text, r"loss_head: 1 try, failed")
        self.assertRegex(text, r"unexplored: norm_embed, backbone_block, macro_topology, regularization_capacity")
        self.assertLess(len(text), 420)


class Episode(unittest.TestCase):
    """Runs a real environment; only L1 and L2 are scripted."""

    noise = Noise(gain=0.002, clear_sky=0.2, cloudy_ramp=0.2)

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.results: List[Any] = []
        self.count = 0

    def start(self, hints: Any = None, probe: Any = None, **overrides: Any) -> SolarEvoEnv:
        def l2(workspace: Path, node: Any) -> Any:
            result = self.results.pop(0)
            gain, clear, ramp = result[:3]
            self.ctx.diagnoses[node.exp_id] = {"summary": summary(clear, ramp)}
            boards = {name: 80.0 * (1 + gain) for name in BOARDS}
            boards.update(result[3] if len(result) > 3 else {})
            return True, {"metrics": boards, "delta_gain": gain}

        options = {"diagnoses": {"exp_0": {"summary": summary()}}, "max_trials": 5, "l2_verifier": l2, **overrides}
        self.ctx = make_context(self.root / "ws", **options)
        self.env = SolarEvoEnv(self.ctx, metadata={"episode_id": "e"}, system_prompt=DUAL_TRACK_PROMPT,
                               context_provider=ResearchContext(noise=self.noise, probe=probe, hints=hints))
        self.env.reset()
        return self.env

    def trial(self, gain: float, clear: float = 5.0, ramp: float = 12.0, region: str = "loss_head", boards: Any = None) -> str:
        """One patch, L1 and L2; returns the next user prompt."""
        self.results.append((gain, clear, ramp, boards or {}))
        self.count += 1
        edit = patch(f"class M6Model:\n    a = {self.count}\n")
        edit["function"]["arguments"] = json.dumps({**json.loads(edit["function"]["arguments"]), "target_region": region})
        self.env.step(act(edit))
        self.env.step(act(verify("l1")))
        return self.env.step(act(verify("l2")))[3]["next_messages"][1]["content"]

    def prompt(self) -> str:
        return self.env.messages[1]["content"]


class TestEpisode(Episode):
    def test_gains_are_marginal(self) -> None:
        self.start()
        self.trial(0.030)
        text = self.trial(0.031)
        # delta_gain is measured against exp_0, so the plain value never falls into the dead zone.
        self.assertRegex(text, r"loss_head: 2 tries, best \+0\.0300, last \+0\.0010, saturated")
        text = self.trial(0.012)
        self.assertIn("last -0.0190", text)

    def test_repairs_belong_to_one_trial(self) -> None:
        self.start()
        self.env.step(act(patch(BROKEN)))
        self.env.step(act(verify("l1")))
        text = self.trial(0.030)
        self.assertRegex(text, r"loss_head: 1 try, best \+0\.0300")
        self.assertEqual(text.count("1 try"), 2)  # the broken Composition patch was part of the same trial

    def test_failed_trials_count(self) -> None:
        self.start(max_l1_retries=0)
        self.env.step(act(patch(BROKEN)))
        info = self.env.step(act(verify("l1")))[3]
        self.assertRegex(info["next_messages"][1]["content"], r"macro_topology: 1 try, failed")

    def test_an_unmeasured_change_of_mind_does_not_count(self) -> None:
        self.start()
        self.env.step(act(patch()))
        info = self.env.step(act(rollback("exp_0")))[3]
        self.assertNotIn("1 try", info["next_messages"][1]["content"])

    def test_lineage_table_shows_region_and_slices(self) -> None:
        self.start()
        text = self.trial(0.01, clear=5.1, ramp=10.6)
        row = next(line for line in text.splitlines() if line.startswith("exp_1 "))
        self.assertIn("| loss_head |", row)
        self.assertIn("clear:+0.10,ramp:-1.40", row)
        header = next(line for line in text.splitlines() if line.startswith("exp_id"))
        self.assertEqual(header.count("|"), row.count("|"))

    def test_conflict_between_regimes(self) -> None:
        self.start()
        self.assertNotIn("structural_conflict", self.prompt())
        self.assertNotIn("structural_conflict", self.trial(0.01, clear=5.1, ramp=10.0))  # clear sky within the noise
        text = self.trial(0.012, clear=6.0, ramp=9.0)
        self.assertEqual(text.count("structural_conflict"), 1)
        self.assertRegex(text, r"structural_conflict.*exp_2.*ramp -1\.00.*clear \+0\.90")

    def test_a_gain_within_the_noise_is_no_trade(self) -> None:
        self.start()
        self.assertNotIn("structural_conflict", self.trial(-0.01, clear=6.0, ramp=11.9))

    def test_conflict_between_boards(self) -> None:
        self.start()
        text = self.trial(0.01, boards={"nanwang_short": 78.0})
        self.assertRegex(text, r"structural_conflict.*nanwang_short -2\.5%")
        self.assertNotIn("structural_conflict", self.trial(-0.05, region="norm_embed").split("structural_conflict (exp_1")[-1])

    def test_contrast_compares_siblings_only(self) -> None:
        self.start()
        self.assertNotIn("Contrast", self.trial(0.02, region="covariate_fusion"))
        self.assertNotIn("Contrast", self.trial(0.015, region="norm_embed"))  # built on exp_1, not on exp_0
        self.env.step(act(rollback("exp_1")))
        text = self.trial(0.03, ramp=10.0, region="macro_topology")
        line = next(line for line in text.splitlines() if line.startswith("Contrast"))
        self.assertRegex(line, r"exp_1.*macro_topology \(exp_3\) \+0\.0100.*norm_embed \(exp_2\) -0\.0050")

    def test_attribution_follows_the_current_version(self) -> None:
        self.start(diagnoses={"exp_0": {"summary": with_regime("clear_sky", bias_pct=4.0)}})
        self.assertIn("mean_bias", self.prompt())
        self.assertNotIn("mean_bias", self.trial(0.01).split("Lineage table")[1])

    def test_last_trial_after_a_gain_consolidates(self) -> None:
        self.start(max_trials=2)
        self.assertNotIn("last trial", self.prompt())
        self.assertRegex(self.trial(0.01), r"last trial\. Refine exp_1 slightly, or finish")

    def test_last_trial_without_a_gain_is_not_given_up(self) -> None:
        self.start(max_trials=2)
        text = self.trial(-0.0002)
        self.assertRegex(text, r"last trial, and nothing beats exp_0 yet\. Use it.*do not finish")
        self.assertNotIn("or finish", text)

    def test_an_undertrained_baseline_is_stated_next_to_the_attribution(self) -> None:
        self.start(probe={"inputs": [{"name": "general_ghi", "status": "unused"}]},
                   diagnoses={"exp_0": {"summary": with_regime("clear_sky", bias_pct=4.0)}})
        self.assertRegex(self.prompt(), r"undertrained[^\n]*\n\nError attribution")

    def test_the_sign_of_slice_effect_is_explained(self) -> None:
        self.start()
        self.assertIn("slice_effect = ΔnRMSE%, negative is better", self.prompt())

    def test_unlabelled_patches_are_classified(self) -> None:
        self.start()
        self.env.step(act(call("apply_patch", file_path=MODEL_REL, mode="replace_block", action_type="Follow-up", target_block="dropout = 0.1",
                               replacement="dropout = 0.3", hypothesis="Stronger regularisation of the network.")))
        self.env.step(act(verify("l1")))
        self.results.append((0.01, 5.0, 12.0))
        text = self.env.step(act(verify("l2")))[3]["next_messages"][1]["content"]
        self.assertRegex(text, r"regularization_capacity: 1 try")

    def test_a_reused_provider_starts_afresh(self) -> None:
        self.start()
        self.trial(0.01)
        provider = self.env._context_provider
        other = SolarEvoEnv(make_context(self.root / "ws2"), context_provider=provider)
        self.assertNotIn("1 try", other.reset()[1]["content"])

    def test_a_broken_provider_costs_only_its_notes(self) -> None:
        def broken(ctx: Any, segments: Any) -> Any:
            raise RuntimeError("bug")

        env = SolarEvoEnv(make_context(self.root / "ws3"), context_provider=broken)
        with self.assertLogs("solarevo.runtime.env", "ERROR"):
            self.assertIn("Lineage table", env.reset()[1]["content"])

    def test_without_a_provider_nothing_changes(self) -> None:
        env = SolarEvoEnv(make_context(self.root / "ws4"))
        messages = env.reset()
        self.assertEqual(messages[0]["content"], SYSTEM_PROMPT)
        self.assertNotIn("slice_effect", messages[1]["content"])
        self.assertIn("exp_id | parent | action_type | hypothesis_brief | L1 | delta_gain | tag\n", messages[1]["content"])
        self.assertNotIn("unexplored", messages[1]["content"])

    def test_trace_records_the_region(self) -> None:
        self.start()
        self.trial(0.01, clear=5.5)
        self.env.step(act(finish("exp_1")))
        record = self.env.episode_record()
        self.assertEqual((record["segments"][0]["target_region"], record["segments"][0]["slice_effect"]), ("loss_head", "clear:+0.50,ramp:+0.00"))
        self.assertNotIn("null", json.dumps(record))


class TestReflection(unittest.TestCase):
    def test_failure_is_a_lesson(self) -> None:
        text = contrast([trial("exp_1", 0.02), trial("exp_2", None, Region.NORM_EMBED, failure="L1_SYNTAX_SHAPE")])
        self.assertIn("norm_embed (exp_2) failed: L1_SYNTAX_SHAPE", text)
        self.assertLessEqual(len(text.splitlines()), 2)

    def test_nothing_to_compare(self) -> None:
        self.assertEqual(contrast([]), "")
        self.assertEqual(contrast([trial("exp_1", 0.02)]), "")


class TestNoise(unittest.TestCase):
    CONFIG = L2ProxyConfig(train_dir="a", valid_dir="b")

    def test_spread_of_seeds_sets_the_dead_zone(self) -> None:
        runs = [(dict.fromkeys(BOARDS, score), summary(clear, 12.0)) for score, clear in ((80.0, 5.0), (80.8, 5.4), (79.2, 4.6))]
        noise = estimate_noise(runs, self.CONFIG)
        # The gain compares two runs, so its spread is sqrt(2) times that of one.
        self.assertAlmostEqual(noise.gain, math.sqrt(2) * 0.01, places=6)
        self.assertAlmostEqual(noise.clear_sky, math.sqrt(2) * 0.4, places=6)
        self.assertEqual(Noise(**json.loads(json.dumps(noise.to_dict()))), noise)

    def test_floor(self) -> None:
        runs = [(dict.fromkeys(BOARDS, 80.0), summary())] * 3
        self.assertEqual(estimate_noise(runs, self.CONFIG), Noise())
        self.assertEqual(estimate_noise(runs[:1], self.CONFIG), Noise())
        self.assertEqual(Noise().gain, 0.002)


class TestPolicyPrompt(unittest.TestCase):
    def test_contents(self) -> None:
        for phrase in ("two candidate", "saturated", "structural_conflict", "unexplored", "last trial", "Follow-up", "Composition",
                       "exactly one tool call", "mode='finish'", "cfg.get"):
            self.assertIn(phrase, DUAL_TRACK_PROMPT)
        self.assertRegex(DUAL_TRACK_PROMPT, r"last trial.*if exp_0 is still the best.*instead of finishing")
        self.assertLess(len(DUAL_TRACK_PROMPT), 3400)
        self.assertNotIn("<think>", DUAL_TRACK_PROMPT)


if __name__ == "__main__":
    unittest.main()
