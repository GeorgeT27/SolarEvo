"""End-to-end episode: real workspace, baseline cache, L1, L2 and environment on the real M6.

Trains on CPU with synthetic data. Enable with SOLAREVO_SMOKE=1 and a Python that has the
pipeline's packages (see test_verifiers_l2.py).
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import test_verifiers_l2 as l2
from runtime_fixtures import act, call, finish, verify

from solarevo.runtime import SolarEvoEnv
from solarevo.runtime.sft_export import episode_to_sft_samples
from solarevo.tools import ToolContext
from solarevo.tools.protocol import DIAGNOSIS_SECTIONS
from solarevo.verifiers.l1_contract import make_l1_verifier
from solarevo.verifiers.l2_hpo_runner import L2HpoTuner
from solarevo.verifiers.l2_proxy_runner import L2ProxyConfig, make_l2_verifier, run_l2_proxy
from solarevo.verifiers.workspace import BaselineCache, BaselineEntry, WorkspaceManager

MODEL = "forecast_backbones/exp_m6/transformer_models.py"
YAML = "forecast_backbones/exp_m6/config/configs.yaml"


def edit(path: str, old: str, new: str, hypothesis: str) -> dict:
    return call("apply_patch", file_path=path, mode="replace_block", action_type="Follow-up",
                hypothesis=hypothesis, target_block=old, replacement=new)


@unittest.skipUnless(os.environ.get("SOLAREVO_SMOKE") and l2.HAS_PIPELINE_DEPS and l2.TARGET_REPO.is_dir(),
                     "set SOLAREVO_SMOKE=1 and use a Python with torch, transformers and datasets")
class TestFullEpisode(unittest.TestCase):
    def test_episode_on_the_real_model(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        train = l2.TestRealPipelineSmoke._write_split(self, "train", "2026-05-01", 1)
        valid = l2.TestRealPipelineSmoke._write_split(self, "valid", "2026-06-01", 4)
        config = L2ProxyConfig(train_dir=train, valid_dir=valid, max_steps=2, device="cpu",
                               overrides={"train": {"batch_size": 8, "logging_steps": 1}})
        manager = WorkspaceManager(l2.TARGET_REPO, self.root / "episodes")
        cache = BaselineCache(self.root / "cache")
        baseline_runs = []

        from solarevo.diagnose import pv_diagnose  # needs numpy, so not at module level

        def baseline(ws: Path) -> BaselineEntry:
            key = cache.fingerprint(station_id="A", split="smoke", data_files={"train": [train], "valid": [valid]},
                                    proxy_config=config.score_settings(), model_dir=ws / "forecast_backbones/exp_m6",
                                    extra_code_dirs=[ws / "pipelines", Path(pv_diagnose.__file__).parent])

            def compute():
                baseline_runs.append(ws)
                run = run_l2_proxy(ws, config, "exp_0").raise_for_failure()
                return run.metrics, pv_diagnose.build_diagnosis(run.pred_parquet_path, metrics=run.metrics, covariates=valid)

            return cache.get_or_compute(key, compute)

        def shrink(ws: Path) -> None:
            text = (ws / YAML).read_text(encoding="utf-8")
            text = text.replace("d_model: 256", "d_model: 16").replace("d_ff: 1024", "d_ff: 32")
            (ws / YAML).write_text(text, encoding="utf-8")

        with mock.patch.dict(os.environ, {"OMP_NUM_THREADS": "1"}), manager.session("ep_1") as ws:
            shrink(ws)
            entry = baseline(ws)
            ctx = ToolContext(ws, max_l1_retries=1, max_trials=3, diagnoses={"exp_0": entry.diagnosis}, l1_verifier=make_l1_verifier())
            ctx.l2_verifier = make_l2_verifier(config, entry.metrics, pre_run_check=manager.verify_frozen,
                                               on_l2_complete=pv_diagnose.make_l2_diagnosis_callback(ctx, covariates=valid))
            env = SolarEvoEnv(ctx, metadata={"episode_id": "ep_1"})
            first_prompt = env.reset()[1]["content"]
            self.assertIn("ramp_to_clear_ratio" if "cloudy_ramp" in first_prompt else "clear_sky", first_prompt)
            self.assertNotIn("true_mean_pct", first_prompt)  # layer 2 stays out of the prompt

            obs, _, _, _ = env.step(act(call("read_code", path="interfaces/modeloutput.py", start_line=1, end_line=5)))
            self.assertTrue(json.loads(obs[0]["content"])["ok"])

            # Trial 1: a good patch passes the real L1, then two broken ones exhaust the repairs.
            env.step(act(edit(YAML, "d_model: 16", "d_model: 32", "A wider model captures ramps.")))
            obs, folded, _, _ = env.step(act(verify("l1")))
            self.assertTrue(json.loads(obs[0]["content"])["ok"], obs)
            for old, new in (("hist_patch_len: 96", "hist_patch_len: 97"), ("hist_patch_len: 97", "hist_patch_len: 95")):
                env.step(act(edit(YAML, old, new, "This patch length does not divide the 672 context steps.")))
                obs, folded, _, info = env.step(act(verify("l1")))
            self.assertEqual(folded.fold_reason, "l1_exhausted", obs)
            self.assertIn("restored to exp_1", info["next_messages"][1]["content"])
            self.assertEqual(ctx.used_trials, 1)

            # Trial 2: the restored version goes through the real L2.
            obs, folded, done, _ = env.step(act(verify("l2")))
            result = json.loads(obs[0]["content"])
            self.assertTrue(result["ok"], result)
            self.assertEqual((folded.exp_id, folded.fold_reason, done), ("exp_1", "l2_result", False))
            self.assertEqual(set(result["result"]["metrics"]), set(l2.METRICS))

            # The L2 callback diagnosed exp_1 from the real prediction table and trainer state.
            for section in DIAGNOSIS_SECTIONS:
                obs, _, _, _ = env.step(act(call("get_diagnosis", exp_id="exp_1", section=section)))
                answer = json.loads(obs[0]["content"])
                self.assertTrue(answer["ok"], answer)
                print(section, obs[0]["content"])
            summary = ctx.diagnoses["exp_1"]["summary"]
            self.assertEqual(summary["meta"]["n_windows"], 4 * 96)
            self.assertIn("training_dynamics", summary)
            self.assertIn("prompt_baseline", summary)
            self.assertEqual(ctx.diagnoses["exp_1"]["compare"]["columns"], ["exp_1", "minus_exp_0"])

            _, _, done, _ = env.step(act(finish("exp_1")))
            self.assertTrue(done)
            record = env.episode_record()
            self.assertNotIn(str(self.root), json.dumps(record))  # no host paths in the trace
            self.assertEqual(len(episode_to_sft_samples(record)), 3)
            print("\ndelta_gain", folded.delta_gain, "\n" + info["next_messages"][1]["content"])

        with manager.session("ep_2") as ws:
            shrink(ws)
            baseline(ws)
        self.assertEqual(len(baseline_runs), 1)  # the second episode hit the cache

    def test_tuning_and_confirmation_on_the_real_model(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        train = l2.TestRealPipelineSmoke._write_split(self, "train", "2026-05-01", 1)
        valid = l2.TestRealPipelineSmoke._write_split(self, "valid", "2026-06-01", 4)
        # A baseline this bad makes every score a gain, so the winner has to be confirmed.
        baseline = dict.fromkeys(l2.METRICS, 1.0)
        config = L2ProxyConfig(train_dir=train, valid_dir=valid, max_steps=2, device="cpu", confirm_seeds=2, weights={"ods_short": 1.0},
                               overrides={"train": {"batch_size": 8, "logging_steps": 1}})
        manager = WorkspaceManager(l2.TARGET_REPO, self.root / "episodes")

        from solarevo.diagnose import pv_diagnose

        with mock.patch.dict(os.environ, {"OMP_NUM_THREADS": "1"}), manager.session("ep_1") as ws:
            text = (ws / YAML).read_text(encoding="utf-8").replace("d_model: 256", "d_model: 16").replace("d_ff: 1024", "d_ff: 32")
            (ws / YAML).write_text(text, encoding="utf-8")
            ctx = ToolContext(ws, max_trials=2)
            callback = pv_diagnose.make_l2_diagnosis_callback(ctx, covariates=valid)
            ctx.hpo_tuner = L2HpoTuner(config, baseline, l1_verifier=make_l1_verifier(), n_trials=2, on_l2_complete=callback,
                                       pre_run_check=manager.verify_frozen)
            env = SolarEvoEnv(ctx)
            env.reset()
            space = {"train.lr": {"low": 1e-4, "high": 1e-2, "log": True}, "train.weight_decay": [0.0, 0.05], "model.dropout": [0.1, 0.3]}
            obs, folded, _, _ = env.step(act(verify("l2_hpo", hpo_space=space)))
            answer = json.loads(obs[0]["content"])
            self.assertTrue(answer["ok"], answer)
            result = answer["result"]
            self.assertEqual((folded.exp_id, result["hpo_trials_used"], len(result["seed_scores"])), ("exp_1", 2, 2))
            self.assertIn("multi_seed", ctx.diagnoses["exp_1"]["summary"])

            # The upstream pipeline trained the winner with the values that are now in the YAML.
            best = result["hpo_best_params"]
            jobs = [json.loads(path.read_text()) for path in ws.glob(".solarevo_l2/exp_1_*/train/trials/trial_00000/config.json")]
            trained = [(job["train"]["lr"], job["train"]["weight_decay"], job["runtime"]["seed"]) for job in jobs]
            self.assertEqual(len(trained), 3)
            self.assertIn((best["train.lr"], best["train.weight_decay"], 43), trained)
            edited = (ws / YAML).read_text(encoding="utf-8")
            self.assertIn(f"  dropout: {best['model.dropout']}\n", edited)
            self.assertIn("# 补充", edited)  # comments survive
            self.assertNotIn(str(self.root), json.dumps(env.episode_record()))


if __name__ == "__main__":
    unittest.main()
