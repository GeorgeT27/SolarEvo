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
from solarevo.verifiers.l1_contract import make_l1_verifier
from solarevo.verifiers.l2_proxy_runner import L2ProxyConfig, make_l2_verifier, run_l2_proxy
from solarevo.verifiers.workspace import BaselineCache, WorkspaceManager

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
                               overrides={"train": {"batch_size": 8}})
        manager = WorkspaceManager(l2.TARGET_REPO, self.root / "episodes")
        cache = BaselineCache(self.root / "cache")
        baseline_runs = []

        def baseline(ws: Path) -> dict:
            key = cache.fingerprint(station_id="A", split="smoke", data_files={"train": [train], "valid": [valid]},
                                    proxy_config=config.score_settings(), model_dir=ws / "forecast_backbones/exp_m6",
                                    extra_code_dirs=[ws / "pipelines"])

            def compute():
                baseline_runs.append(ws)
                return run_l2_proxy(ws, config, "exp_0").raise_for_failure().metrics, {"station": "A"}

            return cache.get_or_compute(key, compute).metrics

        def shrink(ws: Path) -> None:
            text = (ws / YAML).read_text(encoding="utf-8")
            text = text.replace("d_model: 256", "d_model: 16").replace("d_ff: 1024", "d_ff: 32")
            (ws / YAML).write_text(text, encoding="utf-8")

        with mock.patch.dict(os.environ, {"OMP_NUM_THREADS": "1"}), manager.session("ep_1") as ws:
            shrink(ws)
            ctx = ToolContext(ws, max_l1_retries=1, max_trials=3, diagnoses={"exp_0": {"station": "A"}},
                              l1_verifier=make_l1_verifier(),
                              l2_verifier=make_l2_verifier(config, baseline(ws), pre_run_check=manager.verify_frozen))
            env = SolarEvoEnv(ctx, metadata={"episode_id": "ep_1"})
            env.reset()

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


if __name__ == "__main__":
    unittest.main()
