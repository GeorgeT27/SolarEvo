"""Unusual input that weak models really produce must cost them a turn, not the episode, its trace or the export."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict
from unittest import mock

from runtime_fixtures import BROKEN, MODEL_REL, VALID, act, call, finish, make_context, patch, score_baseline, verify

from solarevo.episode import ConfigError, EpisodeConfig
from solarevo.runtime import SolarEvoEnv, TraceLogger
from solarevo.runtime.external_hints import ExternalHints
from solarevo.runtime.prompts import PromptContext
from solarevo.runtime.sft_export import convert_trace_file, episode_to_sft_samples
from solarevo.verifiers.l1_contract import _child_environment
from solarevo.verifiers.l2_proxy_runner import L2ProxyConfig, _child_env

HALF_EMOJI = "\ud83d"


class TestModelMistakes(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def start(self, provider: Any = None, **overrides: Any) -> SolarEvoEnv:
        self.ctx = make_context(self.root, **overrides)
        env = SolarEvoEnv(self.ctx, context_provider=provider)
        env.reset()
        return env

    @staticmethod
    def reply(env: SolarEvoEnv, tool_call: Dict[str, Any]) -> Dict[str, Any]:
        return json.loads(env.step(act(tool_call))[0][0]["content"])

    def test_text_that_is_not_utf8(self) -> None:
        env = self.start()
        before = (self.root / MODEL_REL).read_text(encoding="utf-8")
        for bad in (patch(replacement=f"x = '{HALF_EMOJI}'\n"), patch(hypothesis=f"Gate the ramps {HALF_EMOJI} by regime.")):
            self.assertEqual(self.reply(env, bad)["error"]["code"], "INVALID_JSON_ARGS")
        self.assertEqual((self.root / MODEL_REL).read_text(encoding="utf-8"), before)
        self.assertEqual(self.ctx.current_exp_id, "exp_0")

        raw = call("get_diagnosis")
        raw["function"]["arguments"] = f'{{"exp_id": "{HALF_EMOJI}"}}'  # decoded by the server already
        env.step(act(raw, reasoning=f"hm {HALF_EMOJI}", content=HALF_EMOJI))
        env.step(act(score_baseline()))
        env.step(act(finish("exp_0"), reasoning="Submit \U0001f600 now."))
        trace = self.root / "trace.jsonl"
        TraceLogger(trace).write(env.episode_record())
        self.assertIn("\U0001f600", trace.read_text(encoding="utf-8"))
        self.assertEqual(convert_trace_file(trace, self.root / "sft.jsonl"), 1)

    def test_a_number_too_long_to_parse(self) -> None:
        bad = call("read_code")
        bad["function"]["arguments"] = '{"start_line": ' + "9" * 5000 + "}"
        self.assertEqual(self.reply(self.start(), bad)["error"]["code"], "INVALID_JSON_ARGS")

    def test_changed_files_are_canonical(self) -> None:
        env = self.start()
        (self.root / "forecast_backbones/m6").symlink_to("exp_m6")
        for name in (f" {MODEL_REL} ", "forecast_backbones/m6/transformer_models.py"):
            tool_call = patch(f"{VALID}# {name.strip()}\n")
            tool_call["function"]["arguments"] = json.dumps({**json.loads(tool_call["function"]["arguments"]), "file_path": name})
            self.assertTrue(self.reply(env, tool_call)["ok"])
            self.assertEqual(self.ctx.lineage[self.ctx.current_exp_id].changed_files, [MODEL_REL])
            self.assertTrue(self.reply(env, verify("l1"))["ok"])

    def test_l1_judges_only_the_code_in_the_workspace(self) -> None:
        env = self.start()
        env.step(act(patch(BROKEN)))
        env.step(act(patch(VALID)))
        self.assertEqual(self.reply(env, verify("l1", exp_id="exp_1"))["error"]["code"], "STALE_WORKSPACE")
        self.assertFalse(self.ctx.lineage["exp_1"].l1_passed)
        self.ctx.l1_verifier = lambda workspace, node: (False, {"message": "bad shape"})
        env.step(act(verify("l1", exp_id="exp_0")))
        self.assertTrue(self.ctx.lineage["exp_0"].l1_passed)
        self.assertIsNone(self.ctx.lineage["exp_0"].failure_tag)
        self.assertEqual(self.ctx.used_trials, 0)

    def test_no_retries_still_allow_the_first_check(self) -> None:
        env = self.start(max_l1_retries=0)
        env.step(act(patch()))
        self.assertTrue(self.reply(env, verify("l1"))["ok"])

    def test_quoting_the_hint_marker_does_not_break_the_export(self) -> None:
        env = self.start(lambda ctx, segments: PromptContext(external_hints=ExternalHints("CARD TEXT", {"items": []})))
        for action in (patch(hypothesis="As <external_hints> says, gate the ramps."), verify("l1"), verify("l2")):
            env.step(act(action))
        env.step(act(finish("exp_1")))
        record = env.episode_record()
        self.assertEqual(episode_to_sft_samples(record), [])  # both segments refer to the hints
        for sample in episode_to_sft_samples(record, hint_leaks="keep"):
            self.assertNotIn("CARD TEXT", json.dumps(sample))
            self.assertEqual(sample["metadata"]["hint_leaks"], ["external_hints"])


class TestSurroundings(unittest.TestCase):
    def test_model_code_does_not_inherit_secrets(self) -> None:
        secrets = ("OTHER_API_KEY", "GITHUB_TOKEN", "AWS_SECRET_ACCESS_KEY", "DB_PASSWORD")
        kept = ("TOKENIZERS_PARALLELISM", "CUDA_DEVICE_ORDER", "KEYBOARD")
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(os.environ, dict.fromkeys((*secrets, *kept), "x")):
            for env in (_child_environment(), _child_env(L2ProxyConfig("t", "v"), Path(directory), Path(directory))):
                self.assertEqual(set(secrets) & set(env), set())
                self.assertLessEqual({*kept, "PATH"}, set(env))

    def test_infinite_integers_are_a_config_error(self) -> None:
        with self.assertRaisesRegex(ConfigError, "max_steps must be of type int"):
            EpisodeConfig.from_mapping({"max_steps": float("inf")}, required=())


if __name__ == "__main__":
    unittest.main()
