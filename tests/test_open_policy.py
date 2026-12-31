"""The policy ``open`` and the switches of the notes, up to the traces of whole episodes and trees."""

from __future__ import annotations

import dataclasses
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict

from runtime_fixtures import act, call, make_context, patch, verify
from test_autoresearch import with_regime
from test_cli import CARD, GOOD_EPISODE, CliCase
from test_tree_runner import TreeCase, trial

from solarevo.autoresearch.policy_prompts import DUAL_TRACK_PROMPT, OPEN_PROMPT
from solarevo.autoresearch.research_context import ContextModules, ResearchContext
from solarevo.episode import ConfigError, EpisodeConfig
from solarevo.runtime import SolarEvoEnv
from solarevo.runtime.external_hints import ExternalHints
from solarevo.runtime.prompts import EXTENDED_LINEAGE_HEADER, LINEAGE_HEADER, SYSTEM_PROMPT, with_tool_hints
from solarevo.runtime.sft_export import convert_trace_file
from solarevo.tools.protocol import Region
from solarevo.tree.dpo_export import tree_to_dpo_pairs

REGIONS = [region.value for region in Region]
OPEN = ContextModules.for_policy("open")


class HintStub:
    def reset(self) -> None: ...

    def request(self, trigger: str, symptoms: Any) -> ExternalHints:
        return ExternalHints("Read about gates.", {"items": []})


class ModulesTest(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def prompt(self, modules: ContextModules, trials: int = 0, **provider: Any) -> str:
        root = self.root / f"ws{len(list(self.root.iterdir()))}"
        ctx = make_context(root, diagnoses={"exp_0": {"summary": with_regime("clear_sky", bias_pct=4.0)}}, max_trials=4)
        env = SolarEvoEnv(ctx, context_provider=ResearchContext(modules=modules, **provider))
        env.reset()
        for i in range(trials):
            for turn in (act(patch(f"class M6Model:\n    loss = {i}\n")), act(verify("l1")), act(verify("l2"))):
                env.step(turn)
        return env.messages[1]["content"]

    def test_the_presets(self) -> None:
        everything = ContextModules()
        self.assertTrue(all(vars(everything).values()))
        self.assertEqual(ContextModules.for_policy("dual_track"), everything)
        self.assertEqual({name for name, on in vars(OPEN).items() if not on}, {"include_region_prior", "include_roi_ledger", "passive_hints"})
        self.assertEqual({name for name, on in vars(ContextModules.for_policy("base")).items() if on}, {"passive_hints"})

    def test_each_switch_removes_its_block_only(self) -> None:
        blocks = {"include_error_ceiling": "Error attribution of", "include_roi_ledger": "Region ledger", "include_sibling_contrast": "Contrast of trials",
                  "passive_hints": "Read about gates."}
        for switch in (None, *blocks):
            modules = ContextModules() if switch is None else dataclasses.replace(ContextModules(), **{switch: False})
            # Two trials on exp_0 make a contrast, so the second one starts there again.
            text = self._two_siblings(modules)
            for name, title in blocks.items():
                self.assertEqual(title in text, name != switch, (switch, name))

    def _two_siblings(self, modules: ContextModules) -> str:
        root = self.root / f"ws{len(list(self.root.iterdir()))}"
        ctx = make_context(root, diagnoses={"exp_0": {"summary": with_regime("clear_sky", bias_pct=4.0)}}, max_trials=5)
        env = SolarEvoEnv(ctx, context_provider=ResearchContext(modules=modules, hints=HintStub()))
        env.reset()
        for i in range(2):
            env.step(act(call("rollback_or_finish", mode="rollback", target_exp_id="exp_0", summary="Back to the baseline.")))
            for turn in (act(patch(f"class M6Model:\n    loss = {i}\n")), act(verify("l1")), act(verify("l2"))):
                env.step(turn)
        env.step(act(call("rollback_or_finish", mode="rollback", target_exp_id="exp_0", summary="Only exp_0 has a diagnosis here.")))
        return env.messages[1]["content"]

    def test_the_ceiling_without_the_prior_has_no_arrow(self) -> None:
        self.assertIn("-> loss_head/norm_embed", self.prompt(ContextModules()))
        text = self.prompt(dataclasses.replace(ContextModules(), include_region_prior=False))
        self.assertIn("mean_bias up to", text)
        self.assertNotIn("->", text)

    def test_the_open_context_names_no_region(self) -> None:
        for trials in (0, 1, 3):  # the last one is the last trial of the budget
            text = self.prompt(OPEN, trials, hints=HintStub())
            self.assertIn("Error attribution of", text) if trials == 0 else None
            for word in ("->", "external_hints", "Region ledger", "unexplored", "This is the last trial"):
                self.assertNotIn(word, text)
            self.assertIn(LINEAGE_HEADER, text)
            self.assertNotIn(EXTENDED_LINEAGE_HEADER, text)
            for region in REGIONS:
                self.assertNotIn(region, text)

    def test_the_latest_insights_of_the_branch_are_shown(self) -> None:
        ctx = make_context(self.root / "ws")
        for i in range(3):
            ctx.add_insight(f"Observation number {i}.")
        text = "\n".join(ResearchContext(modules=OPEN)(ctx, ()).notes)
        self.assertNotIn("number 0", text)
        self.assertIn("number 1", text)
        self.assertIn("number 2", text)
        self.assertEqual(ResearchContext(notes=False)(ctx, ()).notes, [])


class PromptTest(unittest.TestCase):
    def test_the_training_log_of_the_baseline_is_not_in_the_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            env = SolarEvoEnv(make_context(Path(directory), diagnoses={"exp_0": {"summary": {"scores": {"a": 1}, "training_log_summary": {"b": 2}}}}))
            text = env.reset()[1]["content"]
            self.assertIn('{"scores":{"a":1}}', text)
            observations, *_ = env.step(act(call("get_diagnosis", exp_id="exp_0")))
            self.assertIn('"training_log_summary":{"b":2}', observations[0]["content"])

    def test_the_open_prompt_prescribes_nothing(self) -> None:
        for text in ("gated expert", "expert", "moe", "->", "ledger", "unexplored", "Two tracks", "region", "hint", "paper", *REGIONS):
            self.assertNotIn(text.lower(), OPEN_PROMPT.lower())
        for text in ("exactly one tool call", "forward(batch_dict, labels=None)", "ModelOutput(loss, logits)", "ModelClass(config)", "frozen", "exp_0"):
            self.assertIn(text, OPEN_PROMPT)
        self.assertLess(len(OPEN_PROMPT), len(DUAL_TRACK_PROMPT) * 0.7)

    def test_tool_hints_are_appended_only_if_there_are_any(self) -> None:
        self.assertEqual(with_tool_hints(SYSTEM_PROMPT, []), SYSTEM_PROMPT)
        self.assertTrue(with_tool_hints("Base.\n", ["a does x.", "b does y."]).endswith("- a does x.\n- b does y.\n"))


class ConfigTest(CliCase):
    def config(self, **changes: Any) -> EpisodeConfig:
        config = EpisodeConfig.from_mapping({**self.config_values, **changes})
        config.validate()
        return config

    def setUp(self) -> None:
        super().setUp()
        self.config_values = self.__dict__.pop("config")

    def test_the_defaults_change_nothing(self) -> None:
        for policy, prompt in (("dual_track", DUAL_TRACK_PROMPT), ("base", SYSTEM_PROMPT), ("open", OPEN_PROMPT)):
            config = self.config(policy=policy)
            self.assertEqual((config.enabled_tools, config.experience_kb, config.system_prompt), ((), None, prompt))
            self.assertEqual(config.context_modules, ContextModules.for_policy(policy))

    def test_switches_override_the_preset(self) -> None:
        config = self.config(policy="open", include_region_prior=True, include_hpo_ledger=False)
        self.assertEqual(config.context_modules, dataclasses.replace(OPEN, include_region_prior=True, include_hpo_ledger=False))

    def test_enabled_tools(self) -> None:
        for value in (["search_code", "write_insight"], "search_code, write_insight", ("search_code", "write_insight")):
            config = self.config(enabled_tools=value)
            self.assertEqual(config.enabled_tools, ("search_code", "write_insight"))
        self.assertIn("search_code", config.system_prompt)
        self.assertNotIn("get_exp_diff", config.system_prompt)

    def test_mistakes_are_reported_before_the_start(self) -> None:
        for changes, text in (({"enabled_tools": ["grep"]}, "grep"), ({"enabled_tools": 3}, "enabled_tools"), ({"enabled_tools": [3]}, "enabled_tools"),
                              ({"enabled_tools": ["search_papers"]}, "paper_kb"), ({"experience_kb": str(self.root / "none")}, "experience_kb"),
                              ({"experience_domain": "../x"}, "experience"), ({"include_roi_ledger": "yes"}, "include_roi_ledger")):
            with self.subTest(changes), self.assertRaisesRegex(ConfigError, text):
                self.config(**changes)


class EpisodeTest(CliCase):
    def test_an_open_episode_with_all_tools(self) -> None:
        cards = self.root / "cards"
        cards.mkdir()
        (cards / "cross.md").write_text(CARD, encoding="utf-8")
        turns = [act(call("search_papers", query="future irradiance attention")), act(call("read_paper_detail", paper_id="cross")),
                 act(call("search_experience", query="ramp late")), act(call("write_insight", note="The covariates look unused."))]
        self.world.script = lambda config: [*turns, *GOOD_EPISODE]
        tools = "inspect_train_log,search_papers,read_paper_detail,search_experience,write_insight"
        code, _, err = self.run_cli("--policy", "open", "--enabled-tools", tools, "--paper-kb", str(cards), "--no-include-hpo-ledger",
                                    enable_sensitivity_probe=True)
        self.assertEqual(code, 0, err)
        (record,) = self.records()
        self.assertEqual((record["policy"], record["active_tools"][5:]), ("open", tools.split(",")))
        system, user = (message["content"] for message in record["segments"][0]["messages"][:2])
        self.assertTrue(system.startswith(OPEN_PROMPT.rstrip()))
        self.assertNotIn("get_exp_diff", system)
        self.assertNotIn("external_hints", user)
        self.assertNotIn("HPO ledger", user)
        self.assertNotIn("external_hints_meta", record["segments"][0])
        replies = [json.loads(m["content"]) for m in record["segments"][0]["messages"] if m["role"] == "tool"]
        self.assertTrue(all(reply["ok"] for reply in replies), replies)
        self.assertIn("The covariates look unused.", record["segments"][1]["messages"][1]["content"])
        self.assertEqual(convert_trace_file(self.trace, self.root / "sft.jsonl"), 2)
        sample = json.loads((self.root / "sft.jsonl").read_text(encoding="utf-8").splitlines()[0])
        self.assertEqual([tool["function"]["name"] for tool in sample["tools"]], record["active_tools"])

    def test_the_log_of_the_baseline_is_there_with_and_without_the_cache(self) -> None:
        plain = self.world.run_baseline

        def run_baseline(workspace: Path, config: Any) -> Any:
            (workspace / "log").write_text("{'loss': 0.7, 'grad_norm': 2.0}\nrouter entropy 0.1\n"
                                           f"router entropy saved to {workspace}/out/entropy.txt\n", encoding="utf-8")
            return plain(workspace, config)

        self.world.run_baseline = run_baseline  # type: ignore[method-assign]
        self.world.script = lambda config: [act(call("inspect_train_log", exp_id="exp_0", mode="grep", pattern="entropy")), *GOOD_EPISODE]
        for _ in range(2):
            code, _, err = self.run_cli(enabled_tools=["inspect_train_log"])
            self.assertEqual(code, 0, err)
        self.assertEqual(len(self.world.baselines), 1)
        for record in self.records():
            self.assertIn("router entropy 0.1", record["segments"][0]["messages"][3]["content"])
            self.assertIn("saved to out/entropy.txt", record["segments"][0]["messages"][3]["content"])
        self.assertNotIn(str(self.root), self.trace.read_text(encoding="utf-8"))

    def test_passive_hints_can_be_switched_on_again(self) -> None:
        cards = self.root / "cards"
        cards.mkdir()
        (cards / "cross.md").write_text(CARD, encoding="utf-8")
        options: Dict[str, Any] = {"paper_kb": str(cards), "enable_sensitivity_probe": True, "policy": "open"}
        for arguments, shown in (((), False), (("--passive-hints",), True)):
            code, _, err = self.run_cli(*arguments, **options)
            self.assertEqual(code, 0, err)
            self.assertEqual("<external_hints>" in self.records()[-1]["segments"][0]["messages"][1]["content"], shown)


class TreeTest(TreeCase):
    def test_siblings_share_prompt_and_tools_and_the_trace_exports(self) -> None:
        note: Any = act(call("write_insight", note="Only this branch knows."))
        self.world.scripts = [[note, *trial("a")], trial("b"), trial("c"), trial("d")]
        self.world.by_code = {"a": 0.02, "b": -0.02, "c": 0.0, "d": -0.01}
        self.tree(policy="open", enabled_tools=["write_insight", "get_exp_diff"], max_depth=2, branch_factor=2)
        record = self.record()
        self.assertEqual(record["active_tools"][5:], ["get_exp_diff", "write_insight"])
        nodes = record["nodes"]
        for depth in (1, 2):
            self.assertEqual(len({node["prompt_sha256"] for node in nodes if node["depth"] == depth}), 1)
        first, second = ([n["segment"]["messages"][1]["content"] for n in nodes if n["depth"] == depth] for depth in (1, 2))
        self.assertFalse(any("Only this branch knows." in text for text in first))
        self.assertTrue(second and all("Only this branch knows." in text for text in second))
        pairs = tree_to_dpo_pairs(record)
        self.assertTrue(pairs)
        self.assertEqual([tool["function"]["name"] for tool in pairs[0]["tools"]], record["active_tools"])
        self.assertGreater(convert_trace_file(self.out, self.root / "sft.jsonl"), 0)
        self.assert_clean()

    def test_the_default_tree_has_no_schemas(self) -> None:
        self.world.scripts = [trial("a"), trial("b")]
        self.tree(max_depth=1, branch_factor=2)
        self.assertNotIn("tools", self.record())
        self.assertEqual(len(self.record()["active_tools"]), 5)


# The base classes are only borrowed; their tests run in their own modules.
del CliCase, TreeCase


if __name__ == "__main__":
    unittest.main()
