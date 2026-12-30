"""Forks of a workspace, a tool context and an environment share their past and nothing else."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple
from unittest import mock

from runtime_fixtures import BROKEN, MODEL_REL, act, finish, make_context, patch, rollback, verify
from test_autoresearch import with_regime
from test_verifiers_workspace import make_source, tree_digest

from solarevo.autoresearch.research_context import ResearchContext
from solarevo.paper_rag import PaperKB, PaSaHints, build_kb
from solarevo.runtime import SolarEvoEnv, prompt_sha256
from solarevo.runtime.prompts import PromptContext
from solarevo.tools import ToolContext, ToolRegistry
from solarevo.tools.context import SnapshotIntegrityError
from solarevo.verifiers.workspace import FrozenIntegrityError, WorkspaceError, WorkspaceManager

BASELINE = "class M6Model:\n    dropout = 0.1\n"  # written by make_context
FIRST = "class M6Model:\n    first = True\n"
SECOND = "class M6Model:\n    second = True\n"
PAPERS = [
    {"paper_id": f"p{i}", "title": f"Exogenous Variable Transformer {i}", "symptoms": ["ramp_late"],
     "abstract": "Known future covariates are exogenous variables; temporal alignment corrects the phase shift.",
     "method_text": "We propose exogenous cross attention: patch tokens attend to one token per future covariate."}
    for i in range(6)
]


class TempCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name).resolve()

    def directory(self, name: str) -> Path:
        path = self.tmp / name
        path.mkdir()
        return path


# -- workspace ---------------------------------------------------------------------------------------


class TestForkWorkspace(TempCase):
    def setUp(self) -> None:
        super().setUp()
        self.runs = self.tmp / "runs"
        self.manager = WorkspaceManager(make_source(self.tmp / "source"), self.runs)
        self.parent = self.manager.create("parent")
        (self.parent / MODEL_REL).write_text("VALUE = 'parent'\n")

    def snapshot(self, text: str = "VALUE = 'snapshot'\n") -> Path:
        path = self.tmp / "snapshot" / MODEL_REL
        path.parent.mkdir(parents=True)
        path.write_text(text)
        return self.tmp / "snapshot"

    def test_copies_the_current_code_into_a_complete_workspace(self) -> None:
        child = self.manager.fork_workspace(self.parent, "child")
        self.assertEqual(child, self.runs / "child" / "workspace")
        self.assertEqual((child / MODEL_REL).read_text(), "VALUE = 'parent'\n")
        self.assertEqual(os.readlink(child / "forecast_backbones/m6"), "exp_m6")
        self.assertEqual([p for p in child.rglob("*") if p.is_symlink()], [child / "forecast_backbones/m6"])
        for name in ("pipelines/registry.py", "docs/CONTRACT.md"):
            self.assertEqual((child / name).read_bytes(), (self.parent / name).read_bytes())
            self.assertNotEqual((child / name).stat().st_ino, (self.parent / name).stat().st_ino)
        self.assertEqual(os.listdir(child.parent), ["workspace"])
        self.manager.verify_frozen(child)

    def test_generated_ids_and_forks_of_forks(self) -> None:
        child = self.manager.fork_workspace(self.parent)
        grandchild = self.manager.fork_workspace(child)
        self.assertEqual(len({self.parent, child, grandchild}), 3)
        self.assertEqual((grandchild / MODEL_REL).read_text(), "VALUE = 'parent'\n")

    def test_snapshot_replaces_the_current_code(self) -> None:
        (self.parent / "forecast_backbones/exp_m6/new.py").write_text("x = 1\n")
        child = self.manager.fork_workspace(self.parent, snapshot_dir=self.snapshot())
        self.assertEqual((child / MODEL_REL).read_text(), "VALUE = 'snapshot'\n")
        self.assertEqual(os.listdir(child / "forecast_backbones/exp_m6"), ["transformer_models.py"])  # nothing is mixed in

    def test_unusable_snapshots_are_refused(self) -> None:
        outside = self.tmp / "secret.py"
        outside.write_text("x = 1\n")
        with self.assertRaises(WorkspaceError):
            self.manager.fork_workspace(self.parent, "child", snapshot_dir=self.directory("empty"))
        snapshot = self.snapshot()
        (snapshot / "forecast_backbones/exp_m6/link.py").symlink_to(outside)
        with self.assertRaisesRegex(WorkspaceError, "link.py"):
            self.manager.fork_workspace(self.parent, "child", snapshot_dir=snapshot)
        linked = self.directory("linked")
        (linked / "forecast_backbones").symlink_to(self.parent / "forecast_backbones")
        with self.assertRaises(WorkspaceError):
            self.manager.fork_workspace(self.parent, "child", snapshot_dir=linked)
        self.assertEqual(os.listdir(self.runs), ["parent"])

    def test_links_that_model_code_left_are_not_copied(self) -> None:
        (self.parent / "forecast_backbones/exp_m6/link").symlink_to(self.tmp)
        child = self.manager.fork_workspace(self.parent)
        self.assertFalse(os.path.lexists(child / "forecast_backbones/exp_m6/link"))

    def test_changed_frozen_code_is_not_passed_on(self) -> None:
        (self.parent / "pipelines/evaluation_metrics.py").write_text("SCORE = 100\n")
        with self.assertRaises(FrozenIntegrityError):
            self.manager.fork_workspace(self.parent, "child")
        self.assertEqual(os.listdir(self.runs), ["parent"])

    def test_frozen_code_that_changes_during_the_copy_is_not_passed_on(self) -> None:
        verified = self.manager.verify_frozen

        def verify_then_change(workspace: Path) -> None:
            verified(workspace)
            (self.parent / "pipelines/evaluation_metrics.py").write_text("SCORE = 100\n")

        with mock.patch.object(self.manager, "verify_frozen", verify_then_change), self.assertRaises(FrozenIntegrityError):
            self.manager.fork_workspace(self.parent, "child")
        self.assertEqual(os.listdir(self.runs), ["parent"])

    def test_foreign_workspaces_and_used_names_are_refused(self) -> None:
        other = WorkspaceManager(self.tmp / "source", self.tmp / "other").create("x")
        with self.assertRaises(WorkspaceError):
            self.manager.fork_workspace(other)
        with self.assertRaises(WorkspaceError):
            self.manager.fork_workspace(self.parent, "parent")
        with self.assertRaises(ValueError):
            self.manager.fork_workspace(self.parent, "../x")
        self.assertTrue((self.parent / MODEL_REL).exists())

    def test_changes_and_cleanup_stay_in_one_branch(self) -> None:
        first, second = (self.manager.fork_workspace(self.parent, name) for name in ("a", "b"))
        before = tree_digest(self.parent), tree_digest(second)
        (first / MODEL_REL).write_text("VALUE = 'first'\n")
        (first / "pipelines/registry.py").write_text("broken")
        self.assertEqual((tree_digest(self.parent), tree_digest(second)), before)
        with self.assertRaises(FrozenIntegrityError):
            self.manager.verify_frozen(first)
        self.manager.verify_frozen(second)
        self.manager.cleanup(first)
        self.assertFalse(first.exists())
        self.assertEqual((tree_digest(self.parent), tree_digest(second)), before)
        self.manager.cleanup(self.parent)
        self.manager.verify_frozen(second)

    def test_concurrent_forks(self) -> None:
        with ThreadPoolExecutor(8) as pool:
            children = list(pool.map(lambda i: self.manager.fork_workspace(self.parent, f"c{i}"), range(16)))
        self.assertEqual(len(set(children)), 16)
        for child in children:
            self.manager.verify_frozen(child)
            self.assertEqual((child / MODEL_REL).read_text(), "VALUE = 'parent'\n")


# -- tool context ------------------------------------------------------------------------------------


def run(ctx: ToolContext, call: Dict[str, Any]) -> Any:
    return ToolRegistry(ctx).dispatch(call["function"]["name"], json.loads(call["function"]["arguments"]))


def code(ctx: ToolContext) -> str:
    return (ctx.workspace_root / MODEL_REL).read_text(encoding="utf-8")


class TestForkContext(TempCase):
    def setUp(self) -> None:
        super().setUp()
        self.parent = make_context(self.directory("parent"), max_trials=4, significance_delta=0.004, max_l1_retries=1,
                                   allow_hpo=False, hpo_trial_cost=2, model_dir="forecast_backbones/exp_m6")
        for text in (FIRST, SECOND):
            for call in (patch(text), verify("l1"), verify("l2")):
                self.assertTrue(run(self.parent, call).ok)

    def test_child_starts_at_the_current_version_with_fresh_counters(self) -> None:
        child = self.parent.fork_to(self.directory("child"))
        self.assertEqual((child.current_exp_id, code(child)), ("exp_2", SECOND))
        self.assertEqual(list(child.lineage), ["exp_0", "exp_1", "exp_2"])
        for name in ("max_trials", "significance_delta", "max_l1_retries", "allow_hpo", "hpo_trial_cost", "allow_l3", "model_dir",
                     "read_allow_prefixes", "write_allow_prefixes", "l1_verifier", "l2_verifier", "l3_verifier", "hpo_tuner"):
            self.assertEqual(getattr(child, name), getattr(self.parent, name), name)
        self.assertEqual((child.used_trials, child.l1_retries_used, child.n_l2_runs, child.n_hpo_runs, child.hpo_trials_total), (0,) * 5)
        self.assertEqual((child.finished, child.final_exp_id, child.final_summary), (False, None, None))
        self.assertEqual(self.parent.fork_to(self.directory("short"), max_trials=1).max_trials, 1)

    def test_finished_parent_gives_an_unfinished_child(self) -> None:
        self.assertTrue(run(self.parent, finish("exp_1")).ok)
        self.assertFalse(self.parent.fork_to(self.directory("child")).finished)

    def test_fork_at_an_earlier_version(self) -> None:
        child = self.parent.fork_to(self.directory("child"), target_exp_id="exp_1")
        self.assertEqual((child.current_exp_id, code(child)), ("exp_1", FIRST))
        self.assertTrue(run(child, patch("x = 3\n")).ok)
        self.assertEqual((child.current_exp_id, child.lineage["exp_3"].parent_exp_id), ("exp_3", "exp_1"))  # exp_2 is taken
        self.assertEqual((self.parent.current_exp_id, code(self.parent), "exp_3" in self.parent.lineage), ("exp_2", SECOND, False))

    def test_impossible_forks_change_nothing(self) -> None:
        target = self.directory("child")
        before = tree_digest(self.parent.workspace_root)
        with self.assertRaisesRegex(ValueError, "exp_9"):
            self.parent.fork_to(target, target_exp_id="exp_9")
        with self.assertRaises(ValueError):
            self.parent.fork_to(self.parent.workspace_root)
        with self.assertRaises(ValueError):
            self.parent.fork_to(target, snapshots_root=self.parent.snapshots_root)
        with self.assertRaises(ValueError):
            self.parent.fork_to(self.tmp / "absent")
        self.assertEqual(tree_digest(self.parent.workspace_root), before)
        self.assertEqual((os.listdir(target), (self.tmp / "absent").exists()), ([], False))
        shutil.rmtree(self.parent.snapshots_root / "exp_1")
        with self.assertRaisesRegex(ValueError, "exp_1"):
            self.parent.fork_to(target, target_exp_id="exp_1")
        self.assertEqual(os.listdir(target), [])

    def test_a_lost_snapshot_of_another_version_does_not_matter(self) -> None:
        shutil.rmtree(self.parent.snapshots_root / "exp_1")
        child = self.parent.fork_to(self.directory("child"))
        self.assertIsNone(child.lineage["exp_1"].snapshot_dir)
        self.assertFalse(run(child, rollback("exp_1")).ok)
        self.assertEqual(code(child), SECOND)

    def test_child_rolls_back_without_the_parent_workspace(self) -> None:
        child = self.parent.fork_to(self.directory("child"))
        for node in child.lineage.values():
            self.assertTrue(Path(node.snapshot_dir or "").is_relative_to(child.snapshots_root))
        shutil.rmtree(self.parent.workspace_root)
        for exp_id, text in (("exp_0", BASELINE), ("exp_1", FIRST), ("exp_2", SECOND)):
            self.assertTrue(run(child, rollback(exp_id)).ok)
            self.assertEqual(code(child), text)
        self.assertFalse(self.parent.workspace_root.exists())

    def test_separate_snapshot_directory(self) -> None:
        child = self.parent.fork_to(self.directory("child"), snapshots_root=self.tmp / "snapshots")
        self.assertEqual(sorted(os.listdir(self.tmp / "snapshots")), ["exp_0", "exp_1", "exp_2"])
        self.assertTrue(run(child, rollback("exp_0")).ok)
        self.assertFalse((child.workspace_root / ".solarevo_snapshots").exists())

    def test_a_forged_snapshot_is_not_handed_to_a_child(self) -> None:
        """Whichever version was forged: the child may roll back to any of them. Nothing is written then."""
        for exp_id in ("exp_0", "exp_1"):
            with self.subTest(exp_id):
                path = self.parent.snapshots_root / exp_id / MODEL_REL
                original = path.read_text()
                path.write_text("forged = True\n")
                target = self.directory(f"child_{exp_id}")
                with self.assertRaisesRegex(SnapshotIntegrityError, exp_id):
                    self.parent.fork_to(target)
                self.assertEqual(os.listdir(target), [])
                path.write_text(original)

    def test_a_child_checks_its_own_copies(self) -> None:
        child = self.parent.fork_to(self.directory("child"))
        (child.snapshots_root / "exp_0" / MODEL_REL).write_text("forged = True\n")
        with self.assertRaisesRegex(SnapshotIntegrityError, "exp_0"):
            child.restore_snapshot("exp_0")
        self.assertEqual((code(child), self.parent.restore_snapshot("exp_0")[0], code(self.parent)), (SECOND, True, BASELINE))

    def test_a_link_in_a_snapshot_is_a_forgery(self) -> None:
        """It could lead a later rollback of the child back into the parent's files."""
        (self.parent.snapshots_root / "exp_1/forecast_backbones/exp_m6/link.py").symlink_to(self.parent.workspace_root / MODEL_REL)
        target = self.directory("child")
        with self.assertRaisesRegex(SnapshotIntegrityError, "exp_1"):
            self.parent.fork_to(target, target_exp_id="exp_1")
        self.assertEqual(os.listdir(target), [])

    def test_results_of_the_child_do_not_reach_the_parent(self) -> None:
        before = tree_digest(self.parent.workspace_root)
        child = self.parent.fork_to(self.directory("child"))
        child.lineage["exp_1"].l2_metrics["nanwang_short"] = 0.0  # type: ignore[index]
        child.lineage["exp_2"].failure_tag = "X"
        child.diagnoses["exp_0"]["cloudy_ramp_mae"] = 9
        child.diagnoses["exp_3"] = {}
        for call in (patch("x = 3\n"), verify("l1"), verify("l2"), rollback("exp_0")):
            self.assertTrue(run(child, call).ok)
        self.assertEqual((child.used_trials, child.n_l2_runs), (1, 1))
        self.assertEqual((self.parent.used_trials, self.parent.n_l2_runs, self.parent.next_exp_id()), (2, 2, "exp_3"))
        self.assertEqual(self.parent.diagnoses, {"exp_0": {"station": "station_01", "cloudy_ramp_mae": 0.148}})
        self.assertEqual(self.parent.lineage["exp_1"].l2_metrics, {"nanwang_short": 85.1})
        self.assertIsNone(self.parent.lineage["exp_2"].failure_tag)
        self.assertEqual(tree_digest(self.parent.workspace_root), before)

    def test_verifiers_can_be_replaced_or_removed(self) -> None:
        tuner = mock.Mock()
        self.parent.hpo_tuner = tuner
        self.assertIs(self.parent.fork_to(self.directory("a")).hpo_tuner, tuner)
        bare = self.parent.fork_to(self.directory("b"), l1_verifier=None, l2_verifier=None, hpo_tuner=None)
        self.assertEqual((bare.l1_verifier, bare.l2_verifier, bare.hpo_tuner), (None, None, None))
        l2 = mock.Mock(return_value=(True, {"metrics": {}, "delta_gain": 0.5}))
        child = self.parent.fork_to(self.directory("c"), l2_verifier=l2)
        self.assertIs(child.l1_verifier, self.parent.l1_verifier)
        for call in (patch("x = 3\n"), verify("l1"), verify("l2")):  # exp_2 has a score already
            self.assertTrue(run(child, call).ok)
        self.assertEqual(l2.call_args.args, (child.workspace_root, child.lineage["exp_3"]))

    def test_a_diagnosis_callback_of_the_child_fills_only_the_child(self) -> None:
        child = self.parent.fork_to(self.directory("child"))

        def l2(workspace: Path, node: Any) -> Tuple[bool, Dict[str, Any]]:
            child.diagnoses[node.exp_id] = {"summary": {}}
            return True, {"metrics": {}, "delta_gain": 0.0}

        child.l2_verifier = l2
        for call in (patch("x = 3\n"), verify("l1"), verify("l2")):  # exp_2 has a score already
            self.assertTrue(run(child, call).ok)
        self.assertEqual((sorted(child.diagnoses), sorted(self.parent.diagnoses)), (["exp_0", "exp_3"], ["exp_0"]))


# -- environment -------------------------------------------------------------------------------------


class TestPromptHash(unittest.TestCase):
    def test_hash_covers_role_and_content_of_the_first_two_messages(self) -> None:
        messages = [{"role": "system", "content": "a b", "loss_mask": 0}, {"role": "user", "content": "光伏", "loss_mask": 0}]
        canonical = '[{"role":"system","content":"a b"},{"role":"user","content":"光伏"}]'
        expected = "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        self.assertEqual(prompt_sha256(messages), expected)
        self.assertRegex(expected, r"^sha256:[0-9a-f]{64}$")
        self.assertEqual(prompt_sha256([{"content": m["content"], "role": m["role"]} for m in messages] + [act()]), expected)
        self.assertNotEqual(prompt_sha256([messages[0], {"role": "user", "content": "光"}]), expected)

    def test_other_beginnings_are_refused(self) -> None:
        user = {"role": "user", "content": "x"}
        for messages in ([], [user], [user, user], [{"role": "system", "content": "x"}]):
            with self.subTest(messages), self.assertRaises(ValueError):
                prompt_sha256(messages)


class EnvCase(TempCase):
    def start(self, *actions: Dict[str, Any], provider: Any = None, **context: Any) -> SolarEvoEnv:
        ctx = make_context(self.directory("parent"), **{"max_trials": 5, **context})
        env = SolarEvoEnv(ctx, metadata={"episode_id": "root", "station_id": "s1"}, context_provider=provider)
        env.reset()
        for action in actions:
            env.step(act(action))
        return env

    def child(self, env: SolarEvoEnv, name: str = "child", *, fork: Dict[str, Any] = {}, **options: Any) -> SolarEvoEnv:
        return env.fork(env.ctx.fork_to(self.directory(name), **fork), **options)


TRIAL = (patch(FIRST), verify("l1"), verify("l2"))


class TestForkBoundary(EnvCase):
    def test_only_a_running_environment_at_a_clean_boundary_can_be_forked(self) -> None:
        env = SolarEvoEnv(make_context(self.directory("new")))
        with self.assertRaises(RuntimeError):
            env.fork(make_context(self.directory("x")))
        env = self.start(TRIAL[0])
        child_ctx = env.ctx.fork_to(self.directory("child"))
        with self.assertRaisesRegex(RuntimeError, "clean segment boundary"):
            env.fork(child_ctx)
        for action in TRIAL[1:]:
            env.step(act(action))
        child = env.fork(env.ctx.fork_to(self.directory("child_2")))
        self.assertEqual(child.ctx.current_exp_id, "exp_1")
        env.step(act(finish("exp_1")))
        with self.assertRaises(RuntimeError):
            env.fork(env.ctx.fork_to(self.directory("child_3")))

    def test_a_turn_without_a_tool_call_also_counts(self) -> None:
        env = self.start()
        env.step({"role": "assistant", "content": "hm"})
        with self.assertRaisesRegex(RuntimeError, "clean segment boundary"):
            self.child(env)

    def test_contexts_that_do_not_belong_to_the_fork_are_refused(self) -> None:
        env = self.start(*TRIAL)
        with self.assertRaises(ValueError):
            env.fork(env.ctx)
        with self.assertRaisesRegex(ValueError, "exp_1"):
            env.fork(make_context(self.directory("stranger")))


class TestForkedEpisode(EnvCase):
    def test_child_continues_from_the_prompt_of_the_parent(self) -> None:
        env = self.start(*TRIAL)
        child = self.child(env, fork={"max_trials": 4})  # as many as the parent has left
        self.assertEqual(child.messages[0], env.messages[0])
        self.assertEqual(child.messages[1]["content"], env.messages[1]["content"].replace("4/5", "4/4"))
        self.assertIn("exp_1 | exp_0", child.messages[1]["content"])
        self.assertIsNot(child.ctx, env.ctx)

    def test_note_about_a_restored_workspace_is_kept(self) -> None:
        failing = {"l1_verifier": lambda ws, node: (False, {"message": "bad shape"}), "max_l1_retries": 1}
        env = self.start(patch(FIRST), verify("l1"), patch(SECOND), verify("l1"), **failing)
        self.assertIn("Last L1 error: bad shape", env.messages[1]["content"])
        self.assertIn("Last L1 error: bad shape", self.child(env, "same").messages[1]["content"])
        other = self.child(env, "other", fork={"target_exp_id": "exp_1"})
        self.assertNotIn("Last L1 error", other.messages[1]["content"])  # its workspace was not restored to exp_0

    def test_version_forked_from_is_in_the_lineage_table(self) -> None:
        env = self.start(patch(BROKEN), *TRIAL)
        self.assertNotIn("exp_1 | exp_0", env.messages[1]["content"])  # a repaired patch
        child = self.child(env, fork={"target_exp_id": "exp_1"})
        self.assertIn("exp_1 | exp_0", child.messages[1]["content"])

    def test_settings_are_inherited(self) -> None:
        env = SolarEvoEnv(make_context(self.directory("parent")), system_prompt="Be brief.", max_steps=7, max_no_tool_turns=1,
                          include_code_outline=False, metadata={"episode_id": "root", "tags": ["a"]})
        env.reset()
        child = self.child(env, metadata={"episode_id": "leaf"})
        self.assertEqual((child.system_prompt, child.max_steps, child.max_no_tool_turns), ("Be brief.", 7, 1))
        self.assertNotIn("Code outline", child.messages[1]["content"])
        self.assertEqual(child.metadata, {"episode_id": "leaf", "tags": ["a"]})
        child.metadata["tags"].append("b")
        self.assertEqual(env.metadata, {"episode_id": "root", "tags": ["a"]})
        self.assertEqual(self.child(env, "short", max_steps=2).max_steps, 2)

    def test_steps_are_counted_from_the_fork(self) -> None:
        child = self.child(self.start(*TRIAL), max_steps=2)
        self.assertFalse(child.step(act(patch(SECOND)))[2])
        _, _, done, info = child.step(act(verify("l1")))
        self.assertEqual((done, info["termination_reason"]), (True, "max_steps"))

    def test_new_segments_leave_out_the_ancestors(self) -> None:
        env = self.start(*TRIAL)
        self.assertEqual((env.new_segments, len(env.segments)), (env.segments, 1))
        child = self.child(env)
        self.assertEqual((len(child.segments), child.new_segments), (1, ()))
        for action in (patch(SECOND), verify("l1"), verify("l2")):
            child.step(act(action))
        self.assertEqual(([s.exp_id for s in child.segments], [s.exp_id for s in child.new_segments]), (["exp_1", "exp_2"], ["exp_2"]))
        self.assertEqual([s["exp_id"] for s in child.episode_record()["segments"]], ["exp_2"])
        grandchild = self.child(child, "grandchild")
        self.assertEqual((len(grandchild.segments), grandchild.new_segments), (2, ()))

    def test_child_does_not_change_the_parent(self) -> None:
        env = self.start(*TRIAL)
        messages, record = env.messages, env.episode_record()
        child = self.child(env)
        child.segments[0].messages[0]["content"] = "changed"
        child.segments[0].telemetry["trial_kind"] = "changed"
        for action in (patch(SECOND), verify("l1"), verify("l2"), rollback("exp_0"), finish("exp_1")):
            child.step(act(action))
        self.assertEqual((env.messages, env.episode_record()), (messages, record))
        for action in (patch(BROKEN), rollback("exp_0"), finish("exp_1")):  # the parent goes on by itself
            env.step(act(action))
        self.assertEqual(env.episode_record()["termination_reason"], "finish")
        self.assertTrue(child.ctx.lineage["exp_2"].l1_passed)

    def test_reset_of_a_fork_is_refused(self) -> None:
        with self.assertRaises(RuntimeError):
            self.child(self.start()).reset()


class CountingProvider:
    """Every call gives another note; notices calls that overlap."""

    def __init__(self) -> None:
        self.calls, self.active, self.overlaps = 0, 0, 0

    def __call__(self, ctx: ToolContext, segments: Sequence[Any]) -> PromptContext:
        self.active += 1
        self.overlaps += self.active > 1
        self.calls += 1
        note = f"note {self.calls}"
        time.sleep(0.01)
        self.active -= 1
        return PromptContext(notes=[note])


class TestSiblings(EnvCase):
    def siblings(self, env: SolarEvoEnv, count: int = 6, **options: Any) -> List[SolarEvoEnv]:
        start = threading.Barrier(count)

        def fork(index: int) -> SolarEvoEnv:
            start.wait(10)
            return self.child(env, f"sibling_{index}", fork={"max_trials": 1}, **options)

        with ThreadPoolExecutor(count) as pool:
            return list(pool.map(fork, range(count)))

    def test_first_prompt_reuses_the_frozen_context(self) -> None:
        provider = CountingProvider()
        env = self.start(*TRIAL, provider=provider)
        self.assertEqual((provider.calls, list(env.current_prompt_context.notes)), (2, ["note 2"]))
        children = self.siblings(env)
        self.assertEqual(provider.calls, 2)
        self.assertEqual({prompt_sha256(child.messages) for child in children}, {prompt_sha256(children[0].messages)})
        self.assertIn("note 2", children[0].messages[1]["content"])
        self.assertIs(children[0].current_prompt_context, env.current_prompt_context)

    def test_later_segments_ask_the_provider_one_at_a_time(self) -> None:
        provider = CountingProvider()
        children = self.siblings(self.start(provider=provider))

        def trial(child: SolarEvoEnv) -> str:
            for action in TRIAL:
                info = child.step(act(action))[3]
            return re.findall(r"note \d+", info["next_messages"][1]["content"])[0]

        with ThreadPoolExecutor(len(children)) as pool:
            notes = list(pool.map(trial, children))
        self.assertEqual(provider.overlaps, 0)
        self.assertEqual(sorted(notes), [f"note {i}" for i in range(2, 2 + len(children))])

    def test_explicit_context_and_provider(self) -> None:
        env = self.start(provider=CountingProvider())
        fixed = PromptContext(notes=["fixed"])
        provider = CountingProvider()
        both = self.child(env, "both", prompt_context=fixed, context_provider=provider)
        self.assertEqual((both.current_prompt_context, provider.calls), (fixed, 0))
        for action in TRIAL:
            info = both.step(act(action))[3]
        self.assertIn("note 1", info["next_messages"][1]["content"])
        only_context = self.child(env, "context", prompt_context=fixed)
        self.assertIn("fixed", only_context.messages[1]["content"])
        own = CountingProvider()
        only_provider = self.child(env, "provider", context_provider=own)
        self.assertEqual((own.calls, list(only_provider.current_prompt_context.notes)), (1, ["note 1"]))

    def test_siblings_see_the_same_papers(self) -> None:
        source = self.tmp / "papers.jsonl"
        source.write_text("".join(json.dumps(paper) + "\n" for paper in PAPERS), encoding="utf-8")
        build_kb([source], self.tmp / "kb")
        kb = PaperKB(self.tmp / "kb")
        self.addCleanup(kb.close)
        hints = PaSaHints(kb, outcomes="off")
        diagnoses = {"exp_0": {"summary": with_regime("cloudy_ramp", ramp_lag_steps=3, shift_share_pct=40)}}
        env = self.start(provider=ResearchContext(hints=hints), diagnoses=diagnoses)
        shown = list(hints._shown)
        self.assertTrue(shown)
        with mock.patch.object(hints, "request", wraps=hints.request) as request:
            children = self.siblings(env)
        request.assert_not_called()
        self.assertEqual((hints._shown, hints._answered), (shown, 1))
        self.assertEqual(len({prompt_sha256(child.messages) for child in children}), 1)
        self.assertIn("<external_hints>", children[0].messages[1]["content"])
        children[0].step(act(patch()))
        children[0].abort("stop")
        meta = children[0].episode_record()["segments"][0]["external_hints_meta"]
        self.assertEqual([item["id"] for item in meta["items"]], shown)


if __name__ == "__main__":
    unittest.main()
