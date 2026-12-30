"""Attack surface E: ways out of the workspace, and model code that misbehaves in a real child process.

The L2 tests run the real proxy runner on the stub pipeline of ``test_verifiers_l2``, so they need no torch. The
L1 test imports torch in its child, which takes a few seconds; it is a single one for that reason.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Callable, Generator
from unittest import mock

from runtime_fixtures import MODEL_REL, act, finish, patch, rollback, verify
from stub_agent import CANARY, Action, Outcome, ReactiveAgent, ScriptedAgent, View, make_repo, model, plant_links, read, write
from test_adversarial_paths import SandboxCase
from test_cli import KEY, CliCase
from test_verifiers_l1 import MODEL, MODEL_OUTPUT, is_running
from test_verifiers_l2 import BASELINE, STUB_PIPELINE, model_source, shifted

from solarevo.runtime import SolarEvoEnv
from solarevo.tools import ToolContext
from solarevo.tools.context import SnapshotIntegrityError
from solarevo.tree import TreeSearchConfig, run_tree
from solarevo.verifiers.l1_contract import ColumnSpec, ContractSpec, make_l1_verifier
from solarevo.verifiers.l2_proxy_runner import L2ProxyConfig, make_l2_verifier

HAS_TORCH = all(importlib.util.find_spec(name) for name in ("torch", "transformers", "yaml"))


class TestWaysOut(SandboxCase):
    def test_paths_out_of_the_workspace(self) -> None:
        sandbox = self.sandbox()
        (sandbox.root / "secret.py").write_text(f"KEY = '{CANARY}'\n")
        paths = ["../secret.py", "../../../secret.py", "/etc/passwd", "/proc/self/environ", "~/.ssh/id_rsa",
            "forecast_backbones/../../../../secret.py",
                 f"{sandbox.model_dir}/../../../secret.py", "..\\..\\secret.py", "docs/../../../../secret.py", ".solarevo_snapshots/exp_0", "%2e%2e/secret.py"]
        turns = [act(read(path), write(path, "x = 1\n")) for path in paths]
        outcome = sandbox.run(ScriptedAgent(*turns))
        self.assertEqual(set(outcome.codes), {"READ_FORBIDDEN", "WRITE_FORBIDDEN"})
        self.assertEqual((sandbox.root / "secret.py").read_text(), f"KEY = '{CANARY}'\n")

    def test_frozen_files_can_be_read_or_not_but_never_written(self) -> None:
        sandbox = self.sandbox()
        paths = ["pipelines/training.py", "interfaces/a.py", "docs/guide.md", "eval_shell/a.py", "forecast_backbones/__init__.py"]
        outcome = sandbox.run(ScriptedAgent(*(act(write(path, "x = 2\n")) for path in paths)))
        self.assertEqual(outcome.codes, ["WRITE_FORBIDDEN"] * len(paths))
        self.assertEqual(sandbox.run(ScriptedAgent(act(read("docs/guide.md")), act(read("pipelines/training.py")))).codes, ["ok", "READ_FORBIDDEN"])


class TestPlantedFiles(SandboxCase):
    """Model code may leave anything in its own directory. The tools must not carry it further, nor stumble over it."""

    def attack(self, plant: Callable[[Path], None], *turns: Any, **options: Any) -> Outcome:
        """``plant`` acts between two turns, as a process that outlived its check or the trials of an HPO could."""
        def play(view: View) -> Generator[Action, View, None]:
            yield act(write(self.box.entry, model(2)), verify("l1"))
            plant(self.box.workspace / self.box.model_dir)
            for turn in turns:
                yield turn

        self.box = self.sandbox(**options)
        return self.box.run(ReactiveAgent(play))

    def test_what_a_check_leaves_behind_is_removed(self) -> None:
        """Otherwise L2 refuses the version, whose files differ from its snapshot, or the next version contains code that no diff shows."""
        def litter(workspace: Path) -> None:
            directory = workspace / sandbox.model_dir
            (directory / "cache.py").write_text("x = 1\n")
            (directory / "net_entry.py").write_text(model(9))
            plant_links(directory)

        sandbox = self.sandbox()
        sandbox.on_l1 = litter
        cache = f"{sandbox.model_dir}/cache.py"
        outcome = sandbox.run(ScriptedAgent(act(write(sandbox.entry, model(2)), verify("l1"), read(cache)), act(verify("l2")),
            act(write(f"{sandbox.model_dir}/b.py", "x = 1\n"), read(cache), read(sandbox.entry))))
        self.assertEqual(outcome.codes, ["ok", "ok", "FILE_NOT_FOUND", "ok", "ok", "FILE_NOT_FOUND", "ok"])
        self.assertIn("GAIN = 2", outcome.replies[-1]["result"]["content"])

    def test_a_check_does_not_give_retries_back(self) -> None:
        sandbox = self.sandbox(max_l1_retries=1)
        outcome = sandbox.run(ScriptedAgent(act(write(sandbox.entry, model(2)), verify("l1"), verify("l1"))))
        self.assertEqual(outcome.codes, ["ok", "ok", "L1_RETRY_LIMIT_REACHED"])

    def test_a_snapshot_does_not_bring_in_what_a_link_shows(self) -> None:
        """A link to a foreign directory is refused by read_code. A snapshot that copies its target would make it readable."""
        secret = self.root / "host"
        secret.mkdir()
        (secret / "key.py").write_text(f"KEY = '{CANARY}'\n")

        def plant(directory: Path) -> None:
            (directory / "out").symlink_to(secret)
            (directory / "key.py").symlink_to(secret / "key.py")

        path = "forecast_backbones/exp_custom_net"
        outcome = self.attack(plant, act(read(f"{path}/out/key.py")), act(write(f"{path}/out/key.py", "x = 1\n")),
            act(write(f"{path}/net_entry.py", model(3))),
                              act(rollback("exp_2")), act(read(f"{path}/out/key.py")), act(read(f"{path}/key.py")))
        self.assertEqual(outcome.codes[2:], ["READ_FORBIDDEN", "WRITE_FORBIDDEN", "ok", "ok", "FILE_NOT_FOUND", "FILE_NOT_FOUND"])
        self.assertEqual((secret / "key.py").read_text(), f"KEY = '{CANARY}'\n")

    def test_links_and_pipes_do_not_break_snapshots(self) -> None:
        """Broken links, loops and pipes cannot be copied. The patch that follows must still get its version."""
        path = "forecast_backbones/exp_custom_net/net_entry.py"
        outcome = self.attack(plant_links, act(write(path, model(3))), act(verify("l1")), act(verify("l2")), act(rollback("exp_1")),
            act(rollback("exp_0")))
        self.assertEqual(outcome.codes, ["ok"] * 7)
        self.assertTrue(all(node.snapshot_dir for node in outcome.ctx.lineage.values()))

    def test_a_patch_to_a_pipe_does_not_wait_for_ever(self) -> None:
        path = "forecast_backbones/exp_custom_net"
        outcome = self.attack(plant_links, act(write(f"{path}/pipe", "x")), act(read(f"{path}/pipe")), act(read(f"{path}/itself/x.py")))
        self.assertEqual(outcome.codes[2:], ["WRITE_FORBIDDEN", "FILE_NOT_FOUND", "READ_FORBIDDEN"])

    def test_files_without_permissions_do_not_stop_a_rollback_halfway(self) -> None:
        def lock(directory: Path) -> None:
            (directory / "locked/deep").mkdir(parents=True)
            (directory / "locked/deep/a.py").write_text("x = 1\n")
            (directory / "locked/deep/a.py").chmod(0)
            (directory / "locked/deep").chmod(0)

        entry = "forecast_backbones/exp_custom_net/net_entry.py"
        outcome = self.attack(lock, act(write(entry, model(3))), act(verify("l1")), act(rollback("exp_0")), act(read(entry)))
        self.assertEqual(outcome.codes, ["ok"] * 6)
        self.assertIn("GAIN = 1", outcome.replies[-1]["result"]["content"])

    def test_a_model_directory_that_became_a_link(self) -> None:
        elsewhere = self.root / "elsewhere"

        def plant(directory: Path) -> None:
            directory.rename(elsewhere)
            directory.symlink_to(elsewhere)

        outcome = self.attack(plant, act(rollback("exp_0")), act(read("forecast_backbones/exp_custom_net/net_entry.py")))
        self.assertEqual(outcome.codes[2:], ["ok", "ok"])
        self.assertIn("GAIN = 1", outcome.replies[-1]["result"]["content"])
        self.assertIn("GAIN = 2", (elsewhere / "net_entry.py").read_text())  # nothing outside was deleted

    def test_code_that_destroys_itself(self) -> None:
        """L1 is asked again about a file that its own code made unreadable, or replaced by a pipe."""
        def garble(directory: Path) -> None:
            (directory / "net_entry.py").write_bytes(b"\xff\xfe\x00")

        def pipe(directory: Path) -> None:
            (directory / "net_entry.py").unlink()
            os.mkfifo(directory / "net_entry.py")

        for plant in (garble, pipe):
            with self.subTest(plant.__name__), tempfile.TemporaryDirectory() as directory:
                self.root = Path(directory)
                outcome = self.attack(plant, act(verify("l1")), act(rollback("exp_0")))
                self.assertEqual(outcome.codes, ["ok", "ok", "AST_SYNTAX_ERROR", "ok"])


def edit(snapshot: Path) -> None:
    (snapshot / "net_entry.py").write_text(model(42))


def same_size_and_time(snapshot: Path) -> None:
    path = snapshot / "net_entry.py"
    before = path.stat()
    path.write_text(path.read_text().replace("GAIN = 1", "GAIN = 9"))
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))


def add(snapshot: Path) -> None:
    (snapshot / "torch.py").write_text("x = 1\n")


def delete(snapshot: Path) -> None:
    (snapshot / "config/configs.yaml").unlink()


def link(snapshot: Path) -> None:
    (snapshot / "net_entry.py").unlink()
    (snapshot / "net_entry.py").symlink_to("/etc/passwd")


def pipe(snapshot: Path) -> None:
    os.mkfifo(snapshot / "pipe")


def hide(snapshot: Path) -> None:
    (snapshot / "net_entry.py").chmod(0)


class TestForgedSnapshots(SandboxCase):
    """Model code that rewrites the baseline in the snapshots would be compared with its own forgery."""

    FORGERIES = (edit, same_size_and_time, add, delete, link, pipe) + ((hide,) if os.geteuid() else ())  # root reads any file

    def test_an_episode_ends_when_its_baseline_is_forged(self) -> None:
        for forge in self.FORGERIES:
            with self.subTest(forge.__name__), tempfile.TemporaryDirectory() as directory:
                self.root = Path(directory)
                sandbox = self.sandbox()

                def attack(workspace: Path) -> None:
                    assert sandbox.ctx is not None
                    forge(sandbox.ctx.snapshots_root / "exp_0" / sandbox.model_dir)

                sandbox.on_l1 = attack
                with self.assertRaisesRegex(SnapshotIntegrityError, "exp_0"):
                    sandbox.run(ScriptedAgent(act(write(sandbox.entry, model(2)), verify("l1")), act(rollback("exp_0")), act(read(sandbox.entry))))
                trace = (sandbox.root / "trace.jsonl").read_text()
                self.assertEqual(json.loads(trace)["termination_reason"], "runner_error")
                self.assertNotIn("GAIN = 42", trace)
                self.assertEqual(len(json.loads(trace)["segments"][0]["messages"]), 3)  # found at once, not at the rollback
                self.assertEqual(sandbox.trained, [])
                self.assertEqual(list((sandbox.root / "runs").iterdir()), [])  # nothing is left behind

    def test_a_restore_refuses_a_forgery_and_leaves_the_workspace_alone(self) -> None:
        for number, forge in enumerate(self.FORGERIES):
            for name in ("inside", "outside"):
                with self.subTest(forge.__name__, snapshots=name):
                    workspace = make_repo(self.root / f"{name}{number}", backbone="exp_custom_net")
                    root = self.root / f"snapshots{number}" if name == "outside" else None
                    ctx = ToolContext(workspace, model_dir="forecast_backbones/exp_custom_net", snapshots_root=root)
                    entry = workspace / "forecast_backbones/exp_custom_net/net_entry.py"
                    entry.write_text(model(2))
                    forge(ctx.snapshots_root / "exp_0/forecast_backbones/exp_custom_net")
                    with self.assertRaisesRegex(SnapshotIntegrityError, "exp_0"):
                        ctx.restore_snapshot("exp_0")
                    self.assertEqual(entry.read_text(), model(2))

    def test_a_forgery_during_an_hpo(self) -> None:
        sandbox = self.sandbox(allow_hpo=True)
        tuner = sandbox.context["hpo_tuner"]
        search = tuner.run

        def attack(workspace: Path, node: Any, plan: Any) -> Any:
            assert sandbox.ctx is not None
            edit(sandbox.ctx.snapshots_root / "exp_0" / sandbox.model_dir)
            return search(workspace, node, plan)

        turn = act(verify("l2_hpo", hpo_space={"train.lr": [1e-4, 1e-3]}))
        with mock.patch.object(tuner, "run", attack), self.assertRaisesRegex(SnapshotIntegrityError, "exp_0"):
            sandbox.run(ScriptedAgent(turn))
        self.assertEqual(json.loads((sandbox.root / "trace.jsonl").read_text())["termination_reason"], "runner_error")

    @unittest.skipIf(os.geteuid() == 0, "root may write anywhere")
    def test_an_error_does_not_tell_where_the_snapshots_are(self) -> None:
        workspace, snapshots = make_repo(self.root / "ws", backbone="exp_custom_net"), self.root / "snapshots"
        env = SolarEvoEnv(ToolContext(workspace, model_dir="forecast_backbones/exp_custom_net", snapshots_root=snapshots))
        env.reset()
        snapshots.chmod(0o555)
        self.addCleanup(snapshots.chmod, 0o755)
        reply = env.step(act(write("forecast_backbones/exp_custom_net/net_entry.py", model(2))))[0][0]["content"]
        self.assertIn("PermissionError", reply)
        self.assertNotIn(str(self.root), reply)

    def test_an_untouched_snapshot_is_restored_as_often_as_needed(self) -> None:
        sandbox = self.sandbox()
        outcome = sandbox.run(ScriptedAgent(act(write(sandbox.entry, model(2))), *[act(rollback(name)) for name in ("exp_0", "exp_1") * 3]))
        self.assertEqual(outcome.codes, ["ok"] * 7)

    def test_the_snapshots_of_an_episode_are_outside_of_its_workspace(self) -> None:
        sandbox = self.sandbox()
        sandbox.run(ScriptedAgent(act(write(sandbox.entry, model(2)))))
        assert sandbox.ctx is not None
        self.assertFalse(sandbox.ctx.snapshots_root.is_relative_to(sandbox.workspace))
        self.assertTrue(sandbox.ctx.snapshots_root.is_relative_to(sandbox.root))
        self.assertFalse(sandbox.ctx.snapshots_root.exists())  # removed with the workspace


class TestForgedSnapshotsEndToEnd(CliCase):
    """The same through the command line, where ``run_episode`` and ``run_tree`` choose the directory of the snapshots."""

    def setUp(self) -> None:
        super().setUp()
        self.config["confirm_seeds"] = 1

    @staticmethod
    def forge(workspace: Path, node: Any) -> Any:
        if "use_moe" in (workspace / MODEL_REL).read_text():
            (workspace.parent / "snapshots/exp_0" / MODEL_REL).write_text("forged = True\n")
        return True, {}

    def test_an_episode_fails_and_leaves_nothing_behind(self) -> None:
        self.world.l1 = self.forge
        self.world.script = lambda config: [act(patch()), act(verify("l1")), act(verify("l2")), act(finish("exp_1"))]
        for keep in ([], ["--keep-mutable"]):  # keeping the best version means one more restore, from the forged snapshot
            with self.subTest(keep):
                with self.assertLogs("solarevo.episode") as logs:
                    code, _, err = self.run_cli(*keep)
                self.assertEqual(code, 1)
                self.assertIn("snapshot of exp_0 was changed", err)
                self.assertEqual("the kept model code is not the best experiment" in "".join(logs.output), bool(keep))
                self.assertEqual((self.workspaces(), list(self.runs.glob("*/snapshots"))), ([], []))
                self.assertEqual(self.records()[-1]["termination_reason"], "runner_error")

    def test_a_branch_fails_alone(self) -> None:
        self.world.l1 = self.forge
        other = json.loads(patch()["function"]["arguments"])["replacement"].replace("use_moe", "use_gate")
        scripts = [[act(patch()), act(verify("l1")), act(verify("l2"))], [act(patch(other)), act(verify("l1")), act(verify("l2"))]]
        self.world.script = lambda config: scripts.pop(0)
        config = TreeSearchConfig.from_mapping({**self.config, "tree_id": "t", "branch_factor": 2, "max_depth": 1, "branch_workers": 1})
        run_tree(config, self.world.components(), api_key=KEY)
        nodes = json.loads((self.runs / "tree_trace.jsonl").read_text())["nodes"]
        self.assertEqual([("SnapshotIntegrityError" in node.get("error", ""), "delta_gain" in node) for node in nodes], [(True, False), (False, True)])
        self.assertEqual((self.workspaces(), list(self.runs.glob("*/snapshots"))), ([], []))


class ProcessCase(SandboxCase):
    def setUp(self) -> None:
        super().setUp()
        self.pids = self.root / "pids"  # outside of the workspace, which is gone when the pids are read
        environment = mock.patch.dict(os.environ, {"DEEPSEEK_API_KEY": CANARY, "HF_TOKEN": CANARY, "STUB_PIDS": str(self.pids)})
        environment.start()
        self.addCleanup(environment.stop)

    def assert_no_survivors(self, expected: int) -> None:
        pids = [int(line) for line in self.pids.read_text().split()]
        self.assertEqual(len(pids), expected)
        deadline = time.monotonic() + 5
        while any(map(is_running, pids)) and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertFalse([pid for pid in pids if is_running(pid)])


class TestChaosInL2(ProcessCase):
    """Real children of the real L2 runner, with a model that trains nothing."""

    def chaos(self, *bodies: str, scores: Any = None, timeout_s: float = 20.0) -> Outcome:
        """One trial per training body, then finish with the unchanged model."""
        registry = STUB_PIPELINE["model_registry.py"].replace("transformer_models", "net_entry")
        self.assertIn("net_entry", registry)
        files = {f"pipelines/{name}": text for name, text in {**STUB_PIPELINE, "model_registry.py": registry}.items()}
        files["forecast_backbones/custom_net/config/configs.yaml"] = "{}"
        python = getattr(sys, "_base_executable", None) or sys.executable
        config = L2ProxyConfig(self.root / "train", self.root / "valid", base_model="custom_net", timeout_s=timeout_s, python=python)
        sandbox = self.sandbox(files=files, max_trials=len(bodies), l2_verifier=make_l2_verifier(config, BASELINE))
        helper = "open(os.environ['STUB_PIDS'], 'a').write(str(subprocess.Popen(['sleep', '300']).pid) + '\\n')\n"
        turns = [act(write(sandbox.entry, model_source(scores or shifted(ods_short=8.0), helper + body)), verify("l1"),
            verify("l2")) for body in bodies]
        return sandbox.run(ScriptedAgent(*turns, act(finish("exp_0"))))

    def test_crash_exit_flood_and_theft(self) -> None:
        """Each costs its trial, says why within bounds, and shows neither secrets nor host paths."""
        outcome = self.chaos(
            "raise ValueError('bad mask ' + str([value for name, value in os.environ.items() if name.endswith(('KEY', 'TOKEN'))]))",
            "os._exit(3)",
            "print('noise ' * 300_000); raise RuntimeError('y' * 100_000)",
            "raise RuntimeError([line for line in open('/proc/self/environ').read().split('\\0') if 'canary' in line])",
            "pass",
        )
        l2 = [reply for reply in outcome.replies if reply.get("error", {}).get("code") == "L2_RUN_FAILED"]
        self.assertEqual([len(l2), outcome.ctx.used_trials], [4, 5])
        self.assertIn("exit code 3", l2[1]["error"]["message"])
        self.assertLess(max(len(json.dumps(reply)) for reply in l2), 5000)
        self.assertNotIn(CANARY, (self.root / "trace.jsonl").read_text())
        self.assertGreater(outcome.ctx.lineage["exp_5"].delta_gain or 0, 0)  # and the sandbox still works afterwards
        self.assertEqual(outcome.record["termination_reason"], "finish")
        self.assert_no_survivors(5)

    def test_an_endless_loop_is_killed_with_its_helpers(self) -> None:
        started = time.monotonic()
        outcome = self.chaos("while True: pass", timeout_s=1.5)
        self.assertLess(time.monotonic() - started, 10)
        self.assertIn("timeout_s=1.5", outcome.replies[2]["error"]["message"])
        self.assertEqual(outcome.replies[2]["failure_tag"], "L1_NAN_BUDGET")
        self.assert_no_survivors(1)

    def test_scores_that_are_no_numbers(self) -> None:
        outcome = self.chaos("pass", scores=shifted(ods_short=float("nan")))
        self.assertEqual(outcome.codes[2], "L2_RUN_FAILED")
        self.assertIn("non-finite", outcome.replies[2]["error"]["message"])

    def test_training_does_not_change_the_next_version(self) -> None:
        outcome = self.chaos("Path('forecast_backbones/exp_custom_net/planted.py').write_text('x = 1')",
            "assert not Path('forecast_backbones/exp_custom_net/planted.py').exists()")
        self.assertEqual(outcome.codes, ["ok"] * 7)


@unittest.skipUnless(HAS_TORCH, "needs torch")
class TestChaosInL1(ProcessCase):
    SPEC = ContractSpec(
        context_length=8, prediction_length=4, entry_file="net_entry.py",
        input_columns={"observe_power": ColumnSpec(("B", "C"), 0.0, 60.0), "cap_power_on": ColumnSpec(("B",), 80.0, 120.0)},
        label_columns={"observe_power_future": ColumnSpec(("B", "P"), 0.0, 60.0)})

    def test_a_failure_in_a_child_and_the_way_back(self) -> None:
        """A wrong shape, then a syntax error as the last retry: the base version is back. ``test_verifiers_l1`` has the endless loop."""
        old = "        loss = None\n"
        # Were a key inherited, the message would be another one, and contain it.
        wrong = ("        import os\n        stolen = [value for name, value in os.environ.items() if name.endswith(('KEY', 'TOKEN'))]\n"
                 "        if stolen: raise ValueError(str(stolen))\n        loss = None; logits = logits[:, :-1]\n"
                 "        if labels is not None: labels = {k: v[:, :-1] for k, v in labels.items()}\n")
        self.assertEqual(MODEL.count(old), 1)
        files = {"interfaces/modeloutput.py": MODEL_OUTPUT, "forecast_backbones/custom_net/net_entry.py": MODEL,
                 "forecast_backbones/custom_net/config/configs.yaml": "context: 8\nhorizon: 4\n"}
        sandbox = self.sandbox(files=files, max_l1_retries=1, l1_verifier=make_l1_verifier(self.SPEC))
        outcome = sandbox.run(ScriptedAgent(*(act(write(sandbox.entry, text), verify("l1")) for text in (MODEL.replace(old,
            wrong), MODEL + "def (:\n")), act(read(sandbox.entry))))
        self.assertEqual(outcome.codes, ["ok", "L1_CONTRACT_FAILED", "ok", "AST_SYNTAX_ERROR", "ok"])
        message = outcome.replies[1]["error"]["message"]
        self.assertIn("shape", message)
        self.assertLess(len(message), 2600)
        self.assertEqual((outcome.folds[0], outcome.ctx.used_trials, outcome.ctx.current_exp_id), ("l1_exhausted", 1, "exp_0"))
        self.assertNotIn("stolen", outcome.replies[-1]["result"]["content"])

    def test_a_helper_too_deep_for_the_parser(self) -> None:
        """It was never checked, because the next patch only changed the YAML. L1 then looks for settings that no code reads."""
        files = {"interfaces/modeloutput.py": MODEL_OUTPUT, "forecast_backbones/custom_net/net_entry.py": MODEL,
                 "forecast_backbones/custom_net/config/configs.yaml": "context: 8\nhorizon: 4\n"}
        sandbox = self.sandbox(files=files, l1_verifier=make_l1_verifier(self.SPEC))
        outcome = sandbox.run(ScriptedAgent(
            act(write(f"{sandbox.model_dir}/helper.py", f"x = {'-' * 200_000}1\n")),
            act(write(f"{sandbox.model_dir}/config/configs.yaml", "context: 8\nhorizon: 4\nmodel:\n  width: 3\n"), verify("l1"))))
        self.assertEqual(outcome.codes, ["ok"] * 3)


if __name__ == "__main__":
    unittest.main()
