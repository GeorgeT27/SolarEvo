"""Unit tests for per-episode workspaces and the exp_0 baseline cache (no torch required)."""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any, Dict
from unittest import mock

from solarevo.tools import ToolContext, ToolRegistry
from solarevo.verifiers import workspace as workspace_module
from solarevo.verifiers.workspace import (
    BaselineCache,
    FrozenIntegrityError,
    WorkspaceError,
    WorkspaceManager,
)

REAL_REPO = Path(
    os.environ.get("SOLAREVO_TARGET_REPO", Path(__file__).resolve().parents[2] / "nextgenpvforecast")
)
MODEL_REL = "forecast_backbones/exp_m6/transformer_models.py"
METRICS = {"ods_ultra_short": 91.5, "ods_short": 83.25, "nanwang_ultra_short": None, "nanwang_short": 84.0}
DIAGNOSIS = {"station": "站点_01", "regime_error": {"cloudy_ramp_mae": 0.148}}


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def make_source(root: Path) -> Path:
    write(root / "pipelines/__init__.py", "")
    write(
        root / "pipelines/registry.py",
        "from pathlib import Path\nimport importlib\nROOT = Path(__file__).resolve().parents[1]\n"
        "def value(name):\n    return importlib.import_module(f'forecast_backbones.{name}.transformer_models').VALUE\n",
    )
    write(root / "pipelines/evaluation_metrics.py", "SCORE = 1\n")
    write(root / "pipelines/__pycache__/registry.cpython-312.pyc", "stale")
    write(root / "interfaces/modeloutput.py", "class Output:\n    pass\n")
    write(root / "docs/CONTRACT.md", "# Contract\n")
    write(root / "eval_shell/example.yaml", "a: 1\n")
    write(root / "train_shell/cli.py", "# cli\n")
    write(root / "forecast_backbones/m6/transformer_models.py", "VALUE = 'source'\n")
    write(root / "forecast_backbones/m6/config/configs.yaml", "d_model: 8\n")
    write(root / "forecast_backbones/m8/station_meta.csv", "s,1\n")
    write(root / ".git/config", "[core]\n")
    return root


def tree_digest(root: Path) -> str:
    """Hash names, types, modes, mtimes and contents, without following links."""
    digest = hashlib.sha256()
    for directory, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in sorted(dirnames + filenames):
            path = Path(directory) / name
            stat = path.lstat()
            digest.update(f"{path.relative_to(root)}|{stat.st_mode}|{stat.st_mtime_ns}|".encode())
            if path.is_symlink():
                digest.update(os.readlink(path).encode())
            elif path.is_file():
                digest.update(path.read_bytes())
    return digest.hexdigest()


def run_python(workspace: Path, code: str) -> str:
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(workspace)}
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=workspace, env=env, capture_output=True, text=True, timeout=60
    )
    if done.returncode:
        raise AssertionError(done.stderr)
    return done.stdout.strip()


def patch_model(registry: ToolRegistry, value: str) -> str:
    response = registry.dispatch(
        "apply_patch",
        {
            "file_path": MODEL_REL,
            "mode": "write_file",
            "action_type": "Follow-up",
            "hypothesis": "Change the constant to observe which code is imported.",
            "replacement": f"VALUE = '{value}'\n",
        },
    )
    assert response.ok, response.to_dict()
    return registry.ctx.current_exp_id


class TempDirCase(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name).resolve()


class TestWorkspaceManager(TempDirCase):
    def setUp(self) -> None:
        super().setUp()
        self.source = make_source(self.tmp / "source")
        self.runs = self.tmp / "runs"
        self.manager = WorkspaceManager(self.source, self.runs)

    def test_layout_is_real_copies_plus_relative_alias(self) -> None:
        ws = self.manager.create("ep_1")
        self.assertEqual(ws, self.runs / "ep_1" / "workspace")
        for name in ("pipelines", "interfaces", "docs", "eval_shell", "train_shell"):
            self.assertTrue((ws / name).is_dir())
            self.assertFalse((ws / name).is_symlink())
        self.assertEqual(os.readlink(ws / "forecast_backbones/m6"), "exp_m6")
        self.assertFalse((ws / "forecast_backbones/exp_m6").is_symlink())
        self.assertEqual(sorted(os.listdir(ws / "forecast_backbones")), ["exp_m6", "m6"])
        self.assertEqual(list(ws.rglob("__pycache__")) + list(ws.rglob(".git")), [])

    def test_concurrent_workspaces_are_isolated_and_source_is_untouched(self) -> None:
        before = tree_digest(self.source)
        created: Dict[str, Path] = {}
        barrier = threading.Barrier(2)

        def episode(name: str) -> None:
            barrier.wait()
            created[name] = self.manager.create(name)
            patch_model(ToolRegistry(ToolContext(created[name])), name)

        threads = [threading.Thread(target=episode, args=(name,)) for name in ("a", "b")]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        for name in ("a", "b"):
            self.assertEqual((created[name] / MODEL_REL).read_text(encoding="utf-8"), f"VALUE = '{name}'\n")
        self.manager.cleanup(created["a"])
        self.assertFalse(created["a"].exists())
        self.assertTrue((created["b"] / MODEL_REL).exists())
        self.manager.cleanup(created["b"])
        self.assertEqual(tree_digest(self.source), before)

    def test_alias_runs_patched_code_also_after_rollback(self) -> None:
        with self.manager.session() as ws:
            registry = ToolRegistry(ToolContext(ws))
            code = "from pipelines import registry as r; print(r.ROOT, r.value('m6'))"
            self.assertEqual(run_python(ws, code), f"{ws} source")
            first = patch_model(registry, "one")
            patch_model(registry, "two")
            self.assertEqual(run_python(ws, code), f"{ws} two")
            ok = registry.dispatch(
                "rollback_or_finish", {"mode": "rollback", "target_exp_id": first, "summary": "Revert."}
            )
            self.assertTrue(ok.ok, ok.to_dict())
            self.assertEqual(run_python(ws, code), f"{ws} one")
            self.manager.verify_frozen(ws)

    def test_read_code_reaches_frozen_docs_and_interfaces_but_cannot_write_them(self) -> None:
        with self.manager.session() as ws:
            registry = ToolRegistry(ToolContext(ws))
            for path in ("interfaces/modeloutput.py", "docs/CONTRACT.md", "forecast_backbones/m6/config/configs.yaml"):
                response = registry.dispatch("read_code", {"path": path, "start_line": 1, "end_line": 5})
                self.assertTrue(response.ok, response.to_dict())
            _, error = registry.ctx.resolve_safe_path("pipelines/registry.py", for_write=True)
            self.assertIsNotNone(error)

    def test_episode_ids(self) -> None:
        first = self.manager.create("ep_1")
        write(first / MODEL_REL, "KEEP = 1\n")
        with self.assertRaises(WorkspaceError):
            self.manager.create("ep_1")
        self.assertEqual((first / MODEL_REL).read_text(encoding="utf-8"), "KEEP = 1\n")
        (self.runs / "foreign").mkdir()
        with self.assertRaises(WorkspaceError):
            self.manager.create("foreign")
        self.assertNotEqual(self.manager.create(), self.manager.create())
        for bad in ("", "..", "a/b", "/abs", ".hidden"):
            with self.subTest(bad), self.assertRaises(ValueError):
                self.manager.create(bad)

    def test_invalid_configuration_is_rejected(self) -> None:
        inside_link = self.tmp / "link"
        inside_link.symlink_to(self.source, target_is_directory=True)
        for runs in (self.source, self.source / "runs", inside_link / "runs"):
            with self.subTest(runs), self.assertRaises(ValueError):
                WorkspaceManager(self.source, runs)
        self.assertFalse((self.source / "runs").exists())
        for kwargs in (
            {"base_model": "missing"},
            {"base_model": "../m6"},
            {"base_model": "exp_m6"},
            {"frozen_dirs": ("missing",)},
            {"frozen_dirs": ("../runs",)},
            {"frozen_dirs": ("forecast_backbones/m6",)},
            {"external_links": {"data": self.tmp / "missing"}},
            {"external_links": {"../data": self.tmp}},
            {"external_links": {"pipelines": self.tmp}},
            {"external_links": {"pipelines/data": self.tmp}},
            {"external_links": {"forecast_backbones/exp_m6/w": self.tmp}},
        ):
            with self.subTest(kwargs), self.assertRaises(ValueError):
                WorkspaceManager(self.source, self.runs, **kwargs)

    def test_sibling_backbone_can_be_added_as_frozen(self) -> None:
        manager = WorkspaceManager(self.source, self.runs, frozen_dirs=("pipelines", "forecast_backbones/m8"))
        with manager.session() as ws:
            self.assertTrue((ws / "forecast_backbones/m8/station_meta.csv").is_file())
            self.assertFalse((ws / "docs").exists())

    def test_source_symlinks(self) -> None:
        secret = write(self.tmp / "outside/secret.py", "SECRET = 1\n")
        model = self.source / "forecast_backbones/m6"
        (model / "leak.py").symlink_to(secret)
        (model / "leak_dir").symlink_to(secret.parent, target_is_directory=True)
        (model / "git_link").symlink_to(self.source / ".git", target_is_directory=True)
        (model / "loop").symlink_to(model, target_is_directory=True)
        (model / "broken").symlink_to(self.source / "nope")
        (model / "inner.py").symlink_to(self.source / "interfaces/modeloutput.py")
        with self.manager.session() as ws:
            copy = ws / "forecast_backbones/exp_m6"
            self.assertEqual(sorted(os.listdir(copy)), ["config", "inner.py", "transformer_models.py"])
            self.assertFalse((copy / "inner.py").is_symlink())

    def test_failed_build_leaves_nothing_behind(self) -> None:
        real_copy = workspace_module.shutil.copy2

        def flaky(src: Any, dst: Any, **kwargs: Any) -> Any:
            if Path(src).name == "transformer_models.py":
                raise OSError("disk full")
            return real_copy(src, dst, **kwargs)

        with mock.patch.object(workspace_module.shutil, "copy2", flaky), self.assertRaises(OSError):
            self.manager.create("ep_1")
        self.assertEqual(os.listdir(self.runs), [])
        self.manager.create("ep_1")

    def test_cleanup_never_follows_links(self) -> None:
        data = self.tmp / "data"
        write(data / "train.parquet", "rows")
        manager = WorkspaceManager(self.source, self.runs, external_links={"datasets": data})
        before = tree_digest(self.source), tree_digest(data)
        with manager.session() as ws:
            self.assertEqual((ws / "datasets/train.parquet").read_text(encoding="utf-8"), "rows")
            # Links planted by model code must be unlinked, not followed.
            (ws / "forecast_backbones/exp_m6/evil").symlink_to(self.source, target_is_directory=True)
            (ws / "evil_data").symlink_to(data, target_is_directory=True)
            locked = ws / "locked"
            write(locked / "file", "x")
            locked.chmod(0o500)
        self.assertFalse((self.runs / ws.parent.name).exists())
        self.assertEqual((tree_digest(self.source), tree_digest(data)), before)

    def test_cleanup_refuses_what_it_did_not_create(self) -> None:
        foreign = self.runs / "foreign" / "workspace"
        write(foreign / "file", "x")
        ws = self.manager.create("ep_1")
        for path in (foreign, self.source, self.runs, ws.parent, ws / "pipelines"):
            with self.subTest(path), self.assertRaises(WorkspaceError):
                self.manager.cleanup(path)
        self.assertTrue((foreign / "file").exists())
        with self.assertRaises(WorkspaceError):
            WorkspaceManager(self.source, self.runs).cleanup(ws)

        moved = ws.with_name("moved")
        ws.rename(moved)
        for replace in (lambda: ws.symlink_to(self.source, target_is_directory=True), ws.mkdir):
            replace()
            with self.assertRaises(WorkspaceError):
                self.manager.cleanup(ws)
            if ws.is_symlink():
                ws.unlink()
        self.assertTrue((self.source / "pipelines/registry.py").exists())

    def test_cleanup_keeps_other_episode_files(self) -> None:
        with self.manager.session("ep_1") as ws:
            trace = write(ws.parent / "trace.jsonl", "{}\n")
        self.assertFalse(ws.exists())
        self.assertTrue(trace.exists())

    def test_mutable_directory_can_be_kept_as_artifact(self) -> None:
        with WorkspaceManager(self.source, self.runs, keep_mutable=True).session("ep_1") as ws:
            write(ws / MODEL_REL, "VALUE = 'best'\n")
        self.assertFalse(ws.exists())
        kept = self.runs / "ep_1/artifacts/exp_m6/transformer_models.py"
        self.assertEqual(kept.read_text(encoding="utf-8"), "VALUE = 'best'\n")

    def test_context_manager_cleans_up_on_error(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "boom"):
            with self.manager as ws:
                self.assertTrue(ws.is_dir())
                raise RuntimeError("boom")
        self.assertFalse(ws.exists())
        with self.manager as ws:
            self.manager.cleanup(ws)  # An early manual cleanup is allowed.

    def test_verify_frozen_reports_tampering(self) -> None:
        def replace_dir(ws: Path) -> None:
            (ws / "interfaces").rename(ws / "hidden")
            (ws / "interfaces").symlink_to("hidden", target_is_directory=True)

        def retarget(ws: Path) -> None:
            (ws / "forecast_backbones/m6").unlink()
            (ws / "forecast_backbones/m6").symlink_to("exp_other")

        cases = {
            "pipelines/evaluation_metrics.py": lambda ws: write(ws / "pipelines/evaluation_metrics.py", "SCORE = 9\n"),
            "eval_shell/example.yaml": lambda ws: (ws / "eval_shell/example.yaml").unlink(),
            "pipelines/sub/new.py": lambda ws: write(ws / "pipelines/sub/new.py", ""),
            "pipelines/evaluation_metrics.so": lambda ws: write(ws / "pipelines/evaluation_metrics.so", ""),
            "torch.py": lambda ws: write(ws / "torch.py", ""),
            "yaml/__init__.py": lambda ws: write(ws / "yaml/__init__.py", ""),
            "forecast_backbones/__init__.py": lambda ws: write(ws / "forecast_backbones/__init__.py", ""),
            "interfaces": replace_dir,
            "forecast_backbones/m6": retarget,
        }
        for expected, tamper in cases.items():
            with self.subTest(expected), self.manager.session() as ws:
                self.manager.verify_frozen(ws)
                tamper(ws)
                with self.assertRaises(FrozenIntegrityError) as caught:
                    self.manager.verify_frozen(ws)
                self.assertIn(expected, str(caught.exception))

    def test_verify_frozen_ignores_legitimate_changes(self) -> None:
        with self.manager.session() as ws:
            write(ws / MODEL_REL, "VALUE = 'patched'\n")
            write(ws / "forecast_backbones/exp_m6/new_layer.py", "")
            write(ws / "pipelines/__pycache__/registry.cpython-312.pyc", "x")
            write(ws / "runs/l2/job.yaml", "a: 1\n")
            self.assertIsNone(self.manager.verify_frozen(ws))
        with self.assertRaises(WorkspaceError):
            self.manager.verify_frozen(ws)

    @unittest.skipUnless((REAL_REPO / "forecast_backbones/m6").is_dir(), "target repo not available")
    def test_real_target_repo_is_untouched(self) -> None:
        def state() -> tuple:
            status = subprocess.run(
                ["git", "--no-optional-locks", "-C", str(REAL_REPO), "status", "--porcelain", "--ignored"],
                capture_output=True, text=True, check=True,
            ).stdout
            code = ("pipelines", "interfaces", "docs", "eval_shell", "train_shell", "forecast_backbones")
            return status, [tree_digest(REAL_REPO / name) for name in code]

        before = state()
        manager = WorkspaceManager(REAL_REPO, self.runs)
        with manager.session() as ws:
            registry = ToolRegistry(ToolContext(ws))
            response = registry.dispatch(
                "read_code", {"path": "docs/HPO_MODEL_CONTRACT.md", "start_line": 1, "end_line": 3}
            )
            self.assertTrue(response.ok, response.to_dict())
            patch_model(registry, "patched")
            alias = ws / "forecast_backbones/m6/transformer_models.py"
            self.assertEqual(alias.read_text(encoding="utf-8"), "VALUE = 'patched'\n")
            manager.verify_frozen(ws)
        self.assertFalse(ws.exists())
        self.assertEqual(state(), before)


def _compute_in_process(cache_dir: str, fingerprint: str, log: str, start: Any) -> None:
    def compute() -> Any:
        with open(log, "a", encoding="utf-8") as handle:
            handle.write("run\n")
        time.sleep(0.2)
        return METRICS, DIAGNOSIS

    start.wait()
    entry = BaselineCache(cache_dir).get_or_compute(fingerprint, compute)
    assert entry.metrics == METRICS


def _write_in_process(cache_dir: str, fingerprint: str, worker: int) -> None:
    cache = BaselineCache(cache_dir)
    for _ in range(40):
        cache.put(fingerprint, METRICS, {"worker": worker, "padding": [worker] * 5000})


class TestBaselineCache(TempDirCase):
    def setUp(self) -> None:
        super().setUp()
        self.model = self.tmp / "m6"
        write(self.model / "transformer_models.py", "VALUE = 1\n")
        write(self.model / "config/configs.yaml", "d_model: 8\n")
        self.data = write(self.tmp / "data/train.parquet", "rows")
        self.cache = BaselineCache(self.tmp / "cache")

    def fingerprint(self, **overrides: Any) -> str:
        kwargs: Dict[str, Any] = {
            "station_id": "station_01",
            "split": {"group": "held_in", "valid_start": "2026-10-01"},
            "data_files": {"train": [self.data]},
            "proxy_config": {"epochs": 3, "seed": 42},
            "model_dir": self.model,
        }
        kwargs.update(overrides)
        return self.cache.fingerprint(**kwargs)

    def test_hit_round_trips_none_and_unicode(self) -> None:
        fp = self.fingerprint()
        self.assertIsNone(self.cache.get(fp))
        self.cache.put(fp, METRICS, DIAGNOSIS)
        entry = BaselineCache(self.tmp / "cache").get(self.fingerprint())
        self.assertEqual((entry.metrics, entry.diagnosis), (METRICS, DIAGNOSIS))
        self.assertIsNone(entry.metrics["nanwang_ultra_short"])

    def test_fingerprint_changes_with_every_input(self) -> None:
        seen = {self.fingerprint()}
        self.assertEqual(self.fingerprint(proxy_config={"seed": 42, "epochs": 3}), min(seen))

        def expect_new(fp: str) -> None:
            self.assertNotIn(fp, seen)
            seen.add(fp)

        expect_new(self.fingerprint(station_id="station_02"))
        expect_new(self.fingerprint(split={"group": "ood"}))
        expect_new(self.fingerprint(proxy_config={"epochs": 5, "seed": 42}))
        expect_new(self.fingerprint(data_files={"valid": [self.data]}))
        write(self.model / "transformer_models.py", "VALUE = 2\n")
        expect_new(self.fingerprint())
        write(self.model / "extra.yaml", "")
        expect_new(self.fingerprint())
        os.utime(self.data, ns=(1, 1))
        expect_new(self.fingerprint())
        shared = write(self.tmp / "pipelines/training.py", "A = 1\n").parent
        expect_new(self.fingerprint(extra_code_dirs=[shared]))
        write(shared / "training.py", "A = 2\n")
        expect_new(self.fingerprint(extra_code_dirs=[shared]))

    def test_fingerprint_ignores_caches_and_model_location(self) -> None:
        before = self.fingerprint()
        write(self.model / "__pycache__/x.pyc", "x")
        self.assertEqual(self.fingerprint(), before)
        renamed = self.model.rename(self.tmp / "exp_m6")
        self.assertEqual(self.fingerprint(model_dir=renamed), before)

    def test_digest_mode_tracks_content_not_mtime(self) -> None:
        before = self.fingerprint(hash_data=True)
        os.utime(self.data, ns=(1, 1))
        self.assertEqual(self.fingerprint(hash_data=True), before)
        write(self.data, "ROWS")
        self.assertNotEqual(self.fingerprint(hash_data=True), before)

    def test_bad_fingerprint_inputs_raise(self) -> None:
        with self.assertRaises(FileNotFoundError):
            self.fingerprint(data_files={"train": [self.tmp / "missing"]})
        with self.assertRaises(FileNotFoundError):
            self.fingerprint(model_dir=self.tmp / "missing")
        with self.assertRaises(TypeError):
            self.fingerprint(proxy_config={"callback": object()})
        with self.assertRaises(ValueError):
            self.cache.get("../escape")

    def test_corrupt_files_are_misses(self) -> None:
        fp = self.fingerprint()
        self.cache.put(fp, METRICS, DIAGNOSIS)
        path = self.tmp / "cache" / f"{fp}.json"
        good = json.loads(path.read_text(encoding="utf-8"))
        wrong_metrics = {**good, "metrics": {**METRICS, "ods_short": "83"}}
        payloads = [
            b"", b"{", b"\xff\xfe", b"[]", b"null", json.dumps({**good, "fingerprint": "0" * 64}).encode(),
            json.dumps({**good, "metrics": {}}).encode(), json.dumps(wrong_metrics).encode(),
            json.dumps({**good, "diagnosis": None}).encode(),
        ]
        for payload in payloads:
            with self.subTest(payload[:30]):
                path.write_bytes(payload)
                self.assertIsNone(self.cache.get(fp))
        entry = self.cache.get_or_compute(fp, lambda: (METRICS, DIAGNOSIS))
        self.assertEqual(entry, self.cache.get(fp))

    def test_extras_are_kept(self) -> None:
        fp = self.fingerprint()
        entry = self.cache.get_or_compute(fp, lambda: (METRICS, DIAGNOSIS, {"noise": {"gain": 0.01}}))
        self.assertEqual(entry.extras, {"noise": {"gain": 0.01}})
        self.assertEqual(self.cache.get(fp), entry)
        self.assertEqual(self.cache.put(fp, METRICS, DIAGNOSIS).extras, {})

    def test_put_rejects_invalid_values_and_leaves_no_files(self) -> None:
        fp = self.fingerprint()
        for metrics, diagnosis, error in (
            ({**METRICS, "ods_short": float("nan")}, {}, ValueError),
            ({"ods_short": 1.0}, {}, ValueError),
            (METRICS, {"x": object()}, TypeError),
        ):
            with self.subTest(metrics), self.assertRaises(error):
                self.cache.put(fp, metrics, diagnosis)
        with mock.patch.object(workspace_module.os, "replace", side_effect=OSError("full")):
            with self.assertRaises(OSError):
                self.cache.put(fp, METRICS, DIAGNOSIS)
        self.assertEqual(os.listdir(self.tmp / "cache"), [])

    def test_failed_compute_caches_nothing_and_releases_the_lock(self) -> None:
        fp = self.fingerprint()

        def fail() -> Any:
            raise RuntimeError("training crashed")

        with self.assertRaisesRegex(RuntimeError, "crashed"):
            self.cache.get_or_compute(fp, fail)
        self.assertIsNone(self.cache.get(fp))
        self.assertEqual(self.cache.get_or_compute(fp, lambda: (METRICS, DIAGNOSIS)).metrics, METRICS)
        self.assertEqual(self.cache.get_or_compute(fp, fail).metrics, METRICS)

    def test_threads_compute_once(self) -> None:
        calls = []

        def compute() -> Any:
            calls.append(1)
            time.sleep(0.05)
            return METRICS, DIAGNOSIS

        fp = self.fingerprint()
        threads = [threading.Thread(target=self.cache.get_or_compute, args=(fp, compute)) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(len(calls), 1)

    def test_processes_compute_once(self) -> None:
        context = multiprocessing.get_context("spawn")
        log, start = self.tmp / "log", context.Event()
        args = (str(self.tmp / "cache"), self.fingerprint(), str(log), start)
        processes = [context.Process(target=_compute_in_process, args=args) for _ in range(4)]
        for process in processes:
            process.start()
        start.set()
        for process in processes:
            process.join(30)
        self.assertEqual([process.exitcode for process in processes], [0] * 4)
        self.assertEqual(log.read_text(encoding="utf-8"), "run\n")

    def test_concurrent_writers_never_expose_partial_files(self) -> None:
        context = multiprocessing.get_context("spawn")
        fp = self.fingerprint()
        self.cache.put(fp, METRICS, {"worker": 0, "padding": [0] * 5000})
        processes = [
            context.Process(target=_write_in_process, args=(str(self.tmp / "cache"), fp, worker)) for worker in (1, 2)
        ]
        for process in processes:
            process.start()
        while any(process.is_alive() for process in processes):
            entry = self.cache.get(fp)
            self.assertIsNotNone(entry)
            self.assertEqual(set(entry.diagnosis["padding"]), {entry.diagnosis["worker"]})
        self.assertEqual([process.exitcode for process in processes], [0, 0])
        self.assertEqual(os.listdir(self.tmp / "cache"), [f"{fp}.json"])


if __name__ == "__main__":
    unittest.main()
