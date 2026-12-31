"""The registry with its optional tools: what is offered, what each tool answers, and what it must never show."""

from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List

from runtime_fixtures import MODEL_REL, act, call, make_context, patch, rollback, verify

from solarevo.autoresearch.regions import Symptom
from solarevo.paper_rag import build_kb
from solarevo.paper_rag.pasa import PaperLibrary
from solarevo.paper_rag.schema import PaperError
from solarevo.runtime import SolarEvoEnv
from solarevo.runtime.sft_export import episode_to_sft_samples
from solarevo.tools import OPENAI_TOOL_SCHEMAS, ToolContext, ToolRegistry, ToolResponse, ToolSpec
from solarevo.tools.context import SnapshotIntegrityError
from solarevo.tools.experience import ExperienceError, ExperienceStore
from solarevo.tools.registry import CORE_TOOLS, OPTIONAL_TOOLS, prompt_hints

CORE = ["get_diagnosis", "read_code", "apply_patch", "verify_and_run", "rollback_or_finish"]
OPTIONAL = ["inspect_train_log", "inspect_model_arch", "get_exp_diff", "search_code", "search_papers", "read_paper_detail",
            "search_experience", "write_insight"]
LOG = """Loading data
Loading data
/opt/venv/lib/python3.12/site-packages/torch/nn.py:12: UserWarning: lr_scheduler called early
  warnings.warn(message)
 10%|█         | 10/100 [00:01<00:09, 9.9it/s]\r 20%|██        | 20/100 [00:02<00:08, 9.9it/s]
{'loss': 0.9, 'grad_norm': 1.0, 'learning_rate': 0.001, 'epoch': 0.1}
gate usage: expert0=0.7 expert1=0.3
{'loss': 0.5, 'grad_norm': 1.2, 'learning_rate': 0.0005, 'epoch': 0.2}
/opt/venv/lib/python3.12/site-packages/torch/nn.py:12: UserWarning: lr_scheduler called early
done
"""


def names(schemas: Any) -> list[str]:
    return [item["function"]["name"] for item in schemas]


class ToolCase(unittest.TestCase):
    enabled: Any = OPTIONAL

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.ctx = self.context()
        self.tools = ToolRegistry(self.ctx, self.enabled)

    def context(self, **options: Any) -> ToolContext:
        return make_context(self.root / "ws", **options)

    def ok(self, name: str, **arguments: Any) -> Dict[str, Any]:
        response = self.tools.dispatch(name, arguments)
        self.assertTrue(response.ok, response.error)
        self.assertNotIn(str(self.root), json.dumps(response.to_dict()))
        return response.result or {}

    def error(self, name: str, **arguments: Any) -> str:
        response = self.tools.dispatch(name, arguments)
        self.assertFalse(response.ok, response.result)
        self.assertNotIn(str(self.root), json.dumps(response.to_dict()))
        return (response.error or {})["code"]

    def patched(self, text: str, **extra: Any) -> str:
        return self.ok("apply_patch", **{"file_path": MODEL_REL, "mode": "write_file", "action_type": "Follow-up",
                                         "hypothesis": "Change the model a little.", "replacement": text, **extra})["exp_id"]


class RegistryTest(ToolCase):
    def test_the_default_is_the_five_core_tools(self) -> None:
        registry = ToolRegistry(self.ctx)
        self.assertEqual(registry.schemas, OPENAI_TOOL_SCHEMAS)
        self.assertEqual(registry.active_tools, CORE)
        self.assertEqual(registry.prompt_hints(), [])
        self.assertEqual(registry.dispatch("search_code", {"pattern": "x"}).error["code"], "UNKNOWN_TOOL")

    def test_the_catalogue(self) -> None:
        self.assertEqual([spec.name for spec in CORE_TOOLS], CORE)
        self.assertEqual(list(OPTIONAL_TOOLS), OPTIONAL)
        for spec in OPTIONAL_TOOLS.values():
            function = spec.schema["function"]
            self.assertEqual((spec.tier, function["name"], function["parameters"]["additionalProperties"]), ("optional", spec.name, False))
            self.assertTrue(spec.prompt_hint and "\n" not in spec.prompt_hint and spec.name in spec.prompt_hint)
        self.assertEqual([spec.name for spec in (*CORE_TOOLS, *OPTIONAL_TOOLS.values()) if not spec.read_only],
                         ["apply_patch", "verify_and_run", "rollback_or_finish", "write_insight"])

    def test_the_schemas_do_not_depend_on_the_order_of_the_names(self) -> None:
        first, second = (ToolRegistry(self.ctx, enabled) for enabled in (["search_code", "get_exp_diff"], ["get_exp_diff", "search_code"]))
        self.assertEqual(names(first.schemas), [*CORE, "get_exp_diff", "search_code"])
        self.assertEqual(json.dumps(first.schemas), json.dumps(second.schemas))

    def test_hints_name_only_what_is_offered(self) -> None:
        text = " ".join(ToolRegistry(self.ctx, ["search_code"]).prompt_hints())
        self.assertIn("search_code", text)
        self.assertEqual(text, " ".join(prompt_hints(["search_code"])))
        for other in set(OPTIONAL) - {"search_code"}:
            self.assertNotIn(other, text)

    def test_a_broken_paper_library_is_an_error_for_the_model_only(self) -> None:
        class Broken:
            def search(self, query: str, top_k: int) -> List[Dict[str, Any]]:
                raise PaperError("database disk image is malformed")

            def detail(self, paper_id: str) -> Dict[str, Any]:
                raise PaperError("database disk image is malformed")

        self.ctx.papers = Broken()
        tools = ToolRegistry(self.ctx, ["search_papers", "read_paper_detail"])
        for name, arguments in (("search_papers", {"query": "ramps"}), ("read_paper_detail", {"paper_id": "a"})):
            response = tools.dispatch(name, arguments)
            self.assertEqual((response.ok, response.error["code"]), (False, "PAPER_LIBRARY_ERROR"))

    def test_an_optional_tool_cannot_show_where_the_workspace_is(self) -> None:
        def where(ctx: ToolContext) -> ToolResponse:
            return ToolResponse(ok=False, result={"at": f"{ctx.workspace_root}/a.py"}, error={"message": f"in {ctx.workspace_root}"})

        schema = {"type": "function", "function": {"name": "where", "parameters": {"type": "object", "properties": {}}}}
        response = ToolRegistry(self.ctx, [ToolSpec("where", schema, where)]).dispatch("where", {})
        self.assertEqual((response.result, response.error), ({"at": "a.py"}, {"message": "in ."}))

    def test_register_and_unregister(self) -> None:
        def ping(ctx: ToolContext, *, text: str) -> ToolResponse:
            return ToolResponse(ok=True, result={"pong": text})

        schema = {"type": "function", "function": {"name": "ping", "description": "Answers.", "parameters": {
            "type": "object", "additionalProperties": False, "properties": {"text": {"type": "string"}}, "required": ["text"]}}}
        registry = ToolRegistry(self.ctx)
        registry.register(ToolSpec("ping", schema, ping, prompt_hint="ping answers."))
        self.assertEqual(registry.dispatch("ping", {"text": "a"}).result, {"pong": "a"})
        self.assertEqual(registry.dispatch("ping", {"other": 1}).error["code"], "UNKNOWN_ARGUMENTS")
        self.assertEqual(registry.prompt_hints(), ["ping answers."])
        with self.assertRaises(ValueError):
            registry.register(ToolSpec("ping", schema, ping))
        registry.unregister("ping")
        self.assertEqual(registry.active_tools, CORE)
        with self.assertRaises(ValueError):
            registry.unregister("read_code")
        with self.assertRaises(ValueError):
            ToolSpec("pong", schema, ping)
        with self.assertRaisesRegex(ValueError, "nonsense"):
            ToolRegistry(self.ctx, ["nonsense"])


class EnvironmentTest(ToolCase):
    def env(self, enabled: Any = (), **options: Any) -> SolarEvoEnv:
        env = SolarEvoEnv(self.context(**options), enabled_tools=enabled)
        env.reset()
        return env

    def test_the_record_of_the_default_tools_has_no_schemas(self) -> None:
        env = self.env()
        env.abort("max_steps")
        record = env.episode_record()
        self.assertEqual(record["active_tools"], CORE)
        self.assertNotIn("tools", record)

    def test_a_trace_with_optional_tools_exports_with_them(self) -> None:
        env = self.env(["search_code"])
        observations, *_ = env.step(act(call("search_code", pattern="dropout")))
        self.assertIn("dropout = 0.1", json.loads(observations[0]["content"])["result"]["content"])
        env.step(act(patch()))
        env.step(act(verify("l1")))
        env.step(act(verify("l2")))
        record = json.loads(json.dumps(env.episode_record()))
        self.assertEqual(record["active_tools"], [*CORE, "search_code"])
        (sample,) = episode_to_sft_samples(record)
        self.assertEqual(names(sample["tools"]), [*CORE, "search_code"])
        record["tools"][0]["function"]["description"] = "forged"
        with self.assertRaisesRegex(ValueError, "tools_schema_version"):
            episode_to_sft_samples(record)

    def test_a_fork_offers_the_same_tools(self) -> None:
        env = self.env(["search_code", "write_insight"])
        (self.root / "child").mkdir()
        child = env.fork(env.ctx.fork_to(self.root / "child"))
        self.assertEqual(json.dumps(child.tools), json.dumps(env.tools))
        self.assertEqual(child.messages, env.messages)

    def test_arrays_are_checked_like_other_types(self) -> None:
        env = self.env(["write_insight"])
        observations, *_ = env.step(act(call("write_insight", note="Gates need warm-up.", tags="moe")))
        self.assertEqual(json.loads(observations[0]["content"])["error"]["code"], "INVALID_ARG_TYPE")

    def test_optional_tools_cost_no_trial_and_do_not_end_one(self) -> None:
        env = self.env(OPTIONAL)
        for name, arguments in {"search_code": {"pattern": "class"}, "inspect_model_arch": {"exp_id": "exp_0"},
                                "inspect_train_log": {"exp_id": "exp_0", "mode": "head"}, "search_papers": {"query": "ramps"},
                                "get_exp_diff": {"base_exp_id": "exp_0", "target_exp_id": "exp_0"}, "read_paper_detail": {"paper_id": "x"},
                                "search_experience": {"query": "ramp"}, "write_insight": {"note": "Nothing was learned yet."}}.items():
            _, folded, done, _ = env.step(act(call(name, **arguments)))
            self.assertEqual((folded, done, env.ctx.used_trials), (None, False, 0), name)


class TrainLogToolTest(ToolCase):
    def setUp(self) -> None:
        super().setUp()
        self.log = self.root / "ws/.solarevo_l2/exp_1_x/train.log"
        self.log.parent.mkdir(parents=True)
        self.log.write_text(LOG + f"saved to {self.root}/ws/out/model.bin and {self.root.parent}/elsewhere/data.parquet\n", encoding="utf-8")
        self.node = self.ctx.lineage[self.patched("a = 1\n")]
        self.node.train_log_path = str(self.log)

    def test_an_l2_run_leaves_its_files_on_the_node(self) -> None:
        state = self.log.parent / "train/checkpoint-5/trainer_state.json"
        state.parent.mkdir(parents=True)
        state.write_text("{}", encoding="utf-8")
        info = {"metrics": {}, "delta_gain": 0.01, "run_dir": str(self.log.parent), "log_path": str(self.log)}
        for outcome in ((True, info), (False, {**info, "message": "it broke"})):
            self.ctx.l2_verifier = lambda ws, node: outcome  # noqa: B023
            node = self.ctx.lineage[self.patched(f"b = {outcome[0]}\n")]
            self.tools.dispatch("verify_and_run", {"mode": "l1"})
            response = self.tools.dispatch("verify_and_run", {"mode": "l2"})
            self.assertEqual(response.ok, outcome[0])
            self.assertEqual((node.train_log_path, node.trainer_state_path), (str(self.log), str(state)))
            self.assertNotIn("train_log_path", json.dumps(node.telemetry()))

    def test_metrics_curve(self) -> None:
        curve = self.ok("inspect_train_log", exp_id="exp_1", mode="metrics_curve")["curve"]
        self.assertEqual(curve["train_loss"], [0.9, 0.5])
        self.assertEqual(curve["grad_norm"], [1.0, 1.2])
        self.assertEqual(curve["lr"], [0.001, 0.0005])

    def test_the_curve_prefers_the_trainer_state_and_is_sampled(self) -> None:
        state = self.log.with_name("trainer_state.json")
        history = [{"step": i, "loss": 1 / i, "grad_norm": 1.0} for i in range(1, 501)] + [{"step": 500, "eval_loss": float("nan")}]
        state.write_text(json.dumps({"log_history": history}), encoding="utf-8")
        self.node.trainer_state_path = str(state)
        result = self.ok("inspect_train_log", exp_id="exp_1", mode="metrics_curve", limit=10)
        self.assertEqual(len(result["curve"]["step"]), 10)
        self.assertEqual((result["curve"]["step"][0], result["curve"]["step"][-1]), (1, 500))
        self.assertEqual(result["eval_curve"], {"step": [500], "eval_loss": ["nan"]})
        self.assertLessEqual(len(self.ok("inspect_train_log", exp_id="exp_1", mode="metrics_curve", limit=10_000)["curve"]["step"]), 40)

    def test_warnings_are_listed_once(self) -> None:
        result = self.ok("inspect_train_log", exp_id="exp_1", mode="warnings_errors")
        self.assertEqual((result["warnings_count"], result["errors_count"]), (1, 0))
        (group,) = result["groups"]
        self.assertEqual((group["kind"], group["count"]), ("warning", 2))
        self.assertIn("lr_scheduler called early", group["text"])
        self.assertNotIn("/opt/venv", json.dumps(result))

    def test_grep(self) -> None:
        result = self.ok("inspect_train_log", exp_id="exp_1", mode="grep", pattern=r"expert\d=0\.7")
        self.assertEqual(result["total_matches"], 1)
        self.assertIn("gate usage: expert0=0.7", result["content"])
        self.log.write_text("".join(f"router entropy {i}\n" for i in range(500)), encoding="utf-8")
        result = self.ok("inspect_train_log", exp_id="exp_1", mode="grep", pattern="ENTROPY", limit=400)
        self.assertEqual((len(result["content"].splitlines()), result["total_matches"]), (40, 500))
        self.assertEqual(self.error("inspect_train_log", exp_id="exp_1", mode="grep"), "MISSING_PATTERN")
        self.assertEqual(self.error("inspect_train_log", exp_id="exp_1", mode="grep", pattern="(("), "INVALID_PATTERN")

    def test_head_and_tail_have_no_progress_bars_and_no_host_paths(self) -> None:
        text = self.ok("inspect_train_log", exp_id="exp_1", mode="head")["content"]
        self.assertNotIn("it/s", text)
        self.assertIn("Loading data (x2)", text)
        self.assertNotIn("/opt/venv", text)
        text = self.ok("inspect_train_log", exp_id="exp_1", mode="tail", limit=1)["content"]
        self.assertEqual(len(text.splitlines()), 1)
        self.assertIn("out/model.bin", text)
        self.assertIn("data.parquet", text)
        self.assertNotIn(str(self.root.parent), text)
        self.log.write_text("".join(f"line {i} {'x' * 5000}\n" for i in range(9000)), encoding="utf-8")
        result = self.ok("inspect_train_log", exp_id="exp_1", mode="tail", limit=9999)
        self.assertLessEqual(len(result["content"].splitlines()), 50)
        self.assertLess(len(result["content"]), 9000)
        self.assertIn("line 8999", result["content"])

    def test_missing_logs_and_wrong_arguments(self) -> None:
        self.assertEqual(self.error("inspect_train_log", exp_id="exp_0", mode="head"), "NO_TRAIN_LOG")
        self.assertEqual(self.error("inspect_train_log", exp_id="exp_9", mode="head"), "UNKNOWN_EXP_ID")
        self.assertEqual(self.error("inspect_train_log", exp_id="exp_1", mode="all"), "INVALID_MODE")
        self.log.unlink()
        self.assertEqual(self.error("inspect_train_log", exp_id="exp_1", mode="head"), "NO_TRAIN_LOG")

    def test_a_planted_link_or_pipe_is_no_log(self) -> None:
        secret = self.root / "secret"
        secret.write_text("password", encoding="utf-8")
        self.log.unlink()
        self.log.symlink_to(secret)
        self.assertEqual(self.error("inspect_train_log", exp_id="exp_1", mode="head"), "NO_TRAIN_LOG")
        self.log.unlink()
        (self.root / "elsewhere").mkdir()
        (self.root / "elsewhere/train.log").write_text("password", encoding="utf-8")
        self.log.parent.rename(self.log.parent.with_name("moved"))
        self.log.parent.symlink_to(self.root / "elsewhere")
        self.assertEqual(self.error("inspect_train_log", exp_id="exp_1", mode="head"), "NO_TRAIN_LOG")
        self.log.parent.unlink()
        self.log.parent.mkdir()
        os.mkfifo(self.log)
        self.assertEqual(self.error("inspect_train_log", exp_id="exp_1", mode="head"), "NO_TRAIN_LOG")

    def test_a_fork_keeps_the_logs_after_the_parent_is_gone(self) -> None:
        (self.root / "child").mkdir()
        child = self.ctx.fork_to(self.root / "child")
        self.log.unlink()
        response = ToolRegistry(child, OPTIONAL).dispatch("inspect_train_log", {"exp_id": "exp_1", "mode": "metrics_curve"})
        self.assertEqual((response.result or {})["curve"]["train_loss"], [0.9, 0.5])

    def test_the_diagnosis_says_what_can_be_looked_at(self) -> None:
        self.ctx.diagnoses["exp_1"] = {"summary": {"scores": {}}}
        self.node.arch_summary = {"total_params": 5}
        result = self.ok("get_diagnosis", exp_id="exp_1")
        self.assertEqual(result["available_drilldowns"], {"train_log": {"warnings": 1, "errors": 0, "grad_spikes": 0}, "arch_trace": True})
        self.assertNotIn("available_drilldowns", self.ok("get_diagnosis", exp_id="exp_0"))


class ExperimentDiffTest(ToolCase):
    def test_any_two_versions(self) -> None:
        self.patched("class M6Model:\n    dropout = 0.2\n")
        self.ok("rollback_or_finish", mode="rollback", target_exp_id="exp_0", summary="Another branch.")
        self.patched("class M6Model:\n    dropout = 0.3\n")
        result = self.ok("get_exp_diff", base_exp_id="exp_1", target_exp_id="exp_2")
        self.assertIn("-    dropout = 0.2\n+    dropout = 0.3", result["unified_diff"])
        self.assertEqual(result["files"], [{"path": MODEL_REL, "added": 1, "removed": 1}])
        self.assertEqual(self.ctx.current_exp_id, "exp_2")
        self.assertEqual(self.ok("get_exp_diff", base_exp_id="exp_1", target_exp_id="exp_1")["files"], [])

    def test_a_long_diff_is_cut_by_file(self) -> None:
        self.patched("".join(f"a{i} = {i}\n" for i in range(3000)))
        self.patched("NEW = 1\n", file_path="forecast_backbones/exp_m6/zz.py")
        result = self.ok("get_exp_diff", base_exp_id="exp_0", target_exp_id="exp_2")
        self.assertLess(len(result["unified_diff"]), 9000)
        self.assertLessEqual(len(result["unified_diff"].splitlines()), 220)
        self.assertEqual([item.get("truncated", False) for item in result["files"]], [True, False])
        self.assertIn("+NEW = 1", result["unified_diff"])

    def test_forged_and_missing_snapshots(self) -> None:
        self.patched("a = 1\n")
        self.assertEqual(self.error("get_exp_diff", base_exp_id="exp_0", target_exp_id="exp_7"), "UNKNOWN_EXP_ID")
        snapshot = Path(self.ctx.lineage["exp_0"].snapshot_dir or "")
        (snapshot / MODEL_REL).write_text("forged\n", encoding="utf-8")
        with self.assertRaises(SnapshotIntegrityError):
            self.tools.dispatch("get_exp_diff", {"base_exp_id": "exp_0", "target_exp_id": "exp_1"})
        snapshot.rename(self.root / "moved")
        self.assertEqual(self.error("get_exp_diff", base_exp_id="exp_0", target_exp_id="exp_1"), "SNAPSHOT_MISSING")


class SearchCodeTest(ToolCase):
    def setUp(self) -> None:
        super().setUp()
        for name, text in {"docs/contract.md": "The dropout contract.\n", "pipelines/train.py": "dropout = 9\n",
                           "forecast_backbones/exp_m6/layers.py": "import torch\n\n\ndef gate(x):\n    return x * 2\n"}.items():
            path = self.root / "ws" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")

    def test_the_model_directory_is_the_default(self) -> None:
        result = self.ok("search_code", pattern="def gate|dropout")
        self.assertEqual(result["total_matches"], 2)
        self.assertIn("forecast_backbones/exp_m6/layers.py:4: def gate(x):", result["content"])
        self.assertIn("forecast_backbones/exp_m6/layers.py-5-     return x * 2", result["content"])
        self.assertNotIn("contract", result["content"])

    def test_other_readable_places(self) -> None:
        self.assertIn("docs/contract.md:1:", self.ok("search_code", pattern="dropout", path="docs/")["content"])
        self.assertIn("docs/contract.md:1:", self.ok("search_code", pattern="dropout", path="docs/contract.md")["content"])
        self.assertEqual(self.ok("search_code", pattern="nowhere")["total_matches"], 0)

    def test_the_read_boundary(self) -> None:
        for path in ("pipelines/", "pipelines/train.py", "../", "/etc/passwd", ".", "forecast_backbones/../pipelines"):
            self.assertEqual(self.error("search_code", pattern="dropout", path=path), "READ_FORBIDDEN", path)
        self.assertEqual(self.error("search_code", pattern="x", path="docs/none.md"), "FILE_NOT_FOUND")
        outside = self.root / "outside.py"
        outside.write_text("dropout = 'outside'\n", encoding="utf-8")
        (self.root / "ws/forecast_backbones/exp_m6/link.py").symlink_to(outside)
        self.assertNotIn("outside", self.ok("search_code", pattern="dropout")["content"])

    def test_the_number_of_hits_is_limited(self) -> None:
        self.patched("".join(f"value{i} = {i}  # {'y' * 900}\n" for i in range(900)))
        result = self.ok("search_code", pattern="value")
        self.assertEqual(result["total_matches"], 900)
        self.assertLessEqual(len(result["content"].splitlines()), 30)
        self.assertLess(len(result["content"]), 9000)

    def test_a_pattern_that_never_ends_is_stopped(self) -> None:
        self.patched(f"x = '{'a' * 60}'\n")
        started = time.monotonic()
        self.assertEqual(self.error("search_code", pattern=r"(a+)+$"), "INVALID_PATTERN")
        self.assertLess(time.monotonic() - started, 20)
        self.assertEqual(self.error("search_code", pattern="("), "INVALID_PATTERN")
        self.assertEqual(self.error("search_code", pattern="  "), "INVALID_PATTERN")


class PaperToolsTest(ToolCase):
    PAPERS = [
        {"paper_id": "timexer", "title": "TimeXer: Exogenous Variables", "abstract": "We fuse known future covariates with cross attention.",
         "method_text": "We propose variate tokens. The inputs are patch embeddings of shape B x N x D.",
         "code_snippets": [{"name": "cross.py", "code": "class Cross(nn.Module):\n    def forward(self, x):\n        return x\n"}]},
        {"paper_id": "revin", "title": "Reversible Instance Normalization", "abstract": "Handles distribution shift of a series.",
         "method_text": "We normalize the input and denormalize the output."},
    ]

    def library(self, kind: str) -> PaperLibrary:
        directory = self.root / kind
        directory.mkdir()
        if kind == "sqlite":
            source = self.root / "papers.jsonl"
            source.write_text("\n".join(map(json.dumps, self.PAPERS)), encoding="utf-8")
            build_kb([source], directory)
        else:
            (directory / "timexer.md").write_text("---\ntitle: TimeXer\n---\n## Mechanism\nCross attention to future covariates.\n", encoding="utf-8")
            (directory / "revin.md").write_text("---\ntitle: RevIN\n---\nNormalizes each window.\n", encoding="utf-8")
        library = PaperLibrary(directory)
        self.addCleanup(library.close)
        return library

    def test_both_kinds_of_library(self) -> None:
        for kind in ("sqlite", "cards"):
            with self.subTest(kind):
                self.ctx.papers = self.library(kind)
                (found, *_) = self.ok("search_papers", query="how to use the future covariates?", top_k=1)["papers"]
                self.assertEqual(found["paper_id"], "timexer")
                self.assertTrue(found["title"] and found["core"] and found["matched"])
                detail = self.ok("read_paper_detail", paper_id="timexer")
                self.assertIn("attention" if kind == "cards" else "variate tokens", detail["digest"])
                self.assertEqual("class Cross" in detail.get("code", ""), kind == "sqlite")
                self.assertEqual(self.error("read_paper_detail", paper_id="nope"), "PAPER_NOT_FOUND")
                self.assertEqual(self.ok("search_papers", query="zebra")["papers"], [])
                self.assertEqual(self.error("search_papers", query=" "), "INVALID_ARG")

    def test_no_library(self) -> None:
        self.assertEqual(self.error("search_papers", query="ramps"), "NO_PAPER_LIBRARY")
        self.assertEqual(self.error("read_paper_detail", paper_id="x"), "NO_PAPER_LIBRARY")


class ExperienceTest(ToolCase):
    def store(self) -> ExperienceStore:
        kb = self.root / "kb"
        for name, text in {
            "priors/pv/loss.md": "---\nid: huber\ntags: [loss]\napplicability: heavy tails\nlimitations: slows peaks\n---\nHuber loss tames outliers.\n",
            "empiricals/pv/runs.jsonl": json.dumps({"id": "e1", "lesson": "Gating by irradiance helped ramps.", "applicability": "station A",
                                                    "limitations": "one seed", "tags": ["moe"]}) + "\n",
            "priors/wind/other.md": "---\nid: windy\n---\nHuber for wind only.\n",
        }.items():
            path = kb / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        return ExperienceStore(kb, "pv")

    def test_the_layers(self) -> None:
        self.ctx.experience = self.store()
        found = self.ok("search_experience", query="huber loss outliers", top_k=5)["entries"]
        self.assertEqual((found[0]["id"], found[0]["source"]), ("huber", "priors/pv"))
        self.assertEqual((found[0]["applicability"], found[0]["limitations"]), ("heavy tails", "slows peaks"))
        self.assertNotIn("windy", [entry["id"] for entry in found])
        found = self.ok("search_experience", query="irradiance gating of ramps", scope="empiricals")["entries"]
        self.assertEqual([(entry["id"], entry["source"]) for entry in found], [("e1", "empiricals/pv")])
        self.assertEqual(self.error("search_experience", query="x", scope="secret"), "INVALID_ARG")

    def test_the_built_in_priors_cover_the_symptoms_and_prescribe_no_region(self) -> None:
        entries = ExperienceStore().entries("priors")
        self.assertLessEqual({symptom.value for symptom in Symptom}, {tag for entry in entries for tag in entry["tags"]})
        self.assertTrue(all(entry["lesson"] and entry["applicability"] and entry["limitations"] for entry in entries))
        self.assertNotIn("->", json.dumps(entries))
        self.assertTrue(self.ok("search_experience", query="ramp forecast comes late")["entries"])

    def test_a_bad_library_is_refused_with_all_its_problems(self) -> None:
        self.store()
        (self.root / "kb/priors/pv/bad.jsonl").write_text('{"id": "x"}\nnot json\n', encoding="utf-8")
        with self.assertRaises(ExperienceError) as caught:
            ExperienceStore(self.root / "kb", "pv")
        self.assertEqual(str(caught.exception).count("bad.jsonl"), 2)
        for arguments in ((self.root / "missing", "pv"), (self.root / "kb", "../pv")):
            with self.assertRaises(ExperienceError):
                ExperienceStore(*arguments)

    def test_insights_belong_to_their_branch(self) -> None:
        self.ok("write_insight", note="Shared: gates need a warm-up.", tags=["moe"])
        children = []
        for name in ("left", "right"):
            (self.root / name).mkdir()
            children.append(ToolRegistry(self.ctx.fork_to(self.root / name), OPTIONAL))
        children[0].dispatch("write_insight", {"note": "Left: gates collapse at high learning rates."})

        def seen(tools: ToolRegistry) -> list[str]:
            response = tools.dispatch("search_experience", {"query": "gates", "scope": "insights", "top_k": 5})
            return sorted(entry["lesson"].split(":")[0] for entry in (response.result or {})["entries"])

        self.assertEqual([seen(children[0]), seen(children[1]), seen(self.tools)], [["Left", "Shared"], ["Shared"], ["Shared"]])
        stored = [(tools.ctx.snapshots_root / "insights/insights.jsonl") for tools in (children[0], self.tools)]
        self.assertEqual([len(path.read_text(encoding="utf-8").splitlines()) for path in stored], [2, 1])

    def test_an_insight_survives_the_fold_and_reaches_the_trace(self) -> None:
        env = SolarEvoEnv(self.context(), enabled_tools=["search_experience", "write_insight"])
        env.reset()
        env.step(act(call("write_insight", note="Dropout is not the problem here.")))
        env.step(act(patch()))
        env.step(act(rollback("exp_0")))
        observations, *_ = env.step(act(call("search_experience", query="dropout", scope="insights")))
        (entry,) = json.loads(observations[0]["content"])["result"]["entries"]
        self.assertEqual((entry["source"], entry["lesson"]), ("insights", "Dropout is not the problem here."))
        self.assertEqual([item["lesson"] for item in env.episode_record()["insights"]], ["Dropout is not the problem here."])

    def test_insights_are_short_new_and_few(self) -> None:
        self.assertEqual(self.error("write_insight", note="x" * 2000), "INSIGHT_TOO_LONG")
        self.assertEqual(self.error("write_insight", note="no"), "INVALID_ARG")
        self.assertEqual(self.error("write_insight", note="A fine observation.", tags=[1]), "INVALID_ARG")
        self.ok("write_insight", note="A fine observation.")
        self.assertEqual(self.error("write_insight", note="a  fine observation."), "DUPLICATE_INSIGHT")
        for i in range(19):
            self.ok("write_insight", note=f"Observation number {i}.")
        self.assertEqual(self.error("write_insight", note="One too many of them."), "INSIGHT_LIMIT")


if __name__ == "__main__":
    unittest.main()
