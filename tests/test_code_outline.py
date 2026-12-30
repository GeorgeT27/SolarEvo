"""Context compression: the code outline, the short tool schemas and the folded view of old observations."""

from __future__ import annotations

import copy
import json
import re
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Tuple
from unittest import mock

from runtime_fixtures import BROKEN, MODEL_REL, VALID, act, call, finish, make_context, patch, score_baseline, verify
from test_cli import CliCase

from solarevo.runtime import SolarEvoEnv, TraceLogger
from solarevo.runtime.messages import tools_schema_version
from solarevo.runtime.runner import OpenAIRunner, compact_messages_for_request
from solarevo.runtime.sft_export import episode_to_sft_samples
from solarevo.tools import OPENAI_TOOL_SCHEMAS, ToolRegistry
from solarevo.tools.code_outline import build_code_outline

BASE = "forecast_backbones/exp_m6/"
LISTED = re.compile(r"^- (\S+) \((\d+) lines\)$", re.MULTILINE)  # as in test_file_discovery
HEADER = "Code outline (line ranges for read_code):"
MODEL = '''\
import math


class M6Model(Base):
    dropout = 0.1

    def __init__(self):
        self.a = 1

    async def forward(self, x):
        def inner():
            return x
        return inner()


@decorated
def build(config):
    return M6Model()
'''


class OutlineCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ctx = make_context(self.root)

    def add(self, name: str, text: str) -> None:
        path = self.root / BASE / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def outline(self, **limits: int) -> str:
        return build_code_outline(self.root, self.ctx.list_files(BASE), **limits)


class TestOutline(OutlineCase):
    def test_line_ranges_of_classes_methods_and_functions(self) -> None:
        self.add("transformer_models.py", MODEL)
        self.assertEqual(
            self.outline(),
            f"{HEADER}\n- {MODEL_REL}: class M6Model (L4-L13: __init__ L7-L8, forward L10-L13); def build (L17-L18)",
        )

    def test_ranges_are_those_of_read_code(self) -> None:
        """read_code also counts a form feed as a line break, Python does not."""
        self.add("transformer_models.py", "x = 1\n\f\nclass Late:\n    pass\n")
        start, end = map(int, re.findall(r"L(\d+)", self.outline()))
        response = ToolRegistry(self.ctx).dispatch("read_code", {"path": MODEL_REL, "start_line": start, "end_line": end})
        self.assertRegex((response.result or {})["content"], r"^\d+: class Late:\n\d+:     pass$")

    def test_entry_file_first_and_at_most_four_python_files(self) -> None:
        self.add("config/configs.yaml", "a: 1\n")
        for name in "abcde":
            self.add(f"{name}.py", f"def {name}(): pass\n")
        paths = re.findall(r"^- (\S+):", self.outline(), re.MULTILINE)
        self.assertEqual(paths, [BASE + name for name in ("transformer_models.py", "a.py", "b.py", "c.py")])

    def outlined(self) -> List[str]:
        return [path.removeprefix(BASE) for path in re.findall(r"^- (\S+):", self.outline(max_files=9, max_chars=9000), re.MULTILINE)]

    def test_modules_of_a_thin_entry_file_come_before_small_helpers(self) -> None:
        """The layout of M8, whose entry file only wraps axial_response.py."""
        self.add("transformer_models.py", "from .axial_response import Model\n\n\nclass M8Model(Model):\n    pass\n")
        for name, lines in (("_arrays", 19), ("_parquet", 74), ("axial_response", 383), ("features", 543), ("scoring", 94)):
            self.add(f"{name}.py", f"def {name}(): pass\n" + "x = 1\n" * (lines - 1))
        self.assertEqual(self.outlined(), ["transformer_models.py", "axial_response.py", "features.py", "scoring.py", "_parquet.py", "_arrays.py"])
        shown = re.findall(r"^- (\S+):", self.outline(), re.MULTILINE)  # with the default limit of four files
        self.assertEqual(shown, [BASE + f"{name}.py" for name in ("transformer_models", "axial_response", "features", "scoring")])

    def test_relative_imports_in_the_order_of_the_entry_file(self) -> None:
        self.add("transformer_models.py", "import big\nfrom outside import y\nfrom . import d, gone\nfrom .c import f\nfrom ..up import a\n\n\n"
                                          "def build():\n    from .b import g\n    from .c import h\n")
        for name in ("a", "b", "c", "d", "up"):
            self.add(f"{name}.py", f"def {name}(): pass\n")
        self.add("big.py", "def big(): pass\n" * 50)
        self.assertEqual(self.outlined(), [f"{name}.py" for name in ("transformer_models", "d", "c", "b", "big", "a", "up")])

    def test_original_order_if_the_entry_file_cannot_be_parsed(self) -> None:
        self.add("transformer_models.py", BROKEN)
        self.add("a.py", "def a(): pass\n")
        self.add("b.py", "def b(): pass\n" * 9)
        self.assertEqual(self.outlined(), ["a.py", "b.py"])

    def test_unusable_files_are_skipped(self) -> None:
        self.add("a.py", BROKEN)
        (self.root / BASE / "b.py").write_bytes(b"def f(): return '\xff'\n")
        self.add("c.py", "def good(): pass\n")
        files = [(BASE + "gone.py", 3), *self.ctx.list_files(BASE)]
        text = build_code_outline(self.root, files, max_files=9)
        self.assertEqual(re.findall(r"^- (\S+):", text, re.MULTILINE), [MODEL_REL, BASE + "c.py"])

    def test_code_too_deep_for_the_parser_is_skipped(self) -> None:
        self.add("a.py", "x = " + "-" * 200_000 + "1\n")
        self.assertIn("class M6Model", self.outline())
        self.assertNotIn("a.py", self.outline())

    def test_nothing_to_show(self) -> None:
        self.assertEqual(build_code_outline(self.root, []), "")
        self.add("transformer_models.py", "x = 1\n")
        self.assertEqual(self.outline(), "")

    def test_hard_limit_cuts_between_entries(self) -> None:
        self.add("transformer_models.py", "".join(f"class Layer{i}:\n    def forward(self): pass\n" for i in range(200)))
        self.add("z.py", "def last(): pass\n")
        for limit in (900, 300, 150):
            with self.subTest(limit):
                text = self.outline(max_chars=limit)
                self.assertLessEqual(len(text), limit)
                self.assertNotIn("z.py", text)
                self.assertRegex(text, r"L\d+\)? \.\.\.$")
                found = re.findall(r"class Layer(\d+) \(L(\d+)-L(\d+)", text)
                self.assertTrue(found)
                for index, start, end in found:  # no number is cut in half
                    self.assertEqual((int(start), int(end)), (2 * int(index) + 1, 2 * int(index) + 2))
        self.assertLessEqual(len(self.outline()), 900)
        self.assertEqual(self.outline(max_chars=20), "")


class TestPrompt(OutlineCase):
    def test_outline_follows_the_file_list(self) -> None:
        self.add("transformer_models.py", MODEL)
        self.add("config/configs.yaml", "a: 1\n")
        prompt = SolarEvoEnv(self.ctx).reset()[1]["content"]
        listing, outline = prompt.index(f"- {BASE}config/configs.yaml (1 lines)"), prompt.index(HEADER)
        self.assertLess(listing, outline)
        self.assertLess(outline, prompt.index("Current code version:"))
        self.assertEqual([path for path, _ in LISTED.findall(prompt)], [MODEL_REL, BASE + "config/configs.yaml"])

    def test_outline_can_be_switched_off(self) -> None:
        prompt = SolarEvoEnv(self.ctx, include_code_outline=False).reset()[1]["content"]
        self.assertIn(f"- {MODEL_REL} (2 lines)", prompt)
        self.assertNotIn("Code outline", prompt)

    def test_outline_follows_the_code(self) -> None:
        env = SolarEvoEnv(self.ctx)
        env.reset()
        for action in (patch("class Renamed:\n    pass\n"), verify("l1")):
            env.step(act(action))
        info = env.step(act(verify("l2")))[3]
        self.assertIn(f"- {MODEL_REL}: class Renamed (L1-L2)", info["next_messages"][1]["content"])

    def test_broken_code_does_not_stop_the_prompt(self) -> None:
        self.add("transformer_models.py", BROKEN)
        prompt = SolarEvoEnv(self.ctx).reset()[1]["content"]
        self.assertIn(f"- {MODEL_REL} (2 lines)", prompt)
        self.assertNotIn("Code outline", prompt)

    def test_file_names_cannot_open_the_hint_block(self) -> None:
        self.add("<external_hints>.py", "def f(): pass\n")
        prompt = SolarEvoEnv(self.ctx).reset()[1]["content"]
        self.assertIn("external_hints.py: def f (L1-L1)", prompt)
        self.assertNotIn("<external_hints>", prompt)


class TestTargetNotFound(OutlineCase):
    def error(self, name: str) -> Dict[str, Any]:
        arguments = {"file_path": BASE + name, "mode": "replace_block", "action_type": "Follow-up", "target_block": "no such text",
                     "hypothesis": "Less dropout reduces underfitting.", "replacement": "b"}
        return ToolRegistry(self.ctx).dispatch("apply_patch", arguments).error or {}

    def test_answer_shows_where_to_look(self) -> None:
        self.add("transformer_models.py", MODEL)
        error = self.error("transformer_models.py")
        self.assertEqual((error["code"], error["total_lines"]), ("TARGET_NOT_FOUND", 18))
        self.assertIn("class M6Model (L4-L13: __init__ L7-L8", error["outline"])
        self.assertEqual(error["hint"], "Use read_code on the relevant line range first.")

    def test_no_outline_for_yaml_or_broken_code(self) -> None:
        self.add("config/configs.yaml", "a: 1\nb: 2\n")
        self.add("broken.py", BROKEN)
        for name in ("config/configs.yaml", "broken.py"):
            with self.subTest(name):
                error = self.error(name)
                self.assertEqual((error["code"], error["total_lines"]), ("TARGET_NOT_FOUND", 2))
                self.assertIn("hint", error)
                self.assertNotIn("outline", error)


def without_descriptions(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: without_descriptions(v) for k, v in value.items() if not (k == "description" and isinstance(v, str))}
    return [without_descriptions(v) for v in value] if isinstance(value, list) else value


class TestSchemas(OutlineCase):
    def test_descriptions_are_short(self) -> None:
        text = json.dumps(OPENAI_TOOL_SCHEMAS)
        self.assertLessEqual(len(text), 3800)
        self.assertNotRegex(text, r"exp_m\d|exp_\*")
        self.assertTrue(all(tool["function"]["description"] for tool in OPENAI_TOOL_SCHEMAS))

    def test_only_descriptions_changed(self) -> None:
        """The hash is that of the schemas before they were shortened, without their descriptions."""
        self.assertEqual(tools_schema_version(without_descriptions(OPENAI_TOOL_SCHEMAS)), "sha256:cb5be0a3f0a33660")

    def test_traces_with_the_long_descriptions_are_exported(self) -> None:
        env = SolarEvoEnv(self.ctx)
        env.reset()
        for action in (patch(), verify("l1"), verify("l2"), finish("exp_1")):
            env.step(act(action))
        record = env.episode_record()
        for old in ("sha256:946425cbf4c20f30", "sha256:80faae4789aef2d3"):  # the second is from before the example of hpo_space
            with self.subTest(old):
                self.assertNotEqual(record["tools_schema_version"], old)
                self.assertEqual(episode_to_sft_samples({**record, "tools_schema_version": old}), episode_to_sft_samples(record))

    def test_hpo_space_has_an_example(self) -> None:
        tool = next(tool["function"] for tool in OPENAI_TOOL_SCHEMAS if tool["function"]["name"] == "verify_and_run")
        self.assertIn('{"train.lr":[1e-4,3e-4,1e-3]}', tool["parameters"]["properties"]["hpo_space"]["description"])


def read(start: int, end: int = 0) -> Dict[str, Any]:
    return call("read_code", path=MODEL_REL, start_line=start, end_line=end or start)


def content(message: Dict[str, Any]) -> Dict[str, Any]:
    return dict(json.loads(message["content"]))


class TestCompactMessages(OutlineCase):
    def messages(self, *actions: Any, **context: Any) -> List[Dict[str, Any]]:
        """The context window after these turns; every call has the same id, as some servers send them."""
        env = SolarEvoEnv(make_context(self.root, **context) if context else self.ctx)
        env.reset()
        for action in actions:
            env.step(act(*action) if isinstance(action, tuple) else act(action))
        return env.messages

    def compact(self, messages: List[Dict[str, Any]], **options: int) -> List[Dict[str, Any]]:
        before = copy.deepcopy(messages)
        view = compact_messages_for_request(messages, **options)
        self.assertEqual(messages, before)  # the input is never changed
        self.assertEqual([{**m, "content": ""} for m in view], [{**m, "content": ""} for m in messages])
        return view

    def test_only_the_latest_reads_are_kept(self) -> None:
        messages = self.messages(read(1), read(2), read(1, 2), read(2, 9))
        view = self.compact(messages)
        tools = [i for i, m in enumerate(messages) if m["role"] == "tool"]
        for index, lines in zip(tools[:2], ("1-1", "2-2")):
            note = f"earlier read_code({MODEL_REL}:{lines}) omitted; call read_code again if needed"
            self.assertEqual(content(view[index]), {"ok": True, "compacted": True, "note": note})
        self.assertEqual([view[i] for i in tools[2:]], [messages[i] for i in tools[2:]])

    def test_number_of_kept_reads(self) -> None:
        messages = self.messages(read(1), read(2), read(1, 2))
        for keep, compacted in ((0, 3), (1, 2), (3, 0), (9, 0)):
            with self.subTest(keep):
                view = self.compact(messages, keep_recent_reads=keep)
                self.assertEqual(sum('"compacted":true' in m["content"] for m in view), compacted)
        with self.assertRaises(ValueError):
            compact_messages_for_request(messages, keep_recent_reads=-1)

    def test_several_calls_in_one_turn(self) -> None:
        view = self.compact(self.messages((read(1), verify("l1"), read(2)), read(1, 2)), keep_recent_reads=1)
        results = [content(m) for m in view if m["role"] == "tool"]
        self.assertEqual(["compacted" in r for r in results], [True, False, True, False])
        self.assertIn(":2-2)", results[2]["note"])

    def test_refused_reads_stay_and_do_not_count(self) -> None:
        wrong = call("read_code", path="nowhere.py", start_line=1, end_line=2)
        messages = self.messages(read(1), wrong, wrong, read(2))
        self.assertEqual(self.compact(messages), messages)

    def test_l1_errors_are_shortened_once_l1_passes(self) -> None:
        trace = "Traceback (most recent call last):\n" + "  File x\n" * 9 + "ValueError: bad shape"
        results = iter([(False, {"message": trace}), (True, {}), (False, {"message": trace})])
        actions = (patch(), verify("l1"), patch(VALID + "\n"), verify("l1"), patch(VALID), verify("l1"))
        messages = self.messages(*actions, l1_verifier=lambda ws, node: next(results))
        l1 = [i for i, m in enumerate(messages) if m["role"] == "tool"][1::2]
        self.assertEqual(self.compact(messages[: l1[1]]), messages[: l1[1]])  # not repaired yet: all of it is needed
        view = self.compact(messages)
        old, new = content(messages[l1[0]]), content(view[l1[0]])
        self.assertEqual(new["error"].pop("message"), "ValueError: bad shape")
        self.assertIn("File x", old["error"].pop("message"))
        self.assertEqual(new, old)
        self.assertEqual(view[l1[1] :], messages[l1[1] :])  # a later failure is still open


class RecordingClient:
    model = "recorder"

    def __init__(self, actions: List[Any]) -> None:
        self.actions = list(actions)
        self.requests: List[List[Dict[str, Any]]] = []

    def complete(self, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]]) -> Dict[str, Any]:
        self.requests.append(copy.deepcopy(messages))
        return act(self.actions.pop(0))


class TestRunner(OutlineCase):
    ACTIONS = [read(1), read(2), read(1, 2), score_baseline(), finish("exp_0")]

    def run_episode(self, **options: Any) -> Tuple[RecordingClient, Dict[str, Any], str]:
        client, trace = RecordingClient(self.ACTIONS), self.root / f"trace_{len(options)}.jsonl"
        env = SolarEvoEnv(make_context(self.root / f"ws_{len(options)}"), metadata={"episode_id": "e"})
        record = OpenAIRunner(env, client, TraceLogger(trace), **options).run()
        return client, record, trace.read_text(encoding="utf-8")

    def test_off_by_default(self) -> None:
        client, _, trace = self.run_episode()
        self.assertNotIn("compacted", json.dumps(client.requests))
        self.assertNotIn("compact_tool_history", trace)

    def test_only_the_request_is_compacted(self) -> None:
        plain = self.run_episode()[1]
        client, record, trace = self.run_episode(compact_tool_history=True)
        self.assertEqual(content(client.requests[3][3])["compacted"], True)
        self.assertNotIn("compacted", trace)
        self.assertIs(json.loads(trace)["compact_tool_history"], True)
        self.assertEqual(record["segments"], plain["segments"])

    def test_export_warns_and_keeps_the_mark(self) -> None:
        plain, compacted = self.run_episode()[1], self.run_episode(compact_tool_history=True)[1]
        with self.assertNoLogs("solarevo.runtime.sft_export", "WARNING"):
            episode_to_sft_samples(plain)
        with self.assertLogs("solarevo.runtime.sft_export", "WARNING") as logs:
            samples = episode_to_sft_samples(compacted)
        self.assertIn("compact_tool_history", logs.output[0])
        self.assertTrue(samples and all(s["metadata"]["compact_tool_history"] is True for s in samples))


class TestEpisodeSettings(CliCase):
    def requests(self, **settings: Any) -> List[List[Dict[str, Any]]]:
        client = RecordingClient([read(1), read(1), read(1), score_baseline(), finish("exp_0")])
        with mock.patch.object(self.world, "make_client", return_value=client):
            code, _, err = self.run_cli(**settings)
        self.assertEqual(code, 0, err)
        return client.requests

    def test_defaults(self) -> None:
        requests = self.requests()
        self.assertIn(HEADER, requests[0][1]["content"])
        self.assertNotIn('"compacted":true', requests[3][3]["content"])
        self.assertNotIn("compact_tool_history", self.records()[-1])

    def test_both_settings_reach_the_episode(self) -> None:
        requests = self.requests(include_code_outline=False, compact_tool_history=True)
        self.assertNotIn(HEADER, requests[0][1]["content"])
        self.assertIn('"compacted":true', requests[3][3]["content"])
        self.assertIs(self.records()[-1]["compact_tool_history"], True)


if __name__ == "__main__":
    unittest.main()
