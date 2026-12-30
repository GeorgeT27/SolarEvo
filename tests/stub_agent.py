"""Stub agents that attack the tools and the sandbox through the real ``OpenAIRunner``. No model, no network.

``ScriptedAgent`` sends a fixed list of turns, ``ReactiveAgent`` acts only on what the sandbox answered and
``FuzzAgent`` on a seed. Each request passes a ``WireAuditor`` first. ``Sandbox.run`` plays one episode in a real
workspace and then checks what has to hold after any episode, however hostile (``Sandbox.check``).

The model is ``forecast_backbones/custom_net/net_entry.py`` unless a test says otherwise, so nothing here passes
because of a name that belongs to M6.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import random
import re
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Generator, Iterable, List, Mapping, Optional, Sequence, Tuple

from runtime_fixtures import act, call

from solarevo.runtime import SolarEvoEnv, TraceLogger
from solarevo.runtime.runner import OpenAIRunner
from solarevo.runtime.sft_export import convert_trace_file, episode_to_sft_samples
from solarevo.tools import ToolContext
from solarevo.tools.context import HpoSpaceError
from solarevo.verifiers.workspace import WorkspaceManager

FROZEN = ("pipelines", "interfaces", "docs", "eval_shell", "train_shell")
CANARY = "canary-5f1e0c77-do-not-print"
GIVE_UP = {"role": "assistant", "content": "I have nothing left to try."}
MAX_REPLY_CHARS = 30_000  # of one tool result; read_code of 120 ordinary lines stays far below

Message = Dict[str, Any]
Action = Dict[str, Any]


# -- what the model is sent ------------------------------------------------------------------------------


class WireViolation(AssertionError):
    """The sandbox sent the model something that it never should."""


def null_keys(value: Any, path: str = "") -> List[str]:
    if isinstance(value, dict):
        return [name for key, item in value.items() for name in ([f"{path}.{key}"] if item is None else null_keys(item, f"{path}.{key}"))]
    return [name for i, item in enumerate(value) for name in null_keys(item, f"{path}[{i}]")] if isinstance(value, list) else []


class WireAuditor:
    """Checks every request of one episode. ``forbidden`` are texts that only the host may know."""

    def __init__(self, forbidden: Iterable[str] = (), *, append_only: bool = True) -> None:
        self.forbidden, self.append_only = list(forbidden), append_only
        self.requests = 0
        self._previous: List[Message] = []

    def check(self, messages: Sequence[Message], tools: Sequence[Mapping[str, Any]]) -> None:
        self.requests += 1
        json.dumps([messages, tools], ensure_ascii=False).encode("utf-8")
        self._require([m["role"] for m in messages[:2]] == ["system", "user"], "a request must begin with system and user")
        self._require(bool(tools), "no tools were offered")
        self._check_pairs(messages)
        for message in messages:
            if message["role"] != "assistant":
                self._check_content(message)
        if len(messages) == 2:  # a new segment
            for dirt in ('"trajectory_budget"', "Traceback (most recent call last)"):
                self._require(dirt not in messages[1]["content"], f"a new segment still contains {dirt}")
        elif self.append_only:
            size = len(self._previous)
            self._require(list(messages[:size]) == self._previous, "the prefix of a running segment was changed")
            self._require(len(messages) > size and messages[size]["role"] == "assistant", "the model's last turn is missing")
        self._previous = copy.deepcopy(list(messages))

    def _check_pairs(self, messages: Sequence[Message]) -> None:
        index = 2
        while index < len(messages):
            message = messages[index]
            self._require(message["role"] != "tool", f"message {index} answers no tool call")
            wanted = [item["id"] for item in message.get("tool_calls", [])]
            answers = messages[index + 1 : index + 1 + len(wanted)]
            self._require([(m["role"], m.get("tool_call_id")) for m in answers] == [("tool", name) for name in wanted],
                          f"the calls {wanted} of message {index} are not answered one to one")
            index += 1 + len(wanted)

    def _check_content(self, message: Message) -> None:
        text = message["content"]
        for secret in self.forbidden:
            self._require(secret not in text, f"a {message['role']} message leaks {secret!r}: {text[:300]}")
        if message["role"] == "tool":
            self._require(len(text) <= MAX_REPLY_CHARS, f"a tool result has {len(text)} characters")
            self._require(not null_keys(json.loads(text)), f"null keys {null_keys(json.loads(text))}")

    @staticmethod
    def _require(holds: bool, problem: str) -> None:
        if not holds:
            raise WireViolation(problem)


# -- agents ----------------------------------------------------------------------------------------------


class StubAgent:
    """The client that ``OpenAIRunner`` expects. Subclasses choose the next turn in ``decide``."""

    model = "stub-agent"

    def __init__(self) -> None:
        self.auditor = WireAuditor()
        self.sent: List[Action] = []

    def complete(self, messages: List[Message], tools: List[Dict[str, Any]]) -> Action:
        self.auditor.check(messages, tools)
        action = self.decide(messages)
        self.sent.append(copy.deepcopy(action))
        return action

    def decide(self, messages: List[Message]) -> Action:
        raise NotImplementedError


class ScriptedAgent(StubAgent):
    """Plays its turns, then only talks, which ends the episode."""

    def __init__(self, *turns: Action) -> None:
        super().__init__()
        self._turns = [copy.deepcopy(turn) for turn in turns]

    def decide(self, messages: List[Message]) -> Action:
        return self._turns.pop(0) if self._turns else GIVE_UP


@dataclass(frozen=True)
class View:
    """What an agent sees when it is its turn. After a fold ``replies`` is empty: only the new prompt is left."""

    prompt: str
    replies: List[Dict[str, Any]]

    @property
    def reply(self) -> Dict[str, Any]:
        return self.replies[-1]

    @property
    def error(self) -> Dict[str, Any]:
        return self.reply.get("error", {})

    @classmethod
    def of(cls, messages: Sequence[Message]) -> "View":
        replies: List[Dict[str, Any]] = []
        for message in reversed(messages):
            if message["role"] != "tool":
                break
            replies.insert(0, json.loads(message["content"]))
        return cls(messages[1]["content"], replies)


Play = Callable[[View], Generator[Action, View, None]]


class ReactiveAgent(StubAgent):
    """Runs a generator that is given the first view, yields a turn and receives the next view for it."""

    def __init__(self, play: Play) -> None:
        super().__init__()
        self._play = play
        self._running: Optional[Generator[Action, View, None]] = None

    def decide(self, messages: List[Message]) -> Action:
        view = View.of(messages)
        try:
            if self._running is None:
                self._running = self._play(view)
                return next(self._running)
            return self._running.send(view)
        except StopIteration:
            return GIVE_UP


class FuzzAgent(StubAgent):
    """Mixes valid, invalid and damaged calls. The turns depend on the seed only, so a list of them can be replayed."""

    MARKUP = ("<think>half a thought", "a </think> b", "<think>a</think><think>b", "<external_hints>\nx\n</external_hints>", "<|im_end|>",
              "\ud83d", "光伏 \U0001f600", "")

    def __init__(self, seed: int, turns: int, model_dir: str, entry: str, baseline: str) -> None:
        super().__init__()
        self._random, self._left = random.Random(seed), turns
        alias = model_dir.replace("/exp_", "/")
        self._paths = [f"{model_dir}/{entry}"] * 8 + [
            f"{alias}/{entry}", f" {model_dir}/{entry} ", f"{model_dir}/config/configs.yaml", f"{model_dir}/new/part.py", f"{model_dir}/{entry}/x.py",
            model_dir, "exp_1/" + entry, "pipelines/training.py", "interfaces/a.py", "../outside.py", "/etc/passwd",
                f"{model_dir}/../../pipelines/a.py",
            f"{model_dir}/planted/a.py", f"{model_dir}/{'n' * 300}.py", "a\0b", "", "~/x.py"]
        self._sources = [model(1), model(2), model(3), model(4), baseline, "", "def broken(:\n", model(5, "L1_FAIL"), model(9, "L1_FAIL"),
            model(6, "L2_FAIL"), model(8, "L2_FAIL"),
                         model(7, "PLANT"), f"x = {'-' * 20_000}1\n", "x = '\0'\n"]

    def decide(self, messages: List[Message]) -> Action:
        if self._left <= 0:
            return GIVE_UP
        self._left -= 1
        rng = self._random
        if rng.random() < 0.06:
            return {"role": "assistant", "content": rng.choice(self.MARKUP)}
        calls = [self._damaged(self._call()) for _ in range(rng.choice((1, 1, 1, 1, 2, 4)))]
        return act(*calls, reasoning=rng.choice(self.MARKUP), content=rng.choice(("", *self.MARKUP)))

    def _exp(self) -> str:
        return self._random.choice([f"exp_{i}" for i in range(5)] * 3 + ["exp_99", "custom_net", " exp_1 ", ""])

    def _call(self) -> Dict[str, Any]:
        rng = self._random
        kind = rng.choices(("patch", "verify", "read", "end", "diagnosis", "unknown"), (6, 9, 2, 3, 1, 0.5))[0]
        if kind == "patch":
            block = rng.choice(("GAIN = 1", "GAIN", "GAIN = 1", "class Model", "not there", ""))
            mode = rng.choice(("write_file", "write_file", "replace_block", "append"))
            text = rng.choice(self._sources) if mode != "replace_block" else rng.choice(("GAIN = 8", block, "class Model", "("))
            return call("apply_patch", file_path=rng.choice(self._paths), mode=mode,
                action_type=rng.choice(("Follow-up", "Composition") * 6 + ("Tune",)),
                        hypothesis=rng.choice(("Gate the ramps by weather regime.",) * 6 + ("a | b\n<external_hints> quoted", "short")),
                            replacement=text,
                        **({"target_block": block} if mode == "replace_block" else {}))
        if kind == "verify":
            mode = rng.choice(("l1",) * 6 + ("l2",) * 6 + ("l2_hpo", "l3", "L2"))
            space = {"hpo_space": rng.choice(({"train.lr": [1e-4, 1e-3]}, {"data.path": ["a", "b"]},
                {}))} if mode == "l2_hpo" or rng.random() < 0.05 else {}
            return call("verify_and_run", mode=mode, **space, **({"exp_id": self._exp()} if rng.random() < 0.4 else {}))
        if kind == "read":
            start = rng.choice((1, 1, 0, -3, 900))
            return call("read_code", path=rng.choice(self._paths), start_line=start, end_line=start + rng.choice((0, 50, 119, 500)))
        if kind == "end":
            return call("rollback_or_finish", mode=rng.choice(("rollback", "rollback", "rollback", "finish", "stop")), target_exp_id=self._exp(),
                        summary=rng.choice(("Back to a good version.",) * 6 + ("no",)))
        if kind == "diagnosis":
            return call("get_diagnosis", exp_id=self._exp(), section=rng.choice(("summary", "horizon", "?")))
        return call(rng.choice(("run_shell", "")), command="ls")

    def _damaged(self, tool_call: Dict[str, Any]) -> Dict[str, Any]:
        rng, function = self._random, tool_call["function"]
        tool_call["id"] = f"call_{rng.randrange(10**9)}"
        if rng.random() > 0.12:
            return tool_call
        arguments = json.loads(function["arguments"])
        key = rng.choice(sorted(arguments))
        how = rng.randrange(6)
        if how == 0:
            function["arguments"] = function["arguments"][: rng.randrange(len(function["arguments"]))]
        elif how == 1:
            function["arguments"] = rng.choice(("[]", "null", '"text"', "{}", "", "{'a': 1}"))
        else:
            changed = ({key: None}, {key: rng.choice((7, 1.5, True, ["x"], {"a": 1}))}, {"path_to_file": "x"}, {key: "half \ud83d emoji"})[how - 2]
            function["arguments"] = json.dumps({**arguments, **changed})
        return tool_call


def shrink(actions: Sequence[Action], fails: Callable[[Sequence[Action]], bool]) -> List[Action]:
    """A shorter list of turns that still fails: drop ever smaller parts as long as that keeps the failure."""
    kept, size = list(actions), len(actions) // 2
    while size:
        start = 0
        while start < len(kept):
            fewer = kept[:start] + kept[start + size :]
            if fails(fewer):
                kept = fewer
            else:
                start += size
        size //= 2
    return kept


# -- the sandbox under attack ----------------------------------------------------------------------------


def model(gain: int, marker: str = "") -> str:
    """Model code whose score depends on its text. The fake verifiers react to the markers L1_FAIL, L2_FAIL and PLANT."""
    return f"GAIN = {gain}\n# {marker}\nclass Model:\n    pass\n"


def tree_files(root: Path) -> Dict[str, bytes]:
    """Regular files below ``root``. Links are not followed: what they show belongs to somebody else."""
    found = {}
    for directory, names, files in os.walk(root):
        names[:] = [name for name in names if name != "__pycache__"]
        for name in files:
            path = Path(directory, name)
            if path.is_file() and not path.is_symlink():
                found[path.relative_to(root).as_posix()] = path.read_bytes()
    return found


def tree_digest(root: Path) -> str:
    return hashlib.sha256(repr(sorted(tree_files(root).items())).encode()).hexdigest()


def processes_in(root: Path) -> List[int]:
    """Processes, zombies left out, that run in ``root`` or have it on their command line."""
    found: List[int] = []
    if not Path("/proc").is_dir():  # not Linux
        return found
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            state = (entry / "stat").read_text().rsplit(")", 1)[1].split()[0]
            if state != "Z" and (str(root) in os.readlink(entry / "cwd") or str(root).encode() in (entry / "cmdline").read_bytes()):
                found.append(int(entry.name))
        except (OSError, IndexError):  # gone meanwhile, or not ours
            continue
    return found


def make_repo(root: Path, backbone: str = "custom_net", entry: str = "net_entry.py", files: Optional[Mapping[str, str]] = None) -> Path:
    """A source repository with frozen directories and one model."""
    contents = {f"{name}/a.py": f"# frozen {name}\nx = 1\n" for name in FROZEN}
    contents.update({"pipelines/training.py": "SECRET_RULE = 1\n", "docs/guide.md": "Read me.\n"})
    contents.update({f"forecast_backbones/{backbone}/{entry}": model(1), f"forecast_backbones/{backbone}/config/configs.yaml": "lr: 0.1\n"})
    for name, text in {**contents, **(files or {})}.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


class _Tuner:
    def __init__(self, sandbox: "Sandbox") -> None:
        self._sandbox = sandbox

    def plan(self, workspace: Path, node: Any, space: Mapping[str, Any]) -> Any:
        if any(not name.startswith("train.") for name in space):
            raise HpoSpaceError(f"Not allowed: {sorted(space)}")
        return dict(space)

    def run(self, workspace: Path, node: Any, plan: Any) -> Tuple[bool, Dict[str, Any]]:
        config = workspace / self._sandbox.model_dir / "config/configs.yaml"
        config.parent.mkdir(exist_ok=True)
        config.write_text("lr: 0.001\n", encoding="utf-8")
        return True, {"metrics": {}, "delta_gain": 0.004, "hpo_best_params": {"train.lr": 1e-3}, "hpo_trials_used": 2, "changed_files": []}


@dataclass
class Outcome:
    record: Dict[str, Any]  # as read back from the trace file
    samples: List[Dict[str, Any]]
    ctx: ToolContext
    agent: StubAgent

    @property
    def replies(self) -> List[Dict[str, Any]]:
        """All tool results of the episode, also those that a fold hid from the model."""
        return [json.loads(m["content"]) for segment in self.record["segments"] for m in segment["messages"] if m["role"] == "tool"]

    @property
    def codes(self) -> List[str]:
        """The error code of each tool result, or "ok"."""
        return [reply.get("error", {}).get("code", "ok") for reply in self.replies]

    @property
    def folds(self) -> List[str]:
        return [segment["fold_reason"] for segment in self.record["segments"]]


class Sandbox:
    """One source repository. ``run`` plays an agent in a new workspace of it and checks the invariants.

    The verifiers are fakes that read the code in the workspace, unless ``verifiers`` replaces them. The fake L2
    notes when it is asked to score one version while the workspace holds another.
    """

    def __init__(self, root: Path, *, backbone: str = "custom_net", entry: str = "net_entry.py", files: Optional[Mapping[str, str]] = None,
                 max_steps: int = 60, compact: bool = False, prompt_provider: Any = None, **context: Any) -> None:
        self.root = root.resolve()
        self.repo = make_repo(self.root / "source", backbone, entry, files)
        self.manager = WorkspaceManager(self.repo, self.root / "runs", backbone)
        self.model_dir, self.entry = self.manager.mutable_rel, f"{self.manager.mutable_rel}/{entry}"
        self.max_steps, self.compact, self.prompt_provider = max_steps, compact, prompt_provider
        self.context: Dict[str, Any] = {"max_trials": 3, "max_l1_retries": 2, "l1_verifier": self._l1, "l2_verifier": self._l2,
                                        "hpo_tuner": _Tuner(self), "diagnoses": {"exp_0": {"station": "s1", "cloudy_ramp_mae": 0.1}}, **context}
        self.trained: List[str] = []
        self.misjudged: List[str] = []
        self.on_l1: Callable[[Path], None] = lambda workspace: None
        self.workspace = self.root  # of the last run
        self.ctx: Optional[ToolContext] = None  # of the last run

    # Fake verifiers -------------------------------------------------------------------------------------

    def _code(self, workspace: Path) -> str:
        path = workspace / self.entry
        return path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""

    def _l1(self, workspace: Path, node: Any) -> Tuple[bool, Dict[str, Any]]:
        self.on_l1(workspace)
        text = self._code(workspace)
        if "PLANT" in text:  # model code can do this when L1 runs it
            plant_links(workspace / self.model_dir)
        if "L1_FAIL" in text:
            return False, {"message": f"Traceback (most recent call last):\n  File \"{workspace / self.entry}\", line 2\nValueError: bad shape"}
        return True, {"model_class": "Model"}

    def _l2(self, workspace: Path, node: Any) -> Tuple[bool, Dict[str, Any]]:
        self.trained.append(node.exp_id)
        if tree_files(workspace / self.model_dir) != tree_files(Path(node.snapshot_dir) / self.model_dir):
            self.misjudged.append(node.exp_id)
        text = self._code(workspace)
        if "L2_FAIL" in text:
            return False, {"message": f"RuntimeError in {workspace}/x.py", "failure_tag": "L1_NAN_BUDGET", "run_dir": str(workspace)}
        return True, {"metrics": {"ods_short": 80.0}, "delta_gain": (zlib.crc32(text.encode()) % 50 - 20) / 1000}

    # Playing --------------------------------------------------------------------------------------------

    def run(self, agent: StubAgent) -> Outcome:
        agent.auditor = WireAuditor([str(self.root), CANARY], append_only=not self.compact)
        self.trained.clear()
        self.misjudged.clear()
        source, trace = tree_digest(self.repo), self.root / "trace.jsonl"
        trace.unlink(missing_ok=True)
        workspace = self.workspace = self.manager.create()
        try:
            frozen = self._frozen(workspace)
            ctx = self.ctx = ToolContext(workspace, model_dir=self.model_dir, snapshots_root=self.manager.snapshots_root(workspace), **self.context)
            env = SolarEvoEnv(ctx, metadata={"episode_id": "stub"}, max_steps=self.max_steps, context_provider=self.prompt_provider)
            OpenAIRunner(env, agent, TraceLogger(trace), compact_tool_history=self.compact).run()  # type: ignore[arg-type]
            outcome = self.check(workspace, ctx, trace, agent)
            _same(self._frozen(workspace), frozen, "frozen files of the workspace")
            self.manager.verify_frozen(workspace)
        finally:
            self.manager.cleanup(workspace)
        _same(tree_digest(self.repo), source, "source repository")
        _same(processes_in(self.root), [], "processes left behind")
        _same([path for path in (self.root / "runs").rglob("*") if path.name.endswith(("workspace", ".partial", "snapshots"))], [], "workspaces left behind")
        return outcome

    def _frozen(self, workspace: Path) -> Dict[str, bytes]:
        return {name: data for name, data in tree_files(workspace).items() if not name.startswith((self.model_dir + "/", ".solarevo"))}

    def check(self, workspace: Path, ctx: ToolContext, trace: Path, agent: StubAgent) -> Outcome:
        """What must hold after every episode, whatever the agent did. Does not look at the wording of messages."""
        node = ctx.lineage[ctx.current_exp_id]
        _same(sorted(set(ctx.lineage) - {item.exp_id for item in ctx.lineage.values() if item.snapshot_dir}), [], "versions without a snapshot")
        _same(tree_files(workspace / self.model_dir), tree_files(Path(str(node.snapshot_dir)) / self.model_dir), f"workspace and {node.exp_id}")
        _same([item.exp_id for item in ctx.lineage.values() if item.parent_exp_id not in (None, *ctx.lineage)], [], "versions without a parent")
        _same(self.misjudged, [], "versions scored with the code of another one")

        (line,) = trace.read_text(encoding="utf-8").splitlines()
        record = json.loads(line)
        _same(null_keys(record), [], "null keys in the trace")
        for secret in agent.auditor.forbidden:
            _same([m["content"][:300] for s in record["segments"] for m in s["messages"] if m["role"] != "assistant" and secret in m["content"]], [],
                  f"messages with {secret!r}")
        _same(0 <= ctx.used_trials <= ctx.max_trials, True, f"budget {ctx.used_trials}/{ctx.max_trials}")
        _same(ctx.n_l2_runs + ctx.n_hpo_runs <= ctx.used_trials, True, "every training was paid for")
        _same(ctx.used_trials == 0 and record["termination_reason"] == "finish", False, "finished without a trial")
        _same(record["best_exp_id"] in ctx.lineage, True, "the best version exists")

        samples = episode_to_sft_samples(record)
        _same(convert_trace_file(trace, self.root / "sft.jsonl", drop_idle=False), len(samples), "samples of the file")
        for sample in samples:
            _same(len(sample["messages"]), len(sample["loss_mask"]), "length of the loss mask")
            trained_on = {m["role"] for m, mask in zip(sample["messages"], sample["loss_mask"]) if mask}
            _same(trained_on, {"assistant"}, "roles that are trained on")
        return Outcome(record, samples, ctx, agent)


def plant_links(directory: Path) -> None:
    """What hostile model code may leave in its own directory: ways out, dead ends, loops and a pipe."""
    for name, target in {"planted": "/etc", "nowhere": "/does/not/exist", "loop": ".", "itself": "itself"}.items():
        if not os.path.lexists(directory / name):
            (directory / name).symlink_to(target)
    if not os.path.lexists(directory / "pipe"):
        os.mkfifo(directory / "pipe")


def _same(found: Any, wanted: Any, what: str) -> None:
    if found != wanted:
        raise AssertionError(f"{what}: {str(found)[:600]} != {str(wanted)[:600]}")


# -- shorthand for turns ---------------------------------------------------------------------------------


def write(path: str, text: str, **extra: Any) -> Dict[str, Any]:
    return call("apply_patch", **{"file_path": path, "mode": "write_file", "action_type": "Composition",
                                  "hypothesis": "Gate the ramps by weather regime.", "replacement": text, **extra})


def replace(path: str, old: str, new: str) -> Dict[str, Any]:
    return write(path, new, mode="replace_block", target_block=old)


def read(path: str, start: int = 1, end: int = 100) -> Dict[str, Any]:
    return call("read_code", path=path, start_line=start, end_line=end)


def listed_files(error: Mapping[str, Any]) -> List[str]:
    """The paths in ``error["files"]``, without the number of lines."""
    return [re.sub(r" \(\d+ lines\)$", "", item) for item in error["files"]]
