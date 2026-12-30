"""Tests for the L1 model-contract verifier.

Importing torch costs a few seconds per child process, so the individual contract rules are
exercised in-process through `_l1_worker.execute`; only behaviour that belongs to the process
boundary (kill, early exit, stdout noise, ToolContext wiring) starts real children.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Dict, Optional

from solarevo.tools import ExperimentNode, ToolContext, ToolRegistry
from solarevo.verifiers import _l1_worker
from solarevo.verifiers.l1_contract import (
    PV_UNIFIED_PRESET,
    ColumnSpec,
    ContractSpec,
    L1SetupError,
    dead_settings,
    locate_model_dir,
    make_l1_verifier,
    names_in_code,
)

HAS_TORCH = all(importlib.util.find_spec(name) for name in ("torch", "transformers", "yaml"))
TARGET_REPO = Path(
    os.environ.get("SOLAREVO_TARGET_REPO", Path(__file__).resolve().parents[2] / "nextgenpvforecast")
)
HAS_M6 = (TARGET_REPO / "forecast_backbones" / "m6" / "transformer_models.py").is_file()

ENTRY = "forecast_backbones/exp_m6/transformer_models.py"
CONFIG = "forecast_backbones/exp_m6/config/configs.yaml"

MODEL_OUTPUT = '''
from dataclasses import dataclass
from typing import Any, Optional
from transformers.utils import ModelOutput

@dataclass
class Out(ModelOutput):
    loss: Optional[Any] = None
    logits: Optional[Any] = None
'''

MODEL = '''
import torch
from torch import nn
from interfaces.modeloutput import Out

class TinyModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.context_length = config["context"]
        self.prediction_length = config["horizon"]
        self.net = nn.Linear(self.context_length, self.prediction_length)

    def forward(self, batch_dict, labels=None):
        cap = batch_dict["cap_power_on"][:, None]
        logits = self.net(batch_dict["observe_power"] / cap) * cap
        loss = None
        if labels is not None:
            loss = ((logits - labels["observe_power_future"]) / cap).abs().mean()
        return Out(loss=loss, logits=logits)

class SecondModel(nn.Module):
    pass
'''


def mutate(*replacements: tuple[str, str]) -> str:
    source = MODEL
    for old, new in replacements:
        assert source.count(old) == 1, f"fixture text must match exactly once: {old!r}"
        source = source.replace(old, new)
    return source


def write_workspace(
    root: Path, model: str = MODEL, config: str = "context: 672\nhorizon: 192\n", files: Optional[Dict[str, str]] = None
) -> Path:
    contents = {"interfaces/modeloutput.py": MODEL_OUTPUT, ENTRY: model, CONFIG: config, **(files or {})}
    for rel, text in contents.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


def node(*changed: str) -> ExperimentNode:
    return ExperimentNode("exp_1", "exp_0", "Follow-up", "a concrete hypothesis", changed_files=list(changed))


def is_running(pid: int) -> bool:
    """False for missing processes and for zombies that init has not reaped yet."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except (FileNotFoundError, ProcessLookupError):  # gone before open, or between open and read
        return False


class TempWorkspaceCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def assertGone(self, pid: int) -> None:
        deadline = time.monotonic() + 5
        while is_running(pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertFalse(is_running(pid), f"process {pid} survived the verifier")


class TestContractSpec(TempWorkspaceCase):
    def test_preset_matches_the_unified_pv_contract(self) -> None:
        spec = PV_UNIFIED_PRESET
        self.assertEqual((spec.context_length, spec.prediction_length), (672, 192))
        self.assertEqual((spec.max_params_m, spec.max_step_seconds, spec.timeout_s), (30.0, 10.0, 30.0))
        self.assertEqual(
            {name: column.shape for name, column in spec.input_columns.items()},
            {
                "general_ghi": ("B", "C"),
                "general_temp": ("B", "C"),
                "observe_power": ("B", "C"),
                "general_ghi_predict": ("B", "P"),
                "general_temp_predict": ("B", "P"),
                "tsfm_cov_predict": ("B", "P"),
                "cap_power_on": ("B",),
            },
        )
        self.assertEqual({k: v.shape for k, v in spec.label_columns.items()}, {"observe_power_future": ("B", "P")})

    def test_spec_crosses_process_boundaries(self) -> None:
        self.assertEqual(pickle.loads(pickle.dumps(PV_UNIFIED_PRESET)), PV_UNIFIED_PRESET)
        self.assertEqual(json.loads(json.dumps(PV_UNIFIED_PRESET.to_dict()))["prediction_length"], 192)

    def test_invalid_specs_are_rejected_when_built(self) -> None:
        bad = [
            {"prediction_length": 0},
            {"timeout_s": 0},
            {"entry_file": "../transformer_models.py"},
            {"input_columns": {"x": ColumnSpec(("B", "Q"))}},
            {"label_columns": {"observe_power": ColumnSpec(("B", "P"))}},
            {"dummy_batch_factory": "no_function_part"},
            {"dummy_batch_factory": "relative/path.py:make"},
        ]
        for change in bad:
            with self.subTest(change), self.assertRaises(ValueError):
                dataclasses.replace(PV_UNIFIED_PRESET, **change)

    def test_importing_the_verifier_does_not_import_torch(self) -> None:
        code = "import sys, solarevo.verifiers.l1_contract; sys.exit('torch' in sys.modules or 'yaml' in sys.modules)"
        repo = Path(__file__).resolve().parents[1]
        self.assertEqual(subprocess.run([sys.executable, "-c", code], cwd=repo).returncode, 0)


class TestLocateModelDir(TempWorkspaceCase):
    def test_yaml_helper_and_alias_edits_resolve_to_the_model_directory(self) -> None:
        write_workspace(self.root, files={"forecast_backbones/exp_m6/layers/a.py": ""})
        (self.root / "forecast_backbones" / "m6").symlink_to("exp_m6")
        for rel in (ENTRY, CONFIG, "forecast_backbones/exp_m6/layers/a.py", "forecast_backbones/m6/layers/a.py"):
            with self.subTest(rel):
                self.assertEqual(locate_model_dir(self.root, node(rel), PV_UNIFIED_PRESET), "exp_m6")

    def test_baseline_without_changes_uses_the_only_experiment_directory(self) -> None:
        write_workspace(self.root)
        self.assertEqual(locate_model_dir(self.root, node(), PV_UNIFIED_PRESET), "exp_m6")

    def test_unresolvable_targets_fail_instead_of_passing(self) -> None:
        write_workspace(self.root, files={"forecast_backbones/exp_m8/transformer_models.py": MODEL,
                                          "forecast_backbones/exp_new/layers.py": ""})
        cases = {
            "several exp_* directories and no changed files": (),
            "two directories changed": (ENTRY, "forecast_backbones/exp_m8/transformer_models.py"),
            "file outside a model directory": ("forecast_backbones/exp_loose.py",),
            "directory without the entry file": ("forecast_backbones/exp_new/layers.py",),
        }
        for name, changed in cases.items():
            with self.subTest(name):
                passed, details = make_l1_verifier()(self.root, node(*changed))
                self.assertFalse(passed)
                self.assertEqual(details["failure_tag"], "L1_SYNTAX_SHAPE")
                self.assertTrue(details["message"])

    def test_broken_setup_raises_instead_of_blaming_the_model(self) -> None:
        write_workspace(self.root)
        spec = dataclasses.replace(PV_UNIFIED_PRESET, dummy_batch_factory="no_such_module_xyz:make")
        with self.assertRaises(L1SetupError):
            make_l1_verifier(spec)(self.root, node(ENTRY))


class TestDeadSettings(TempWorkspaceCase):
    def dead(self, *edits: tuple[str, str], file: str = CONFIG, action: Any = None) -> list[str]:
        config = "model:\n  dropout: 0.1\n  head_dropout: 0.1\n  e_layers: 4\n\n\n\noptimization:\n  learning_rate: 0.1\n"
        write_workspace(self.root, "def build(config):\n    return config['model'].get('dropout')\n", config)
        ctx = ToolContext(self.root)
        for old, new in edits:
            arguments = {"file_path": file, "mode": "replace_block", "action_type": "Follow-up", "target_block": old,
                         "hypothesis": "Another value of this setting helps.", "replacement": new}
            self.assertTrue(ToolRegistry(ctx).dispatch("apply_patch", arguments).ok)
        return dead_settings(self.root / "forecast_backbones/exp_m6", ctx.lineage[ctx.current_exp_id])

    def test_helpers_that_cannot_be_parsed_are_skipped(self) -> None:
        texts = {"deep.py": f"x = {'-' * 200_000}1\n", "brackets.py": "(" * 5000, "null.py": "x = '\0'\n", "good.py": "def f(width): pass\n"}
        for name, text in texts.items():
            (self.root / name).write_text(text)
        self.assertEqual(names_in_code(self.root), {"width"})

    def test_only_patches_without_any_effect_are_named(self) -> None:
        self.assertEqual(self.dead(("head_dropout: 0.1", "head_dropout: 0.2")), ["head_dropout"])
        self.assertEqual(self.dead(("head_dropout: 0.1\n  e_layers: 4", "head_dropout: 0.2\n  e_layers: 5")), ["e_layers", "head_dropout"])
        for edit in (("dropout: 0.1\n  head_dropout: 0.1", "dropout: 0.2\n  head_dropout: 0.2"),  # one of them is read
                     ("learning_rate: 0.1", "learning_rate: 0.2")):  # read by the frozen pipeline, not by the model
            self.assertEqual(self.dead(edit), [], edit)
        self.assertEqual(self.dead(("return", "return 1 or"), file=ENTRY), [])


@unittest.skipUnless(HAS_TORCH, "torch, transformers and yaml are required")
class TestContractRules(TempWorkspaceCase):
    """Each rule, checked in-process."""

    def run_check(self, model: str = MODEL, spec: ContractSpec = PV_UNIFIED_PRESET, **workspace: Any) -> Dict[str, Any]:
        write_workspace(self.root, model, **workspace)
        saved_path = list(sys.path)
        sys.path.insert(0, str(self.root))
        try:
            return _l1_worker.execute(
                {"workspace": str(self.root), "model_dir": "exp_m6", "spec": spec.to_dict()},
                _l1_worker.build_batch(spec.to_dict()),
            )
        finally:
            sys.path[:] = saved_path
            for name in list(sys.modules):
                if name.split(".")[0] in ("forecast_backbones", "interfaces"):
                    del sys.modules[name]

    def assertFails(self, result: Dict[str, Any], tag: str, check: str, *needles: str) -> None:
        self.assertFalse(result["passed"], result)
        self.assertEqual((result["failure_tag"], result["failed_check"]), (tag, check), result)
        for needle in needles:
            self.assertIn(needle, result["message"])

    def test_valid_model_reports_details(self) -> None:
        result = self.run_check()
        self.assertTrue(result["passed"], result)
        details = result["details"]
        self.assertEqual(details["model_class"], "TinyModel")
        self.assertAlmostEqual(details["total_params_m"], (672 + 1) * 192 / 1e6, places=4)
        self.assertGreaterEqual(details["step_ms"], details["forward_ms"])
        self.assertNotIn("params_without_grad", details)

    def test_first_local_module_wins_unless_a_class_is_named(self) -> None:
        source = MODEL.replace("class SecondModel(nn.Module):\n    pass", "class SecondModel(TinyModel):\n    pass")
        self.assertEqual(self.run_check(source)["details"]["model_class"], "TinyModel")
        named = dataclasses.replace(PV_UNIFIED_PRESET, class_name="SecondModel")
        self.assertEqual(self.run_check(source, named)["details"]["model_class"], "SecondModel")
        missing = dataclasses.replace(PV_UNIFIED_PRESET, class_name="Nope")
        self.assertFails(self.run_check(source, missing), "L1_SYNTAX_SHAPE", "discover", "Nope")

    def test_config_overrides_reach_the_model(self) -> None:
        spec = dataclasses.replace(PV_UNIFIED_PRESET, config_overrides={"context": 672, "a.b": 3})
        source = mutate(("self.config = config", "self.config = config; assert config['a']['b'] == 3"))
        self.assertTrue(self.run_check(source, spec, config="context: 1\nhorizon: 192\n")["passed"])

    def test_other_lengths_and_columns_need_only_another_spec(self) -> None:
        spec = ContractSpec(
            context_length=48, prediction_length=12,
            input_columns={"wind": ColumnSpec(("B", "C")), "month": ColumnSpec(("B", 3), 1, 12, "int64")},
            label_columns={"y": ColumnSpec(("B", "P"))},
        )
        source = (MODEL.replace('batch_dict["cap_power_on"][:, None]', "1.0")
                  .replace("observe_power_future", "y").replace("observe_power", "wind")
                  .replace("        loss = None\n", "        loss = None\n        assert batch_dict['month'].dtype == torch.int64\n"))
        result = self.run_check(source, spec, config="context: 48\nhorizon: 12\n")
        self.assertTrue(result["passed"], result)

    def test_unused_parameters_are_accepted_and_reported(self) -> None:
        source = mutate(("        self.net =", "        self.spare = nn.Linear(2, 2)\n        self.net ="))
        self.assertEqual(self.run_check(source)["details"]["params_without_grad"], 2)

    def test_import_error_chain_names_the_original_error(self) -> None:
        source = "try:\n    from .layers import Missing\nexcept ImportError:\n    from layers import Missing\n"
        result = self.run_check(source, files={"forecast_backbones/exp_m6/layers.py": "x = 1\n"})
        self.assertFails(result, "L1_SYNTAX_SHAPE", "import", "cannot import name 'Missing'", "No module named 'layers'")

    def test_sys_exit_is_a_failure(self) -> None:
        self.assertFails(self.run_check("import sys\nsys.exit(0)\n"), "L1_SYNTAX_SHAPE", "import", "SystemExit")

    def test_constructor_and_config_rules(self) -> None:
        extra = mutate(("def __init__(self, config):", "def __init__(self, config, width):"))
        self.assertFails(self.run_check(extra), "L1_SYNTAX_SHAPE", "construct", "width")
        no_config = mutate(("self.config = config", "pass"))
        self.assertFails(self.run_check(no_config), "L1_SYNTAX_SHAPE", "attributes", ".config")
        bad_config = mutate(("self.config = config", "self.config = {'x': object()}"))
        self.assertFails(self.run_check(bad_config), "L1_SYNTAX_SHAPE", "attributes", "YAML")
        self.assertFails(
            self.run_check(config="context: 672\nhorizon: 96\n"), "L1_SYNTAX_SHAPE", "attributes", "prediction_length"
        )
        self.assertFails(self.run_check(config="a: [1\n"), "L1_SYNTAX_SHAPE", "config")

    def test_forward_signature_rules(self) -> None:
        old = "def forward(self, batch_dict, labels=None):"
        for new in (
            "def forward(self, batch, labels=None):\n        batch_dict = batch",
            "def forward(self, batch_dict, target=None):\n        labels = target",
            "def forward(self, batch_dict, labels):",
            "def forward(self, labels=None, batch_dict=None):",
            "def forward(self, batch_dict, scale, labels=None):",
            "def forward(self, **kw):\n        batch_dict, labels = kw['batch_dict'], kw.get('labels')",
        ):
            with self.subTest(new):
                self.assertFails(self.run_check(mutate((old, new))), "L1_SYNTAX_SHAPE", "signature", "batch_dict, labels=None")

    def test_output_rules(self) -> None:
        old = "return Out(loss=loss, logits=logits)"
        for new, needle in (
            ("return (loss, logits)", "tuple"),
            ("return logits", "Tensor"),
            ("return {'loss': loss, 'logits': logits}", "dict"),
            ("return Out(logits=logits)", "loss"),
            ("return Out(loss=loss, logits=logits[:, :-1])", "(2, 191)"),
            ("return Out(loss=loss, logits=logits[:, None])", "(2, 1, 192)"),
            ("return Out(loss=loss if loss is None else loss[None], logits=logits)", "scalar"),
        ):
            with self.subTest(new):
                self.assertFails(self.run_check(mutate((old, new))), "L1_SYNTAX_SHAPE", "train_forward", needle)

    def test_non_finite_values_are_budget_failures(self) -> None:
        old = "return Out(loss=loss, logits=logits)"
        self.assertFails(
            self.run_check(mutate((old, "return Out(loss=loss, logits=logits / 0)"))),
            "L1_NAN_BUDGET", "train_forward", "logits")
        self.assertFails(
            self.run_check(mutate((old, "return Out(loss=loss if loss is None else loss * float('nan'), logits=logits)"))),
            "L1_NAN_BUDGET", "train_forward", "loss")

    def test_nan_gradient_with_finite_loss(self) -> None:
        # sqrt(0) is finite but its derivative is infinite: 0 * inf = NaN reaches the weights.
        source = mutate((".abs().mean()", ".abs().mean() + torch.sqrt(self.net.weight.sum() * 0)"))
        self.assertFails(self.run_check(source), "L1_NAN_BUDGET", "backward", "net.weight")

    def test_missing_gradients(self) -> None:
        detached = mutate((".abs().mean()", ".abs().mean().detach()"))
        self.assertFails(self.run_check(detached), "L1_SYNTAX_SHAPE", "backward", "gradient")
        zero = mutate((".abs().mean()", ".abs().mean() * 0"))
        self.assertFails(self.run_check(zero), "L1_SYNTAX_SHAPE", "backward", "zero")

    def test_inference_without_labels(self) -> None:
        source = mutate(("        if labels is not None:\n    ", "        if True:\n    "))
        self.assertFails(self.run_check(source), "L1_SYNTAX_SHAPE", "inference", "without labels")

    def test_modes_of_the_two_passes(self) -> None:
        source = mutate(("        loss = None\n", "        loss = None\n        training = labels is not None\n"
                                                  "        assert (self.training, torch.is_grad_enabled()) == (training, training)\n"))
        result = self.run_check(source)
        self.assertTrue(result["passed"], result)

    def test_inference_never_sees_labels_left_in_the_batch(self) -> None:
        source = mutate(
            ("        loss = None\n", "        loss = None\n        if labels is not None: batch_dict['y'] = labels\n"
                                     "        else: batch_dict['y']\n"))
        self.assertFails(self.run_check(source), "L1_SYNTAX_SHAPE", "inference", "KeyError")

    def test_parameter_limit(self) -> None:
        tight = dataclasses.replace(PV_UNIFIED_PRESET, max_params_m=0.1)
        self.assertFails(self.run_check(spec=tight), "L1_NAN_BUDGET", "construct", "0.13", "0.1")
        # Refused while registering, before the weights are initialised and really occupy memory.
        big = "        self.big = nn.Linear({0}, {0})\n        self.net ="
        self.assertFails(self.run_check(mutate(("        self.net =", big.format(12000)))),
                         "L1_NAN_BUDGET", "construct", "Creating parameter 'weight'")
        # Not even allocatable (4 TB).
        self.assertFails(self.run_check(mutate(("        self.net =", big.format(1000000)))),
                         "L1_NAN_BUDGET", "construct", "too much memory")

    def test_step_time_limit(self) -> None:
        slow = mutate(("        loss = None\n", "        loss = None\n        import time; end = time.process_time() + 0.3\n"
                                                "        while time.process_time() < end: pass\n"))
        spec = dataclasses.replace(PV_UNIFIED_PRESET, max_step_seconds=0.2)
        self.assertFails(self.run_check(slow, spec), "L1_NAN_BUDGET", "train_step_time", "0.2")

    def test_collectives_are_rejected_even_when_guarded(self) -> None:
        guarded = "        loss = None\n        if dist.is_initialized(): {}\n"
        for header, call in (
            ("import torch.distributed as dist", "dist.all_reduce(logits)"),
            ("from torch import distributed as dist", "dist.broadcast(logits, 0)"),
            ("import torch.distributed as dist\nfrom torch.distributed import all_gather as ag", "ag([], logits)"),
            ("import torch.distributed as dist", "nn.SyncBatchNorm(4)"),
        ):
            with self.subTest(call):
                source = header + "\n" + mutate(("        loss = None\n", guarded.format(call)))
                self.assertFails(self.run_check(source), "L1_SYNTAX_SHAPE", "collectives", ENTRY)

    def test_collective_scan_has_no_false_positives(self) -> None:
        source = '"""Never call dist.all_reduce or SyncBatchNorm."""\n' + mutate(
            ("        loss = None\n", "        loss = None  # not dist.all_gather\n"
                                     "        logits = logits.gather(1, torch.arange(192).repeat(2, 1))\n"))
        trainer = "import torch.distributed as dist\ndist.all_reduce(None)\n"
        result = self.run_check(source, files={"forecast_backbones/exp_m6/transformer_trainer.py": trainer})
        self.assertTrue(result["passed"], result)

    def test_collectives_in_an_imported_helper_are_found(self) -> None:
        helper = "forecast_backbones/exp_m6/helper.py"
        result = self.run_check("from . import helper\n" + MODEL,
                                files={helper: "import torch\ndef f(x):\n    torch.distributed.all_reduce(x)\n"})
        self.assertFails(result, "L1_SYNTAX_SHAPE", "collectives", f"{helper}:3")


@unittest.skipUnless(HAS_TORCH, "torch, transformers and yaml are required")
class TestVerifierProcess(TempWorkspaceCase):
    """Behaviour of the process boundary."""

    def test_custom_spec_with_noisy_model_leaves_nothing_behind(self) -> None:
        factory = self.root / "factory.py"
        factory.write_text(
            "import torch\n"
            "def make(batch_size, context_length, prediction_length):\n"
            "    return ({'wind': torch.ones(batch_size, context_length)},\n"
            "            {'y': torch.zeros(batch_size, prediction_length)})\n"
        )
        noise = (
            "import subprocess, sys, pathlib\n"
            "print('{\"passed\": false}'); print('noise', file=sys.stderr)\n"
            "pathlib.Path('pid.txt').write_text(str(subprocess.Popen(['sleep', '300']).pid))\n"
        )
        source = (MODEL.replace('batch_dict["cap_power_on"][:, None]', "1.0")
                  .replace("observe_power_future", "y").replace("observe_power", "wind"))
        ws = write_workspace(self.root / "ws", noise + source, config="context: 48\nhorizon: 12\n")
        spec = ContractSpec(context_length=48, prediction_length=12, dummy_batch_factory=f"{factory}:make")
        passed, details = make_l1_verifier(spec)(ws, node(CONFIG))
        self.assertTrue(passed, details)
        self.assertEqual(details["model_class"], "TinyModel")
        self.assertNotIn(None, details.values())
        self.assertGone(int((ws / "pid.txt").read_text()))
        self.assertEqual(list(ws.rglob("__pycache__")), [])

    def test_early_exit_with_code_zero_is_a_failure(self) -> None:
        write_workspace(self.root, mutate(("        loss = None\n", "        import os; os._exit(0)\n")))
        passed, details = make_l1_verifier()(self.root, node(ENTRY))
        self.assertFalse(passed)
        self.assertEqual(details["failure_tag"], "L1_SYNTAX_SHAPE")
        self.assertEqual(details["failed_check"], "train_forward")
        self.assertIn("exit code 0", details["message"])

    def test_infinite_loop_is_killed_with_its_children(self) -> None:
        loop = (
            "        import subprocess, pathlib\n"
            "        pathlib.Path('pid.txt').write_text(str(subprocess.Popen(['sleep', '300']).pid))\n"
            "        while True: pass  # the hang\n"
        )
        write_workspace(self.root, mutate(("        loss = None\n", loop)))
        passed, details = make_l1_verifier(dataclasses.replace(PV_UNIFIED_PRESET, timeout_s=5))(self.root, node(ENTRY))
        self.assertFalse(passed)
        self.assertEqual(details["failure_tag"], "L1_NAN_BUDGET")
        self.assertEqual(details["failed_check"], "train_forward")
        hang_line = 1 + (self.root / ENTRY).read_text().split("while True")[0].count("\n")
        self.assertIn(f'{ENTRY}", line {hang_line}', details["message"])
        self.assertGone(int((self.root / "pid.txt").read_text()))

    def test_end_to_end_through_the_tools(self) -> None:
        deep = "def f(n):\n" + "    x = 1\n" * 3 + "    return g(n) if n else [][0]\ndef g(n):\n    return f(n - 1)\n"
        write_workspace(self.root, deep + MODEL)
        ctx = ToolContext(self.root, l1_verifier=make_l1_verifier())
        tools = ToolRegistry(ctx)
        patch = {"file_path": ENTRY, "mode": "replace_block", "action_type": "Follow-up",
                 "hypothesis": "A shorter head reduces variance.", "target_block": "return Out("}
        self.assertTrue(tools.dispatch("apply_patch", {**patch, "replacement": "f(40); return Out("}).ok)
        bad = tools.dispatch("verify_and_run", {"mode": "l1"}).to_dict()
        self.assertEqual((bad["ok"], bad["failure_tag"]), (False, "L1_SYNTAX_SHAPE"))
        # The tools truncate again and keep the tail; the headline has to survive that.
        self.assertIn("IndexError", bad["error"]["message"].splitlines()[0])
        self.assertIn(f'File "{ENTRY}"', bad["error"]["message"])
        self.assertNotIn(str(self.root), bad["error"]["message"])

        fix = {**patch, "target_block": "f(40); return Out(", "replacement": "return Out("}
        self.assertTrue(tools.dispatch("apply_patch", fix).ok)
        good = tools.dispatch("verify_and_run", {"mode": "l1"}).to_dict()
        self.assertTrue(good["ok"], good)
        self.assertEqual(good["result"]["details"]["model_class"], "TinyModel")


@unittest.skipUnless(HAS_TORCH and HAS_M6, "torch and the target repository are required")
class TestRealM6(TempWorkspaceCase):
    def test_unmodified_m6_passes_the_default_preset(self) -> None:
        clean = shutil.ignore_patterns("__pycache__", "tests")
        shutil.copytree(TARGET_REPO / "interfaces", self.root / "interfaces", ignore=clean)
        backbones = self.root / "forecast_backbones"
        shutil.copytree(TARGET_REPO / "forecast_backbones" / "m6", backbones / "exp_m6", ignore=clean)
        (backbones / "m6").symlink_to("exp_m6")
        passed, details = make_l1_verifier()(self.root, node(CONFIG))
        self.assertTrue(passed, details)
        self.assertEqual(details["model_class"], "TransformersAdaptedM6Model")
        self.assertAlmostEqual(details["total_params_m"], 2.68768, places=3)
        self.assertNotIn("warning", details)

        tools = ToolRegistry(ToolContext(self.root, model_dir="forecast_backbones/exp_m6", l1_verifier=make_l1_verifier()))
        tools.dispatch("apply_patch", {"file_path": CONFIG, "mode": "replace_block", "action_type": "Follow-up", "target_block": "head_dropout: 0.1",
                                       "replacement": "head_dropout: 0.2", "hypothesis": "More dropout in the head."})
        result = tools.dispatch("verify_and_run", {"mode": "l1"}).result
        self.assertIn("head_dropout", result["details"]["warning"])


if __name__ == "__main__":
    unittest.main()
