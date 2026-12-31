"""Child-process side of the L1 contract verifier (see `l1_contract.py`).

Run as a plain script by path, so it depends on nothing but the standard library, torch and yaml;
the latter two are imported inside functions to keep the module importable without them.

The model under test runs in this process. The parent therefore treats a missing result file as a
failure, which covers `os._exit`, crashes and kills. This isolates accidents, it is not a security
sandbox: code that deliberately forges the result file is out of scope.
"""

from __future__ import annotations

import ast
import contextlib
import copy
import faulthandler
import importlib
import importlib.util
import inspect
import json
import os
import random
import sys
import time
import traceback
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

BATCH_SIZE = 2
SEED = 42

SYNTAX_SHAPE = "L1_SYNTAX_SHAPE"
NAN_BUDGET = "L1_NAN_BUDGET"

# What an unexpected exception means at each stage, phrased for the LLM that repairs the code.
STAGE_ERRORS = {
    "import": "Importing the model module failed",
    "discover": "Looking up the model class failed",
    "config": "Reading the model config failed",
    "construct": "ModelClass(config) failed; the constructor must work with one config dict",
    "attributes": "Reading model attributes failed",
    "signature": "Inspecting forward failed",
    "collectives": "Scanning the model code failed",
    "train_forward": "model(batch_dict=..., labels=...) failed in training mode",
    "backward": "loss.backward() failed",
    "train_step_time": "Measuring the training step failed",
    "inference": "model(batch_dict=...) without labels failed in eval mode under torch.no_grad()",
}

# These names exist only as collectives, so any use counts. The others (gather, reduce, ...) are also
# ordinary tensor or stdlib names and count only when they resolve to torch.distributed.
UNAMBIGUOUS_COLLECTIVES = {
    "SyncBatchNorm", "all_reduce", "all_reduce_coalesced", "all_gather", "all_gather_into_tensor",
    "all_gather_object", "all_gather_coalesced", "all_to_all", "all_to_all_single", "reduce_scatter",
    "reduce_scatter_tensor", "broadcast_object_list", "scatter_object_list", "gather_object", "monitored_barrier",
}
TORCH_DISTRIBUTED_COLLECTIVES = UNAMBIGUOUS_COLLECTIVES | {
    "broadcast", "reduce", "gather", "scatter", "barrier", "send", "recv", "isend", "irecv",
}

Batch = Tuple[Dict[str, Any], Dict[str, Any]]


class ContractError(Exception):
    """The model violates the contract; the text is shown to the LLM."""

    def __init__(self, tag: str, message: str) -> None:
        super().__init__(message)
        self.tag = tag


# --------------------------------------------------------------------------- dummy batch


def build_batch(spec: Dict[str, Any]) -> Batch:
    """Create (batch_dict, labels) from the spec's columns or its custom factory."""
    if spec["dummy_batch_factory"]:
        source, function = spec["dummy_batch_factory"].rsplit(":", 1)
        if source.endswith(".py"):
            module_spec = importlib.util.spec_from_file_location("_l1_batch_factory", source)
            module = importlib.util.module_from_spec(module_spec)
            module_spec.loader.exec_module(module)
        else:
            module = importlib.import_module(source)
        batch, labels = getattr(module, function)(BATCH_SIZE, spec["context_length"], spec["prediction_length"])
        return dict(batch), dict(labels)

    import torch

    generator = torch.Generator().manual_seed(SEED)
    symbols = {"B": BATCH_SIZE, "C": spec["context_length"], "P": spec["prediction_length"]}

    def column(definition: Dict[str, Any]) -> Any:
        shape = [symbols.get(size, size) for size in definition["shape"]]
        values = torch.rand(shape, generator=generator, dtype=torch.float64)
        values = definition["low"] + (definition["high"] - definition["low"]) * values
        return values.to(getattr(torch, definition["dtype"]))

    return (
        {name: column(definition) for name, definition in spec["input_columns"].items()},
        {name: column(definition) for name, definition in spec["label_columns"].items()},
    )


# --------------------------------------------------------------------------- collective scan


def _dotted_name(expression: ast.expr, aliases: Dict[str, str]) -> Optional[str]:
    """`dist.all_reduce` -> `torch.distributed.all_reduce`, using the file's own imports."""
    if isinstance(expression, ast.Name):
        return aliases.get(expression.id, expression.id)
    if isinstance(expression, ast.Attribute):
        owner = _dotted_name(expression.value, aliases)
        return f"{owner or '?'}.{expression.attr}"
    return None


def find_collectives(source: str) -> List[Tuple[int, str]]:
    """(line, name) of every reference to a distributed collective; comments and strings never match."""
    tree = ast.parse(source)
    aliases: Dict[str, str] = {}
    for item in ast.walk(tree):
        if isinstance(item, ast.Import):
            for name in item.names:
                if name.asname:
                    aliases[name.asname] = name.name
        elif isinstance(item, ast.ImportFrom) and item.module and not item.level:
            for name in item.names:
                aliases[name.asname or name.name] = f"{item.module}.{name.name}"

    found = []
    for item in ast.walk(tree):
        if isinstance(item, (ast.Name, ast.Attribute)) and isinstance(item.ctx, ast.Load):
            dotted = _dotted_name(item, aliases) or ""
            owner, _, last = dotted.rpartition(".")
            if (owner and last in UNAMBIGUOUS_COLLECTIVES) or (
                owner.startswith("torch.distributed") and last in TORCH_DISTRIBUTED_COLLECTIVES
            ):
                found.append((item.lineno, dotted))
    return sorted(set(found))


# --------------------------------------------------------------------------- contract checks


def _type_name(value: Any) -> str:
    return type(value).__name__


class ContractCheck:
    """Runs all checks in order; `stage` always names the check in progress."""

    def __init__(self, request: Dict[str, Any], batch: Batch, on_stage: Callable[[str], None]) -> None:
        self.workspace = Path(request["workspace"]).resolve()
        self.model_dir = self.workspace / "forecast_backbones" / request["model_dir"]
        self.spec = request["spec"]
        self.batch = batch
        self.on_stage = on_stage
        self.stage = "import"
        self.model: Any = None

    def enter(self, stage: str) -> None:
        self.stage = stage
        self.on_stage(stage)

    def run(self) -> Dict[str, Any]:
        import torch

        self.enter("import")
        parts = Path(self.spec["entry_file"]).with_suffix("").parts
        module = importlib.import_module(".".join(["forecast_backbones", self.model_dir.name, *parts]))
        self.enter("discover")
        model_class = self.find_class(module)
        self.enter("config")
        config = self.load_config()

        self.enter("construct")
        random.seed(SEED)
        torch.manual_seed(SEED)
        with contextlib.suppress(ImportError):
            import numpy

            numpy.random.seed(SEED)
        with self.parameter_ceiling():
            model = model_class(config)
        self.model = model
        self.check_parameter_count(model)
        self.enter("attributes")
        self.check_attributes(model)
        self.enter("signature")
        self.check_signature(model)
        self.enter("collectives")
        self.check_collectives()

        details: Dict[str, Any] = {"model_class": model_class.__name__}
        details.update(self.check_training(model))
        self.check_inference(model)
        # Again: forward may have imported further helpers or created lazy parameters.
        self.enter("collectives")
        self.check_collectives()
        self.enter("construct")
        details["total_params_m"] = round(self.check_parameter_count(model), 6)
        return details

    # -- static structure

    def find_class(self, module: Any) -> type:
        """Same rule as upstream `model_registry`: first nn.Module subclass defined in the module."""
        from torch import nn

        name = self.spec["class_name"]
        if name:
            chosen = getattr(module, name, None)
            if not (inspect.isclass(chosen) and issubclass(chosen, nn.Module)):
                raise ContractError(SYNTAX_SHAPE, f"{self.spec['entry_file']} must define nn.Module subclass '{name}'.")
            return chosen
        for value in vars(module).values():
            if inspect.isclass(value) and value.__module__ == module.__name__ and issubclass(value, nn.Module):
                return value
        raise ContractError(
            SYNTAX_SHAPE,
            f"{self.spec['entry_file']} defines no torch.nn.Module subclass. "
            "The first one defined there is used as the model class.",
        )

    def load_config(self) -> Dict[str, Any]:
        import yaml

        config: Any = {}
        if self.spec["config_file"]:
            config = yaml.safe_load((self.model_dir / self.spec["config_file"]).read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ContractError(SYNTAX_SHAPE, f"{self.spec['config_file']} must contain a YAML mapping.")
        for dotted, value in self.spec["config_overrides"].items():
            *parents, leaf = dotted.split(".")
            section = config
            for key in parents:
                section = section.setdefault(key, {})
            section[leaf] = value
        return config

    @contextlib.contextmanager
    def parameter_ceiling(self) -> Iterator[None]:
        """Abort construction of absurdly large models before their weights are initialised.

        Freshly registered parameters occupy only virtual memory; without this, one mistaken width
        exhausts the host's RAM before anything can be counted. The factor leaves room for models
        that build and discard submodules; the exact limit is checked after construction.
        """
        from torch.nn.modules.module import register_module_parameter_registration_hook
        from torch.nn.parameter import is_lazy

        ceiling = 4 * self.spec["max_params_m"] * 1e6
        seen = 0

        def count(_module: Any, name: str, parameter: Any) -> None:
            nonlocal seen
            if parameter is not None and not is_lazy(parameter):
                seen += parameter.numel()
            if seen > ceiling:
                raise ContractError(NAN_BUDGET, f"Creating parameter '{name}' brings the model to {seen / 1e6:.1f}M "
                                                f"parameters; the limit is {self.spec['max_params_m']}M.")

        handle = register_module_parameter_registration_hook(count)
        try:
            yield
        finally:
            handle.remove()

    def check_parameter_count(self, model: Any) -> float:
        from torch.nn.parameter import is_lazy

        total = sum(p.numel() for p in model.parameters() if not is_lazy(p)) / 1e6
        limit = self.spec["max_params_m"]
        if total > limit:
            raise ContractError(NAN_BUDGET, f"The model has {total:.2f}M parameters; the limit is {limit}M. "
                                            "Reduce widths, depth or the number of experts.")
        return total

    def check_attributes(self, model: Any) -> None:
        import yaml

        for name in ("prediction_length", "context_length"):
            declared = getattr(model, name, None)
            if declared is not None and declared != self.spec[name]:
                raise ContractError(SYNTAX_SHAPE, f"model.{name} is {declared!r} but the task requires {self.spec[name]}.")
        config = getattr(model, "config", None)
        if config is None:
            config = getattr(model, "cfg", None)
        if config is None:
            raise ContractError(SYNTAX_SHAPE, "The model must keep its config as self.config (or .cfg).")
        try:
            yaml.safe_dump(config)
        except yaml.YAMLError as exc:
            raise ContractError(
                SYNTAX_SHAPE, f"model.config must be YAML-serializable (plain dict/list/str/number/bool): {exc}"
            ) from exc

    def check_signature(self, model: Any) -> None:
        parameters = inspect.signature(model.forward).parameters
        required = [n for n, p in parameters.items() if p.default is p.empty and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)]
        by_name = all(
            n in parameters and parameters[n].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD for n in ("batch_dict", "labels")
        )
        # batch_dict must come first: the shared inference path calls model(batch_dict) positionally.
        if not by_name or next(iter(parameters)) != "batch_dict" or set(required) - {"batch_dict"}:
            raise ContractError(
                SYNTAX_SHAPE,
                "The signature must be forward(self, batch_dict, labels=None) with exactly these names and no other "
                f"required argument; found forward(self, {', '.join(map(str, parameters.values()))}).",
            )

    def check_collectives(self) -> None:
        """Scan only files that were really imported, so trainer and test files do not count."""
        for module in list(sys.modules.values()):
            file = getattr(module, "__file__", None)
            if not isinstance(file, str) or "forecast_backbones" not in file:  # resolving every module is slow
                continue
            path = Path(file).resolve()
            if path.suffix != ".py" or not path.is_relative_to(self.model_dir):
                continue
            for line, name in find_collectives(path.read_text(encoding="utf-8")):
                raise ContractError(
                    SYNTAX_SHAPE,
                    f"{path.relative_to(self.workspace)}:{line} uses the distributed collective '{name}'. Validation runs "
                    "a different number of batches on every rank, so it would deadlock; remove it.",
                )

    # -- dynamic behaviour

    def check_logits(self, output: Any, call: str) -> None:
        import torch

        # ModelOutput is an OrderedDict with attributes; plain dicts, tuples and tensors break the trainer.
        if not (isinstance(output, Mapping) and hasattr(output, "logits") and hasattr(output, "loss")):
            raise ContractError(
                SYNTAX_SHAPE,
                f"{call} returned a {_type_name(output)}; return a dict-like ModelOutput with .loss and .logits "
                "(e.g. TransformersAdaptedModelOutput).",
            )
        logits, expected = output.logits, (BATCH_SIZE, self.spec["prediction_length"])
        if not isinstance(logits, torch.Tensor) or not logits.is_floating_point():
            raise ContractError(SYNTAX_SHAPE, f"{call}: logits must be a floating point tensor, got {_type_name(logits)}.")
        if tuple(logits.shape) != expected:
            raise ContractError(SYNTAX_SHAPE, f"{call}: logits have shape {tuple(logits.shape)}, expected {expected}.")
        bad = int((~torch.isfinite(logits)).sum())
        if bad:
            raise ContractError(NAN_BUDGET, f"{call}: {bad} of {logits.numel()} logits are NaN or Inf.")

    def check_training(self, model: Any) -> Dict[str, Any]:
        import torch

        self.enter("train_forward")
        call = "model(batch_dict=..., labels=...)"
        batch, labels = copy.deepcopy(self.batch)
        model.train()
        # CPU time, not wall time: concurrent rollouts on a busy host must not fail a cheap model.
        # A model that sleeps instead of computing still runs into the overall timeout.
        started = time.process_time()
        output = model(batch_dict=batch, labels=labels)
        forward_seconds = time.process_time() - started
        self.check_logits(output, call)
        loss = output.loss
        if loss is None or "loss" not in output:
            raise ContractError(SYNTAX_SHAPE, f"{call} must return a loss that is readable as out.loss and out['loss'].")
        if not isinstance(loss, torch.Tensor) or loss.ndim != 0:
            shape = tuple(loss.shape) if isinstance(loss, torch.Tensor) else _type_name(loss)
            raise ContractError(SYNTAX_SHAPE, f"{call}: loss must be a scalar tensor, got {shape}.")
        if not torch.isfinite(loss):
            raise ContractError(NAN_BUDGET, f"{call}: loss is {loss.item()}.")

        self.enter("backward")
        if not loss.requires_grad:
            raise ContractError(SYNTAX_SHAPE, "The loss carries no gradient; it was detached or uses no trainable parameter.")
        started = time.process_time()
        loss.backward()
        step_seconds = forward_seconds + time.process_time() - started
        without_grad = self.check_gradients(model)

        self.enter("train_step_time")
        limit = self.spec["max_step_seconds"]
        if step_seconds > limit:
            raise ContractError(NAN_BUDGET, f"Forward and backward took {step_seconds:.2f}s of CPU time for a batch of "
                                            f"{BATCH_SIZE}; the limit is {limit}s. Replace slow loops with tensor operations.")
        details = {"forward_ms": round(forward_seconds * 1000, 1), "step_ms": round(step_seconds * 1000, 1)}
        if without_grad:
            details["params_without_grad"] = without_grad
        return details

    @staticmethod
    def check_gradients(model: Any) -> int:
        """Return how many trainable parameter tensors received no gradient.

        Those are accepted: upstream trains with `ddp_find_unused_parameters=true`, and its own models
        contain branches a given config leaves unused. The count is reported so that a disconnected
        module stays visible. What fails is a model in which nothing at all learns.
        """
        import torch

        without_grad, bad, nonzero = 0, [], False
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            if parameter.grad is None:
                without_grad += 1
                continue
            grad = parameter.grad.coalesce().values() if parameter.grad.is_sparse else parameter.grad
            if not torch.isfinite(grad).all():
                bad.append(name)
            elif grad.any():
                nonzero = True
        if bad:
            more = f" and {len(bad) - 5} more" if len(bad) > 5 else ""
            raise ContractError(NAN_BUDGET, f"NaN or Inf gradients after loss.backward() in: {', '.join(bad[:5])}{more}.")
        if not nonzero:
            raise ContractError(SYNTAX_SHAPE, "All parameter gradients are missing or zero; the loss does not depend on the "
                                              "trainable parameters.")
        return without_grad

    def check_inference(self, model: Any) -> None:
        import torch

        self.enter("inference")
        batch, _ = copy.deepcopy(self.batch)  # fresh copy: training may have stored labels in the first one
        model.eval()
        with torch.no_grad():
            output = model(batch_dict=batch)
        self.check_logits(output, "model(batch_dict=...) without labels")


# --------------------------------------------------------------------------- architecture

_MAX_DESCRIBED = 60


def describe_architecture(model: Any, batch: Batch) -> Dict[str, Any]:
    """Config, submodules of the first two levels and what flows through them, for ``inspect_model_arch``."""
    import torch
    from torch.nn.parameter import is_lazy

    def size(module: Any) -> int:
        return sum(parameter.numel() for parameter in module.parameters() if not is_lazy(parameter))

    submodules = [(name, module) for name, module in model.named_modules() if name and name.count(".") < 2]
    flow: Dict[str, List[Any]] = {}  # in the order of the first call: name, class, input, output, calls
    handles = []
    for name, module in submodules:
        def before(module: Any, args: Any, kwargs: Any, name: str = name) -> None:
            row = flow.setdefault(name, [name, _type_name(module), _shape((args, kwargs)), "?", 0])
            row[4] += 1

        def after(module: Any, args: Any, output: Any, name: str = name) -> None:
            flow[name][3] = _shape(output)

        handles += [module.register_forward_pre_hook(before, with_kwargs=True), module.register_forward_hook(after)]
    try:
        model.eval()
        with torch.no_grad():
            model(batch_dict=copy.deepcopy(batch[0]))
    finally:
        for handle in handles:
            handle.remove()
    return {
        "model_class": _type_name(model),
        "total_params": size(model),
        "config": _plain_config(getattr(model, "config", None) or getattr(model, "cfg", None)),
        "modules": [[name, _type_name(module), size(module)] for name, module in submodules[:_MAX_DESCRIBED]],
        "flow": list(flow.values())[:_MAX_DESCRIBED],
    }


def _shape(value: Any, depth: int = 0) -> str:
    """The shape of the first tensor in a nested value."""
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        return str(list(value.shape))
    items = value.values() if isinstance(value, Mapping) else value if isinstance(value, (list, tuple)) else ()
    return next((found for item in items if depth < 4 and (found := _shape(item, depth + 1)) != "?"), "?")


def _plain_config(config: Any) -> Dict[str, Any]:
    """Single values and short lists of a config, one level deep."""
    def short(value: Any) -> bool:
        return value is None or isinstance(value, (bool, int, float)) or (isinstance(value, str) and len(value) <= 80)

    def keep(items: Any) -> Dict[str, Any]:
        return {str(key): value for key, value in list(items)[:80]
                if short(value) or (isinstance(value, (list, tuple)) and len(value) <= 6 and all(map(short, value)))}

    if not isinstance(config, Mapping):
        return {}
    return {**keep(config.items()), **{str(key): keep(value.items()) for key, value in list(config.items())[:80] if isinstance(value, Mapping)}}


# --------------------------------------------------------------------------- result and entry point


def _describe(exc: BaseException) -> str:
    """One line per linked exception, oldest first.

    `try: from .x import y / except ImportError: from x import y` is common in the target models and
    ends in a misleading "No module named 'x'"; the first error is the one to repair.
    """
    chain: List[BaseException] = []
    current: Optional[BaseException] = exc
    while current is not None and current not in chain:
        chain.append(current)
        current = current.__cause__ or current.__context__
    lines = [f"{_type_name(e)}: {str(e)[:300]}" for e in reversed(chain)]
    return lines[0] if len(lines) == 1 else " | then ".join(lines[-3:])


def _model_traceback(exc: BaseException) -> str:
    """Traceback without the leading frames of this file and of importlib."""
    frame = exc.__traceback__
    while frame and (frame.tb_frame.f_code.co_filename == __file__ or "importlib" in frame.tb_frame.f_code.co_filename):
        frame = frame.tb_next
    return "".join(traceback.format_exception(type(exc), exc.with_traceback(frame), frame))


def _is_out_of_memory(exc: BaseException) -> bool:
    return isinstance(exc, MemoryError) or "can't allocate memory" in str(exc)


def execute(request: Dict[str, Any], batch: Batch, on_stage: Callable[[str], None] = lambda stage: None) -> Dict[str, Any]:
    """Run every check and turn any outcome, including SystemExit, into a JSON-ready result."""
    return judge(ContractCheck(request, batch, on_stage))


def judge(check: ContractCheck) -> Dict[str, Any]:
    try:
        return {"passed": True, "details": check.run()}
    except ContractError as exc:
        return {"passed": False, "failure_tag": exc.tag, "failed_check": check.stage, "message": str(exc)}
    except BaseException as exc:  # noqa: BLE001 - model code may raise anything, e.g. SystemExit
        out_of_memory = _is_out_of_memory(exc)
        headline = "The model needs too much memory; reduce its size" if out_of_memory else STAGE_ERRORS[check.stage]
        return {
            "passed": False,
            "failure_tag": NAN_BUDGET if out_of_memory else SYNTAX_SHAPE,
            "failed_check": check.stage,
            "message": f"{headline}. {_describe(exc)}",
            "traceback": _model_traceback(exc),
        }


def main() -> None:
    exchange = Path(sys.argv[1])
    request = json.loads((exchange / "request.json").read_text(encoding="utf-8"))
    sys.argv = sys.argv[:1]
    sys.path[0] = request["workspace"]  # instead of this file's directory, whose modules would shadow others

    def write(name: str, text: str) -> None:
        temporary = exchange / f"{name}.tmp"
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, exchange / name)

    try:
        batch = build_batch(request["spec"])
        import torch
        import yaml  # noqa: F401 - checked here so that a missing package is not blamed on the model

        torch.set_num_threads(1)
    except BaseException:  # noqa: BLE001
        write("result.json", json.dumps({"setup_error": traceback.format_exc()}))
        os._exit(1)

    with open(exchange / "stack.txt", "w", encoding="utf-8") as stack:
        # Shortly before the parent kills us, record where the model hangs; also covers segfaults.
        faulthandler.enable(stack)
        faulthandler.dump_traceback_later(0.8 * request["spec"]["timeout_s"], file=stack)
        check = ContractCheck(request, batch, lambda stage: write("stage", stage))
        result = judge(check)
        faulthandler.cancel_dump_traceback_later()
        write("result.json", json.dumps(result))
        if result["passed"]:  # the verdict is written, so nothing from here on can change it
            with contextlib.suppress(BaseException):
                write("arch.json", json.dumps(describe_architecture(check.model, batch), default=str))
        # Skip atexit hooks and non-daemon threads of the model; the verdict is already written.
        os._exit(0)


if __name__ == "__main__":
    main()
