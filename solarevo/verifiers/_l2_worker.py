"""Child process of the L2 proxy: train the workspace's model once and score it.

Run as ``python _l2_worker.py <request.json>``; the outcome goes to ``request["result_path"]``, because
model code may print anything to stdout. Imports nothing from ``solarevo``: only the workspace's own
packages may be on ``sys.path``.

Training uses ``mode=train`` and scoring uses the frozen ``evaluate_bundle`` on the final checkpoint.
``mode=train_validate`` is unsuitable: it refuses any split that cannot score all four boards (so a
board could never be None), and its per-board winners would report four different checkpoints.
"""

from __future__ import annotations

import importlib
import inspect
import json
import os
import re
import sys
import traceback
from pathlib import Path
from typing import Any, Dict

FROZEN_PACKAGES = ("pipelines", "interfaces")
HEAVY_PACKAGES = ("pyarrow.parquet", "pandas", "torch", "transformers.trainer")

# Messages of the frozen trainer/evaluator for a model that produced NaN/inf, plus CUDA/CPU OOM.
DIVERGED = re.compile(r"loss must be finite|non-finite loss|Predictions must be finite|expected finite|diverged")
OUT_OF_MEMORY = re.compile(r"out of memory|can't allocate memory", re.IGNORECASE)


class IntegrityError(RuntimeError):
    """The code that ran, or would run, is not the workspace's code."""


def preload_heavy_packages() -> None:
    """Import third-party packages with their installed bytecode, before the workspace is importable.

    The parent sets PYTHONPYCACHEPREFIX to an empty directory so that no bytecode planted in the
    workspace is ever read. Compiling torch and transformers from source as well would add ~20 s per run.
    """
    prefix, sys.pycache_prefix = sys.pycache_prefix, None
    try:
        for name in HEAVY_PACKAGES:
            try:
                importlib.import_module(name)
            except ImportError:
                pass  # The pipeline reports a package it really needs.
    finally:
        sys.pycache_prefix = prefix


def check_module_origins(workspace: Path, base_model: str) -> None:
    """Fail if any imported pipeline/model module comes from outside the workspace.

    ``pipelines`` and ``forecast_backbones`` have no ``__init__.py``, so another copy on ``sys.path``
    could supply single modules. ``forecast_backbones/<base>`` must be the mutable ``exp_<base>``.
    """
    exp_dir = workspace / "forecast_backbones" / f"exp_{base_model}"
    model_package = f"forecast_backbones.{base_model}"
    expected = {name: workspace / name for name in FROZEN_PACKAGES}
    expected["forecast_backbones"] = workspace / "forecast_backbones"
    for name, module in list(sys.modules.items()):
        origin = getattr(module, "__file__", None)
        root = expected.get(name.split(".")[0])
        if root is None or origin is None:
            continue
        if name == model_package or name.startswith(model_package + "."):
            root = exp_dir
        if not Path(origin).resolve().is_relative_to(root):
            raise IntegrityError(f"Module {name} was loaded from {Path(origin).resolve()}, expected inside {root}")


def run(request: Dict[str, Any]) -> Dict[str, Any]:
    workspace, run_dir = Path(request["workspace"]), Path(request["run_dir"])
    base_model, experiment = request["base_model"], request["experiment"]

    from pipelines import evaluation_metrics, model_registry, training, training_config, training_data

    check_module_origins(workspace, base_model)
    if set(evaluation_metrics.METRICS) != set(request["metrics"]):
        raise IntegrityError(f"Frozen METRICS {evaluation_metrics.METRICS} differ from {request['metrics']}")
    model_class = model_registry.import_model_class(base_model)
    check_module_origins(workspace, base_model)
    model_file = Path(inspect.getfile(model_class)).resolve()
    exp_dir = workspace / "forecast_backbones" / f"exp_{base_model}"
    if not model_file.is_relative_to(exp_dir):
        raise IntegrityError(f"Model class {model_class.__name__} is defined in {model_file}, expected inside {exp_dir}")

    # mode=train skips the frozen overlap check for the validation split.
    job = training_config.load_training_config(experiment)
    training_data.check_disjoint_splits({**job, "mode": "train_validate"})

    root = Path(training.execute_training(experiment))
    checkpoint = json.loads((root / "last" / "checkpoint.json").read_text(encoding="utf-8"))
    max_steps = experiment["train"]["max_steps"]
    if 0 < max_steps < checkpoint["step"]:
        raise IntegrityError(f"Training ran {checkpoint['step']} steps, more than the proxy budget of {max_steps}")

    bundle_path = run_dir / "final_checkpoint" / "bundle.json"
    bundle_path.parent.mkdir()
    trial_config = root / "trials" / "trial_00000" / "config.json"
    bundle_path.write_text(json.dumps({**checkpoint, "trial_config": str(trial_config)}), encoding="utf-8")
    report = training.evaluate_bundle(bundle_path, experiment["data"]["valid_dir"], run_dir / "validation")
    check_module_origins(workspace, base_model)
    return {
        "ok": True,
        "metrics": {name: report["scores"][name] for name in request["metrics"]},
        "eligible_entities": report["eligible_entities"],
        "checkpoint_step": checkpoint["step"],
        "model_file": str(model_file),
    }


def describe_failure(exc: BaseException) -> Dict[str, Any]:
    text = f"{type(exc).__name__}: {exc}"
    if isinstance(exc, IntegrityError):
        kind = "integrity"
    elif isinstance(exc, MemoryError) or OUT_OF_MEMORY.search(text):
        kind = "oom"
    elif DIVERGED.search(text):
        kind = "diverged"
    else:
        kind = "code_error"
    return {"ok": False, "failure_kind": kind, "traceback": traceback.format_exc()}


def main() -> None:
    request = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    del sys.path[0]  # this script's own directory
    preload_heavy_packages()
    sys.path.insert(0, request["workspace"])
    try:
        outcome = run(request)
    except BaseException as exc:  # including SystemExit raised by model code
        traceback.print_exc()
        outcome = describe_failure(exc)
    result_path = Path(request["result_path"])
    temporary = result_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(outcome), encoding="utf-8")
    temporary.replace(result_path)
    sys.stdout.flush()
    sys.stderr.flush()
    # Skip interpreter teardown: threads left by model code could block it until the timeout.
    os._exit(0)


if __name__ == "__main__":
    main()
