"""Which inputs does a trained model use? Measured by inference alone, without another training.

An input is replaced and the rise of the daytime error is its ``drop``. The default replacement comes from
another day of the same station and the same issue time. Zeros, or values of just any other window, mostly
destroy the position of day and night: a model that reads nothing but that out of irradiance then looks as
if it depended on the weather.

A low drop means that the model does not use the input *given the others*. The same information may reach it
through another input, or the short proxy training may not have taught it yet. It does not say how much
the input could contribute.

Importing this module needs neither numpy nor torch.
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Union

from solarevo.verifiers.l2_proxy_runner import (
    L2ProxyConfig,
    L2RunResult,
    _absolute,
    _child_env,
    _log_tail,
    _message,
    _run_process_group,
)

MODES = ("same_time", "shuffle", "zero")
_WORKER = Path(__file__).with_name("_probe_worker.py")


@dataclass(frozen=True)
class ProbeConfig:
    """Settings of one probe.

    Args:
        mode: "same_time" swaps values between days, within station and issue time. "shuffle" swaps them
            between any windows and "zero" sets them to zero; see the module docstring before using either.
        inputs: Columns to probe one by one, or ``{group: columns}`` to replace several together, which
            shows information that inputs share. Default: the inputs in the model's data config, and
            ``tsfm_cov_predict`` if the data has it.
        max_windows: Validation windows to run, spread over stations, issue times and days.
        min_windows: With fewer windows that have a partner, an input is "not_measurable".
        repeats: Independent permutations to average. Each costs one pass over the windows per input.
        unused_ratio: A change up to this fraction of the model's own error counts as "unused".
    """

    mode: str = "same_time"
    inputs: Optional[Union[Sequence[str], Mapping[str, Sequence[str]]]] = None
    max_windows: int = 256
    repeats: int = 1
    seed: int = 0
    min_windows: int = 16
    unused_ratio: float = 0.01
    batch_size: int = 64
    step_minutes: int = 15
    timeout_s: float = 120.0

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        if self.max_windows < 2 or min(self.repeats, self.min_windows, self.batch_size, self.step_minutes) < 1:
            raise ValueError("max_windows must be at least 2; repeats, min_windows, batch_size and step_minutes at least 1")
        if self.timeout_s <= 0 or self.unused_ratio < 0:
            raise ValueError("timeout_s must be positive and unused_ratio not negative")


def probe_inputs(
    model: Any,
    batch: Mapping[str, Any],
    inputs: Union[Sequence[str], Mapping[str, Sequence[str]]],
    *,
    truth: Any,
    capacity: Any,
    issued: Any,
    station: Optional[Sequence[Any]] = None,
    probe: ProbeConfig = ProbeConfig(),
) -> Dict[str, Any]:
    """Probe a PyTorch model on a batch in memory.

    Args:
        model: Called as ``model(batch_dict)``; returns the forecast ``[N, P]`` or an object with ``logits``.
        batch: The model's inputs, one row per window. Neither it nor the model is changed.
        truth: ``[N, P]`` in the unit of the forecast; NaN where missing.
        capacity: ``[N]``, in the same unit.
        issued: ``[N]`` local issue times (datetime64). Step i of a window is ``(i + 1) * step_minutes`` later.
        station: ``[N]`` station of each window; one station if omitted.

    Returns:
        ``{"mode", "n_windows", "n_stations", "nrmse_pct", "inputs": [...]}``. Each input has a ``name`` and a
        ``status``: "used", "unused" or "harmful" (the forecast improves without it, so ``drop`` is
        negative), with a ``drop`` in percentage points of daytime nRMSE, largest first;
        "not_measurable" with a ``reason``; or "not_read" if the model never asked its batch for it.
    """
    from . import _probe_worker

    settings = {**asdict(probe), "inputs": probe.inputs}
    for name in ("inputs", "max_windows", "timeout_s"):  # used by run_sensitivity_probe only
        del settings[name]
    return _probe_worker.probe_inputs(
        model, batch, inputs, truth=truth, capacity=capacity, issued=issued, station=station, **settings
    )


def run_sensitivity_probe(
    workspace: Path, run: L2RunResult, config: L2ProxyConfig, probe: ProbeConfig = ProbeConfig()
) -> Dict[str, Any]:
    """Probe the checkpoint that an L2 run left behind, in a child process.

    The workspace must still hold the code that was trained, and ``run.run_dir`` its files. The result is that
    of ``probe_inputs``.

    Raises:
        RuntimeError: The run has no checkpoint, or the probe failed or timed out.
    """
    workspace, run_dir = Path(workspace).resolve(), Path(run.run_dir).resolve()
    bundle = run_dir / "final_checkpoint" / "bundle.json"
    if not bundle.is_file():
        raise RuntimeError(f"The sensitivity probe needs the checkpoint of an L2 run; there is no {bundle}")
    directory = Path(tempfile.mkdtemp(prefix="probe_", dir=run_dir))
    log_path, request_path, result_path = directory / "probe.log", directory / "request.json", directory / "result.json"
    settings = asdict(probe)
    del settings["timeout_s"]
    request = {
        "workspace": str(workspace),
        "result_path": str(result_path),
        "base_model": config.base_model,
        "bundle": str(bundle),
        "predictions": str(run.pred_parquet_path or run_dir / "validation" / "predictions.parquet"),
        "valid_dir": _absolute(config.valid_dir),
        "probe": settings,
    }
    request_path.write_text(json.dumps(request, indent=2), encoding="utf-8")
    argv = [config.python, str(_WORKER), str(request_path)]
    returncode = _run_process_group(argv, workspace, _child_env(config, directory, directory), log_path, probe.timeout_s)

    if returncode is None:
        headline = f"The sensitivity probe exceeded timeout_s={probe.timeout_s:g}; its process group was killed."
        raise RuntimeError(_message(headline, _log_tail(log_path)))
    if returncode != 0 or not result_path.is_file():
        headline = f"The sensitivity probe died without a result (exit code {returncode})."
        raise RuntimeError(_message(headline, _log_tail(log_path)))
    outcome = json.loads(result_path.read_text(encoding="utf-8"))
    if not outcome["ok"]:
        raise RuntimeError(_message(f"The sensitivity probe failed ({outcome['failure_kind']}).", outcome["traceback"]))
    return outcome["result"]
