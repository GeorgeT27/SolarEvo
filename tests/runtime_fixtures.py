"""Shared workspace/action builders for runtime tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from solarevo.tools import ToolContext

MODEL_REL = "forecast_backbones/exp_m6/transformer_models.py"
VALID = "class M6Model:\n    use_moe = True\n"
BROKEN = "class M6Model:\n    def broken(:\n"


def make_context(root: Path, **overrides: Any) -> ToolContext:
    path = root / MODEL_REL
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("class M6Model:\n    dropout = 0.1\n", encoding="utf-8")
    kwargs: Dict[str, Any] = {
        "diagnoses": {"exp_0": {"station": "station_01", "cloudy_ramp_mae": 0.148}},
        "max_trials": 3,
        "max_l1_retries": 2,
        "l1_verifier": lambda ws, node: (True, {"shape_ok": True}),
        "l2_verifier": lambda ws, node: (True, {"metrics": {"nanwang_short": 85.1}, "delta_gain": 0.009}),
    }
    kwargs.update(overrides)
    return ToolContext(root, **kwargs)


def call(name: str, call_id: str = "call_x", **arguments: Any) -> Dict[str, Any]:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def act(*calls: Dict[str, Any], reasoning: str = "because", content: str = "") -> Dict[str, Any]:
    return {"role": "assistant", "reasoning": reasoning, "content": content, "tool_calls": list(calls)}


def patch(replacement: str = VALID, hypothesis: str = "Add ramp gating for cloudy segments.") -> Dict[str, Any]:
    return call(
        "apply_patch",
        file_path=MODEL_REL,
        mode="write_file",
        action_type="Composition",
        hypothesis=hypothesis,
        replacement=replacement,
    )


def verify(mode: str, **extra: Any) -> Dict[str, Any]:
    return call("verify_and_run", mode=mode, **extra)


def score_baseline() -> Dict[str, Any]:
    """The shortest way to spend a trial: finish is refused before the first one."""
    return verify("l2", exp_id="exp_0")


def rollback(target: str) -> Dict[str, Any]:
    return call("rollback_or_finish", mode="rollback", target_exp_id=target, summary="Revert this branch.")


def finish(target: str) -> Dict[str, Any]:
    return call("rollback_or_finish", mode="finish", target_exp_id=target, summary="Submit best experiment.")
