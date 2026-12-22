"""``solarevo check-env``: can this machine run episodes? Takes seconds and trains nothing."""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, NamedTuple, Optional

from solarevo.episode import Components, EpisodeConfig
from solarevo.tools import OPENAI_TOOL_SCHEMAS
from solarevo.tools.context import ExperimentNode
from solarevo.verifiers.workspace import WorkspaceManager

PACKAGES = ("numpy", "pandas", "pyarrow", "yaml", "torch", "transformers", "accelerate", "datasets", "einops")
REQUIRED_FILES = ("pipelines/training.py", "pipelines/evaluation_metrics.py")
MODEL_FILES = ("transformer_models.py", "config/configs.yaml")

_PROBE = f"""
import importlib.util, json, platform
result = {{"python": platform.python_version(), "missing": [n for n in {PACKAGES!r} if not importlib.util.find_spec(n)]}}
if "torch" not in result["missing"]:
    import torch
    result.update(torch=torch.__version__, cuda_devices=torch.cuda.device_count())
print(json.dumps(result))
"""


class Check(NamedTuple):
    status: str  # PASS, WARN or FAIL; only FAIL makes the machine unusable
    name: str
    detail: str


def probe_python() -> Dict[str, Any]:
    """Packages and CUDA as the L1/L2 child processes will see them: same interpreter, new process."""
    child = subprocess.run([sys.executable, "-c", _PROBE], capture_output=True, text=True, timeout=120)
    if child.returncode != 0:
        lines = child.stderr.strip().splitlines()
        raise RuntimeError(lines[-1] if lines else f"exit code {child.returncode}")
    return json.loads(child.stdout.splitlines()[-1])


def check_environment(
    config: EpisodeConfig, components: Components = Components(), *, api_key: Optional[str] = None, skip_llm: bool = False
) -> List[Check]:
    """Run every check, also after one failed: a new machine usually has more than one problem."""
    # Both children import torch, which dominates the time.
    with ThreadPoolExecutor(1) as executor:
        python = executor.submit(components.probe_python)
        checks = [_guard("target repo", lambda: _target_repo(config)), *_data(config)]
        checks.append(_guard("L1 contract", lambda: _l1_contract(config, components)))
        checks += _python(python.result)
    if not skip_llm:
        checks.append(_guard("LLM", lambda: _llm(config, components, api_key)))
    return checks


def _guard(name: str, check: Callable[[], str]) -> Check:
    try:
        return Check("PASS", name, check())
    except Exception as exc:
        text = " ".join(str(exc).split())
        return Check("FAIL", name, text[:500] or type(exc).__name__)


def _target_repo(config: EpisodeConfig) -> str:
    repo = Path(config.target_repo)
    if not repo.is_dir():
        raise ValueError(f"Not a directory: {repo}")
    wanted = [*REQUIRED_FILES, *(f"forecast_backbones/{config.base_model}/{name}" for name in MODEL_FILES)]
    missing = [name for name in wanted if not (repo / name).is_file()]
    if missing:
        raise ValueError(f"{repo} lacks {', '.join(missing)}")
    return f"{repo} with model {config.base_model}"


def _data(config: EpisodeConfig) -> List[Check]:
    checks = []
    for name in ("train_dir", "valid_dir"):
        path = getattr(config, name)
        if path:
            checks.append(Check("PASS" if Path(path).exists() else "FAIL", name, path))
    return checks


def _l1_contract(config: EpisodeConfig, components: Components) -> str:
    """The unmodified model, in a real sandbox: covers copying, isolation and the child process."""
    with tempfile.TemporaryDirectory(prefix="solarevo_check_") as directory:
        manager = WorkspaceManager(config.target_repo, directory, config.base_model)
        with manager.session("check") as workspace:
            node = ExperimentNode("exp_0", None, "Reproduce", "Unmodified baseline")
            passed, details = components.make_l1_verifier()(workspace, node)
            manager.verify_frozen(workspace)
    if not passed:
        raise ValueError(details.get("message", "failed"))
    shown = [f"{key}={details[key]}" for key in ("model_class", "total_params_m", "forward_ms") if key in details]
    return ", ".join(shown) or "passed"


def _python(result: Callable[[], Dict[str, Any]]) -> List[Check]:
    try:
        info = result()
    except Exception as exc:
        return [Check("FAIL", "packages", " ".join(str(exc).split())[:500])]
    missing = info.get("missing")
    checks = [Check("FAIL", "packages", f"missing: {', '.join(missing)}") if missing
              else Check("PASS", "packages", f"Python {info['python']}, torch {info['torch']}")]
    devices = info.get("cuda_devices", 0)
    # Without a GPU the L2 proxy still runs, but slowly.
    checks.append(Check("PASS", "CUDA", f"{devices} device(s)") if devices else Check("WARN", "CUDA", "no device; L2 would train on the CPU"))
    return checks


def _llm(config: EpisodeConfig, components: Components, api_key: Optional[str]) -> str:
    if not config.model:
        raise ValueError("Give --model, or --skip-llm to check without a server")
    if not api_key:
        raise ValueError(f"Environment variable {config.api_key_env} is not set")
    params = {"timeout": 20, **({} if "max_completion_tokens" in config.request_params else {"max_tokens": 16}), **config.request_params}
    client = components.make_client(dataclasses.replace(config, request_params=params), api_key)
    # With the real tools: servers started without tool-call support reject exactly this.
    client.complete([{"role": "user", "content": "Read the diagnosis of exp_0."}], OPENAI_TOOL_SCHEMAS)
    return f"{config.model} accepts chat completions with tools"
