"""Run unmodified solarevo CLI with ONLY an in-memory macOS shim for os.waitid in _run_process_group.

Source repositories (SolarEvo and NextGenPVForecast) are NOT modified on disk.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import solarevo.verifiers.l2_proxy_runner as l2_mod
import solarevo.diagnose.sensitivity_probe as probe_mod
from solarevo.cli import main as cli_main


def _macos_run_process_group(
    argv: List[str], cwd: Path, env: Dict[str, str], log_path: Path, timeout_s: float
) -> Optional[int]:
    with log_path.open("wb") as log:
        process = subprocess.Popen(
            argv,
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    exited = False
    deadline = time.monotonic() + timeout_s
    try:
        while time.monotonic() < deadline:
            if process.poll() is not None:
                exited = True
                break
            time.sleep(0.05)
    finally:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        process.wait()
    return process.returncode if exited else None


if not hasattr(os, "waitid"):
    l2_mod._run_process_group = _macos_run_process_group
    probe_mod._run_process_group = _macos_run_process_group

if __name__ == "__main__":
    raise SystemExit(cli_main(sys.argv[1:]))
