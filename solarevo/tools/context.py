"""Sandbox ToolContext: path whitelist, lineage snapshots, and budget tracking."""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .protocol import TrajectoryBudget


@dataclass
class ExperimentNode:
    """One node in the AIDE-style experiment lineage tree."""

    exp_id: str
    parent_exp_id: Optional[str]
    action_type: str
    hypothesis: str
    changed_files: List[str] = field(default_factory=list)
    diff_summary: str = ""
    l1_passed: bool = False
    l2_metrics: Optional[Dict[str, float]] = None
    delta_gain: Optional[float] = None
    failure_tag: Optional[str] = None
    snapshot_dir: Optional[str] = None
    target_region: Optional[str] = None  # a protocol.Region value
    slice_effect: Optional[str] = None  # e.g. "clear:+0.10,ramp:-1.40", change of nRMSE in % of capacity


# Callable signatures for pluggable L1 / L2 / L3 verifiers
L1VerifierFn = Callable[[Path, ExperimentNode], Tuple[bool, Dict[str, Any]]]
L2VerifierFn = Callable[[Path, ExperimentNode], Tuple[bool, Dict[str, Any]]]
L3VerifierFn = Callable[[Path, ExperimentNode], Tuple[bool, Dict[str, Any]]]


class ToolContext:
    """Holds isolated workspace state, frozen/mutable boundaries, and experiment lineage.

    Security & Anti-Reward-Hacking invariants:
    - Reads are restricted to `read_allow_prefixes` inside `workspace_root` (no `..` escape).
    - Writes are strictly restricted to `write_allow_prefixes` (default: `forecast_backbones/exp_`).
    - Frozen directories (`pipelines/`, `eval_shell/`, `eval_shell_480/`, test data) can never be mutated.
    """

    def __init__(
        self,
        workspace_root: Path | str,
        *,
        diagnoses: Optional[Dict[str, Dict[str, Any]]] = None,
        max_trials: int = 5,
        max_l1_retries: int = 3,
        significance_delta: float = 0.002,
        read_allow_prefixes: Tuple[str, ...] = (
            "forecast_backbones/",
            "interfaces/",
            "docs/",
        ),
        write_allow_prefixes: Tuple[str, ...] = ("forecast_backbones/exp_",),
        allow_l3: bool = False,
        l1_verifier: Optional[L1VerifierFn] = None,
        l2_verifier: Optional[L2VerifierFn] = None,
        l3_verifier: Optional[L3VerifierFn] = None,
        snapshots_root: Optional[Path | str] = None,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.snapshots_root = (
            Path(snapshots_root).resolve()
            if snapshots_root is not None
            else (self.workspace_root / ".solarevo_snapshots").resolve()
        )
        self.snapshots_root.mkdir(parents=True, exist_ok=True)

        self.diagnoses: Dict[str, Dict[str, Any]] = dict(diagnoses or {})
        self.max_trials = max_trials
        self.used_trials = 0
        self.max_l1_retries = max_l1_retries
        self.l1_retries_used = 0
        self.significance_delta = significance_delta

        self.read_allow_prefixes = read_allow_prefixes
        self.write_allow_prefixes = write_allow_prefixes
        self.allow_l3 = allow_l3

        self.l1_verifier = l1_verifier
        self.l2_verifier = l2_verifier
        self.l3_verifier = l3_verifier

        self.finished: bool = False
        self.final_exp_id: Optional[str] = None
        self.final_summary: Optional[str] = None

        # Initialize root baseline node exp_0
        self._exp_counter = 0
        self.current_exp_id = "exp_0"
        self.lineage: Dict[str, ExperimentNode] = {
            "exp_0": ExperimentNode(
                exp_id="exp_0",
                parent_exp_id=None,
                action_type="Reproduce",
                hypothesis="Baseline anchor model before Auto-Research modifications.",
                l1_passed=True,
            )
        }
        self._snapshot_mutable_area("exp_0")

    def budget(self) -> TrajectoryBudget:
        return TrajectoryBudget(
            max_trials=self.max_trials,
            used_trials=self.used_trials,
            remaining_trials=max(0, self.max_trials - self.used_trials),
            l1_retries_used=self.l1_retries_used,
            max_l1_retries=self.max_l1_retries,
        )

    def resolve_safe_path(self, rel_path: str, *, for_write: bool) -> Tuple[Optional[Path], Optional[str]]:
        """Validate relative path against workspace containment and allowlist prefixes."""
        cleaned = rel_path.strip().replace("\\", "/")
        if not cleaned or cleaned.startswith("/") or ".." in Path(cleaned).parts:
            return None, f"Path '{rel_path}' must be a clean relative path inside workspace without '..'."

        resolved = (self.workspace_root / cleaned).resolve()
        try:
            rel_posix = resolved.relative_to(self.workspace_root).as_posix()
        except ValueError:
            return None, f"Path '{rel_path}' escapes workspace root."

        prefixes = self.write_allow_prefixes if for_write else self.read_allow_prefixes
        if not any(rel_posix.startswith(prefix) for prefix in prefixes):
            mode_label = "write" if for_write else "read"
            return (
                None,
                f"Permission denied for {mode_label} on '{rel_posix}'. "
                f"Allowed prefixes: {list(prefixes)}. Frozen pipelines/eval_shell cannot be modified.",
            )
        return resolved, None

    def next_exp_id(self) -> str:
        self._exp_counter += 1
        return f"exp_{self._exp_counter}"

    def _snapshot_mutable_area(self, exp_id: str) -> str:
        """Snapshot all files matching write_allow_prefixes for fast rollback."""
        snap_dir = self.snapshots_root / exp_id
        if snap_dir.exists():
            shutil.rmtree(snap_dir)
        snap_dir.mkdir(parents=True, exist_ok=True)

        fb_root = self.workspace_root / "forecast_backbones"
        if fb_root.exists():
            for item in fb_root.iterdir():
                rel = f"forecast_backbones/{item.name}"
                if any(rel.startswith(p.rstrip("/")) for p in self.write_allow_prefixes):
                    dst = snap_dir / rel
                    if item.is_dir():
                        shutil.copytree(item, dst)
                    elif item.is_file():
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(item, dst)

        if exp_id in self.lineage:
            self.lineage[exp_id].snapshot_dir = str(snap_dir)
        return str(snap_dir)

    def restore_snapshot(self, target_exp_id: str) -> Tuple[bool, str]:
        """Restore mutable area to a historical experiment snapshot."""
        if target_exp_id not in self.lineage:
            return False, f"Unknown target_exp_id '{target_exp_id}'. Available: {list(self.lineage.keys())}"
        snap_path_str = self.lineage[target_exp_id].snapshot_dir
        if not snap_path_str or not Path(snap_path_str).exists():
            return False, f"Snapshot missing for '{target_exp_id}'."

        snap_dir = Path(snap_path_str)
        # Clear current mutable exp_* directories under forecast_backbones
        fb_root = self.workspace_root / "forecast_backbones"
        if fb_root.exists():
            for item in list(fb_root.iterdir()):
                rel = f"forecast_backbones/{item.name}"
                if any(rel.startswith(p.rstrip("/")) for p in self.write_allow_prefixes):
                    if item.is_dir():
                        shutil.rmtree(item)
                    elif item.is_file():
                        item.unlink()

        # Copy snapshot contents back
        snap_fb = snap_dir / "forecast_backbones"
        if snap_fb.exists():
            fb_root.mkdir(parents=True, exist_ok=True)
            for item in snap_fb.iterdir():
                dst = fb_root / item.name
                if item.is_dir():
                    shutil.copytree(item, dst)
                elif item.is_file():
                    shutil.copy2(item, dst)

        self.current_exp_id = target_exp_id
        self.l1_retries_used = 0
        return True, f"Workspace rolled back to {target_exp_id}."
