"""Sandbox ToolContext: path whitelist, lineage snapshots, and budget tracking."""

from __future__ import annotations

import os
import shutil
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Tuple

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

    trial_kind: str = "arch"  # "arch": a patch by the model; "hpo": the result of a hyperparameter search
    hpo_done: bool = False  # this version was tuned, or is the result of tuning
    gain_to_beat: Optional[float] = None  # set before an L2 run: a larger gain is worth confirming with more seeds
    seed_scores: Optional[Dict[str, float]] = None  # gain over exp_0 by training seed
    seed_mean: Optional[float] = None
    seed_std: Optional[float] = None
    confirmed_multi_seed: Optional[bool] = None  # None: confirmation is switched off
    hpo_trials_used: Optional[int] = None
    hpo_best_params: Optional[Dict[str, Any]] = None

    def telemetry(self) -> Dict[str, Any]:
        """The record of how this version was made and scored, for the trace. Has no null values."""
        names = ("trial_kind", *SCORE_FIELDS, *HPO_FIELDS)
        return {name: value for name in names if (value := getattr(self, name)) is not None}


SCORE_FIELDS = ("seed_scores", "seed_mean", "seed_std", "confirmed_multi_seed")
HPO_FIELDS = ("hpo_trials_used", "hpo_best_params")


CONFIG_FILE = "config/configs.yaml"
CORE_FILES = ("transformer_models.py", CONFIG_FILE)
_MAX_LISTED_BYTES = 1_000_000  # no source file is larger; reading one would only cost memory


class HpoSpaceError(ValueError):
    """The requested search space is not allowed; nothing was trained."""


class HpoTuner(Protocol):
    """A bounded hyperparameter search around one version of the model (``verifiers.l2_hpo_runner``)."""

    def plan(self, workspace_root: Path, node: ExperimentNode, space: Mapping[str, Any]) -> Any:
        """Check ``space`` for ``node``, the version in the workspace; raises HpoSpaceError."""

    def run(self, workspace_root: Path, node: ExperimentNode, plan: Any) -> Tuple[bool, Dict[str, Any]]:
        """Search and leave the winner's config in the workspace. ``node`` is the new experiment; the result is
        that of an L2VerifierFn plus HPO_FIELDS and ``hpo_trials``."""


# Callable signatures for pluggable L1 / L2 / L3 verifiers
L1VerifierFn = Callable[[Path, ExperimentNode], Tuple[bool, Dict[str, Any]]]
L2VerifierFn = Callable[[Path, ExperimentNode], Tuple[bool, Dict[str, Any]]]
L3VerifierFn = Callable[[Path, ExperimentNode], Tuple[bool, Dict[str, Any]]]


class ToolContext:
    """Holds isolated workspace state, frozen/mutable boundaries, and experiment lineage.

    Security & Anti-Reward-Hacking invariants:
    - Reads are restricted to `read_allow_prefixes` inside `workspace_root` (no `..` escape).
    - Writes are strictly restricted to `write_allow_prefixes`: `model_dir` if given, else `forecast_backbones/exp_`.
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
        write_allow_prefixes: Optional[Tuple[str, ...]] = None,
        model_dir: Optional[str] = None,  # the one mutable directory, e.g. "forecast_backbones/exp_m6"
        allow_l3: bool = False,
        l1_verifier: Optional[L1VerifierFn] = None,
        l2_verifier: Optional[L2VerifierFn] = None,
        l3_verifier: Optional[L3VerifierFn] = None,
        snapshots_root: Optional[Path | str] = None,
        allow_hpo: bool = True,
        hpo_tuner: Optional[HpoTuner] = None,
        hpo_trial_cost: int = 1,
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
        self._model_dir = model_dir.rstrip("/") + "/" if model_dir else None
        self.write_allow_prefixes = write_allow_prefixes or (self._model_dir or "forecast_backbones/exp_",)
        self.allow_l3 = allow_l3

        self.l1_verifier = l1_verifier
        self.l2_verifier = l2_verifier
        self.l3_verifier = l3_verifier
        self.allow_hpo = allow_hpo
        self.hpo_tuner = hpo_tuner
        self.hpo_trial_cost = hpo_trial_cost

        # Work actually done, for the reward's cost term.
        self.n_l2_runs = 0
        self.n_hpo_runs = 0
        self.hpo_trials_total = 0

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

    def is_effective(self, node: ExperimentNode) -> bool:
        """Whether the node's gain counts: beyond the noise and, where confirmation is on, confirmed."""
        return node.delta_gain is not None and node.delta_gain > self.significance_delta and node.confirmed_multi_seed is not False

    def best_exp_id(self, exclude: Optional[str] = None) -> str:
        """The effective experiment with the largest gain, or exp_0."""
        gains = {exp_id: node.delta_gain or 0.0 for exp_id, node in self.lineage.items() if exp_id != exclude and self.is_effective(node)}
        return max(gains, key=gains.__getitem__) if gains else "exp_0"

    def gain_to_beat(self, exp_id: str) -> float:
        """What ``exp_id`` has to exceed to replace the best of the other experiments: their gain plus the noise."""
        return (self.lineage[self.best_exp_id(exclude=exp_id)].delta_gain or 0.0) + self.significance_delta

    @property
    def model_dir(self) -> Optional[str]:
        """The directory of the model code, with a trailing slash; None if it is neither given nor unique."""
        if self._model_dir:
            return self._model_dir
        found = [path.name for path in (self.workspace_root / "forecast_backbones").glob("exp_*") if path.is_dir()]
        return f"forecast_backbones/{found[0]}/" if len(found) == 1 else None

    def list_files(self, directory: str) -> List[Tuple[str, int]]:
        """Code, YAML and, outside the model directory, Markdown files with their number of lines, as they are now.

        The model's entry file and its config come first, then the files nearest to the top; settings of other
        experiments (``config/experiments/``), which no L2 run reads, come last. Tests, caches and
        empty files are left out, and so are names that would not fit on one line of a prompt. Model code may
        have left links, huge or unreadable files; these are left out too, because this must never raise.
        """
        suffixes = (".py", ".yaml", ".yml") if directory == self.model_dir else (".py", ".yaml", ".yml", ".md")
        root = self.workspace_root / directory
        found = []
        for parent, names, files in os.walk(root):
            names[:] = [name for name in names if name not in ("tests", "__pycache__") and not name.startswith(".")]
            for name in files:
                path = Path(parent, name)
                rel = path.relative_to(root).as_posix()
                if path.suffix not in suffixes or not rel.isprintable():
                    continue
                try:
                    info = path.lstat()
                    if not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_LISTED_BYTES:
                        continue
                    lines = len(path.read_bytes().decode("utf-8", errors="replace").splitlines())
                except OSError:
                    continue
                if lines:
                    rank = CORE_FILES.index(rel) if rel in CORE_FILES else len(CORE_FILES) + rel.startswith("config/experiments/")
                    found.append((rank, rel.count("/"), path.relative_to(self.workspace_root).as_posix(), lines))
        return [(path, lines) for _, _, path, lines in sorted(found)]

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
