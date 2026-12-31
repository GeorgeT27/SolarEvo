"""Sandbox ToolContext: path whitelist, lineage snapshots, and budget tracking."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import os
import shutil
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

from .experience import ExperienceStore
from .protocol import TrajectoryBudget
from .train_log import LOG_FILE, STATE_FILE, portable


class SnapshotIntegrityError(RuntimeError):
    """A snapshot is no longer what was stored: only code that ran in a check or a training can have changed it.

    Not a ValueError, which would be reported to the model as a mistake in its arguments: the episode has to end.
    """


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

    # What the runs of this version left behind, for the tools that inspect it. The paths are never shown to the model.
    train_log_path: Optional[str] = None
    trainer_state_path: Optional[str] = None
    arch_summary: Optional[Dict[str, Any]] = None  # recorded by the L1 child process; {} if it could not be

    def telemetry(self) -> Dict[str, Any]:
        """The record of how this version was made and scored, for the trace. Has no null values."""
        names = ("trial_kind", *SCORE_FIELDS, *HPO_FIELDS)
        return {name: value for name in names if (value := getattr(self, name)) is not None}


SCORE_FIELDS = ("seed_scores", "seed_mean", "seed_std", "confirmed_multi_seed")
HPO_FIELDS = ("hpo_trials_used", "hpo_best_params")


CONFIG_FILE = "config/configs.yaml"
CORE_FILES = ("transformer_models.py", CONFIG_FILE)
MAX_LISTED_BYTES = 1_000_000  # no source file is larger; reading one would only cost memory


class HpoSpaceError(ValueError):
    """The requested search space is not allowed; nothing was trained."""


class HpoTuner(Protocol):
    """A bounded hyperparameter search around one version of the model (``verifiers.l2_hpo_runner``)."""

    def plan(self, workspace_root: Path, node: ExperimentNode, space: Mapping[str, Any]) -> Any:
        """Check ``space`` for ``node``, the version in the workspace; raises HpoSpaceError."""

    def run(self, workspace_root: Path, node: ExperimentNode, plan: Any) -> Tuple[bool, Dict[str, Any]]:
        """Search and leave the winner's config in the workspace. ``node`` is the new experiment; the result is
        that of an L2VerifierFn plus HPO_FIELDS and ``hpo_trials``."""


class PaperSource(Protocol):
    """A library of papers to search (``paper_rag.pasa.PaperLibrary``)."""

    def search(self, query: str, top_k: int) -> List[Dict[str, Any]]: ...

    def detail(self, paper_id: str) -> Optional[Dict[str, Any]]: ...


# Callable signatures for pluggable L1 / L2 / L3 verifiers
L1VerifierFn = Callable[[Path, ExperimentNode], Tuple[bool, Dict[str, Any]]]
L2VerifierFn = Callable[[Path, ExperimentNode], Tuple[bool, Dict[str, Any]]]
L3VerifierFn = Callable[[Path, ExperimentNode], Tuple[bool, Dict[str, Any]]]

_INHERIT: Any = object()  # default of fork_to, because None means "without this verifier"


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

        # For the optional tools. The libraries are read-only and shared with forks; the insights belong to this branch.
        self.papers: Optional[PaperSource] = None
        self.experience: Optional[ExperienceStore] = None  # None: the built-in priors
        self.insights: List[Dict[str, Any]] = []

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
        # What each snapshot contained when it was stored. In memory, where code of the model cannot change it.
        self._snapshot_contents: Dict[str, Dict[str, str]] = {}
        self._snapshot_mutable_area("exp_0")

    def fork_to(
        self,
        new_workspace: Path | str,
        *,
        target_exp_id: Optional[str] = None,
        max_trials: Optional[int] = None,
        l1_verifier: Optional[L1VerifierFn] = _INHERIT,
        l2_verifier: Optional[L2VerifierFn] = _INHERIT,
        hpo_tuner: Optional[HpoTuner] = _INHERIT,
        snapshots_root: Optional[Path | str] = None,
    ) -> "ToolContext":
        """A context for a branch that starts at ``target_exp_id`` (default: the current version).

        The child has its own copies of the lineage, the diagnoses, the insights, the training logs and all snapshots, so
        it can roll back to any ancestor even after this workspace is gone. The model code in ``new_workspace`` (see
        ``WorkspaceManager.fork_workspace``) is set to the target. Counters start at 0; new experiments are
        numbered on from this context.

        Verifiers that are not given are shared with this context. One with an ``on_l2_complete`` callback must
        be replaced by one bound to the child, or it stores the child's diagnoses here; as the callback needs
        the child, it can also be assigned afterwards (``child.l2_verifier = ...``).

        Raises:
            ValueError: The target is unknown or its snapshot is lost, or the child would share a directory
                with this context. Nothing is written then.
            SnapshotIntegrityError: A snapshot was changed since it was stored. Nothing is written then.
        """
        target = self.current_exp_id if target_exp_id is None else target_exp_id
        if target not in self.lineage:
            raise ValueError(f"Unknown target_exp_id '{target}'. Available: {list(self.lineage)}")
        snapshots = {
            exp_id: Path(node.snapshot_dir) for exp_id, node in self.lineage.items() if node.snapshot_dir and Path(node.snapshot_dir).is_dir()
        }
        if target not in snapshots:
            raise ValueError(f"Snapshot missing for '{target}'.")
        workspace = Path(new_workspace).resolve()
        if not workspace.is_dir() or workspace == self.workspace_root:
            raise ValueError(f"new_workspace must be another existing directory: {workspace}")
        if snapshots_root is not None and Path(snapshots_root).resolve() == self.snapshots_root:
            raise ValueError(f"The child needs a snapshots_root of its own: {snapshots_root}")

        self.verify_snapshots()
        child = ToolContext(
            workspace,
            diagnoses=copy.deepcopy(self.diagnoses),
            max_trials=self.max_trials if max_trials is None else max_trials,
            max_l1_retries=self.max_l1_retries,
            significance_delta=self.significance_delta,
            read_allow_prefixes=self.read_allow_prefixes,
            write_allow_prefixes=self.write_allow_prefixes,
            model_dir=self._model_dir,
            allow_l3=self.allow_l3,
            l1_verifier=self.l1_verifier if l1_verifier is _INHERIT else l1_verifier,
            l2_verifier=self.l2_verifier if l2_verifier is _INHERIT else l2_verifier,
            l3_verifier=self.l3_verifier,
            snapshots_root=snapshots_root,
            allow_hpo=self.allow_hpo,
            hpo_tuner=self.hpo_tuner if hpo_tuner is _INHERIT else hpo_tuner,
            hpo_trial_cost=self.hpo_trial_cost,
        )
        child._exp_counter = self._exp_counter
        child.lineage = copy.deepcopy(self.lineage)
        shutil.rmtree(child.snapshots_root / "exp_0")  # the constructor took it from the code found in the workspace
        for exp_id, node in child.lineage.items():
            node.snapshot_dir = None
            if exp_id in snapshots:
                node.snapshot_dir = str(shutil.copytree(snapshots[exp_id], child.snapshots_root / exp_id, ignore=_links))
                child._snapshot_contents[exp_id] = dict(self._snapshot_contents[exp_id])
            child._keep_run_files(node)
        child.papers, child.experience = self.papers, self.experience
        child.insights = copy.deepcopy(self.insights)
        child._write_insights()
        restored, message = child.restore_snapshot(target)
        if not restored:
            raise RuntimeError(message)
        return child

    def _keep_run_files(self, node: ExperimentNode) -> None:
        """Copy what the log tools read of the node's log and trainer state to this context."""
        files = portable(node.train_log_path, node.trainer_state_path)
        node.train_log_path = node.trainer_state_path = None
        self.store_run_files(node.exp_id, files)

    def store_run_files(self, exp_id: str, files: Mapping[str, str]) -> None:
        """Give a version a log and a trainer state, by file name, that were kept elsewhere."""
        directory, node = self.snapshots_root / "logs" / exp_id, self.lineage[exp_id]
        for name, attribute in ((LOG_FILE, "train_log_path"), (STATE_FILE, "trainer_state_path")):
            if name in files:
                directory.mkdir(parents=True, exist_ok=True)
                (directory / name).write_text(files[name], encoding="utf-8")
                setattr(node, attribute, str(directory / name))

    def add_insight(self, lesson: str, tags: Sequence[str] = ()) -> Dict[str, Any]:
        """Note a lesson for the rest of this branch. Forks start with a copy of the list."""
        entry = {"id": f"insight_{len(self.insights) + 1}", "lesson": lesson, "applicability": f"this branch, noted at {self.current_exp_id}",
                 "limitations": "the model's own note, not verified", "tags": list(tags), "exp_id": self.current_exp_id}
        self.insights.append(entry)
        self._write_insights()
        return entry

    def _write_insights(self) -> None:
        """A copy for people to read. The list in memory counts, because code of the model could change the file."""
        if self.insights:
            path = self.snapshots_root / "insights" / "insights.jsonl"
            with contextlib.suppress(OSError):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("".join(json.dumps(entry, ensure_ascii=False) + "\n" for entry in self.insights), encoding="utf-8")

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
                    if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_LISTED_BYTES:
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

        try:
            resolved = (self.workspace_root / cleaned).resolve()
        except RuntimeError:  # a link to itself, before Python 3.13
            return None, f"Path '{rel_path}' cannot be resolved."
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
        """Snapshot all files matching write_allow_prefixes for fast rollback.

        Links are left out: model code can plant them, and a copy of what they show would be readable as model code.
        """
        snap_dir = self.snapshots_root / exp_id
        if snap_dir.exists():
            shutil.rmtree(snap_dir)
        snap_dir.mkdir(parents=True, exist_ok=True)

        fb_root = self.workspace_root / "forecast_backbones"
        if fb_root.exists():
            for item in fb_root.iterdir():
                rel = f"forecast_backbones/{item.name}"
                if any(rel.startswith(p.rstrip("/")) for p in self.write_allow_prefixes):
                    _copy_files(item, snap_dir / rel)

        self._snapshot_contents[exp_id] = _contents(snap_dir)
        if exp_id in self.lineage:
            self.lineage[exp_id].snapshot_dir = str(snap_dir)
        return str(snap_dir)

    def verify_snapshots(self, exp_id: Optional[str] = None) -> None:
        """Raise SnapshotIntegrityError if a snapshot, or that of ``exp_id``, is not what was stored.

        One that is gone as a whole is no error here: it cannot be mistaken for anything, and a restore refuses it.
        """
        for name in self.lineage if exp_id is None else (exp_id,):
            directory = self.lineage[name].snapshot_dir
            if not directory or not Path(directory).exists():
                continue
            stored, found = self._snapshot_contents[name], _contents(Path(directory))
            if changed := sorted(path for path in stored.keys() | found.keys() if stored.get(path) != found.get(path)):
                raise SnapshotIntegrityError(
                    f"The snapshot of {name} was changed after it was stored ({len(changed)} entries, first {changed[0]!r}). It is not used.")

    def snapshot_files(self, exp_id: str) -> Optional[Dict[str, Tuple[str, Path]]]:
        """SHA-256 and place of each file of a snapshot by relative path; None if the snapshot is gone.

        Raises SnapshotIntegrityError if it is not what was stored.
        """
        directory = self.lineage[exp_id].snapshot_dir
        if not directory or not Path(directory).is_dir():
            return None
        self.verify_snapshots(exp_id)
        return {path: (kind, Path(directory, path)) for path, kind in self._snapshot_contents[exp_id].items() if len(kind) == 64}

    def restore_snapshot(self, target_exp_id: str) -> Tuple[bool, str]:
        """Restore mutable area to a historical experiment snapshot.

        Raises SnapshotIntegrityError, before anything is changed, if the snapshot is not what was stored.
        """
        if target_exp_id not in self.lineage:
            return False, f"Unknown target_exp_id '{target_exp_id}'. Available: {list(self.lineage.keys())}"
        snap_path_str = self.lineage[target_exp_id].snapshot_dir
        if not snap_path_str or not Path(snap_path_str).exists():
            return False, f"Snapshot missing for '{target_exp_id}'."

        self.verify_snapshots(target_exp_id)
        snap_dir = Path(snap_path_str)
        # Clear current mutable exp_* directories under forecast_backbones
        fb_root = self.workspace_root / "forecast_backbones"
        if fb_root.exists():
            for item in list(fb_root.iterdir()):
                rel = f"forecast_backbones/{item.name}"
                if any(rel.startswith(p.rstrip("/")) for p in self.write_allow_prefixes):
                    _remove(item)

        # Copy snapshot contents back
        snap_fb = snap_dir / "forecast_backbones"
        if snap_fb.exists():
            fb_root.mkdir(parents=True, exist_ok=True)
            for item in snap_fb.iterdir():
                _copy_files(item, fb_root / item.name)

        self.current_exp_id = target_exp_id
        self.l1_retries_used = 0
        return True, f"Workspace rolled back to {target_exp_id}."


def _links(directory: str, names: List[str]) -> List[str]:
    """For ``copytree(ignore=...)``. Snapshots have none, unless model code put one there."""
    return [name for name in names if os.path.islink(os.path.join(directory, name))]


def _contents(root: Path) -> Dict[str, str]:
    """SHA-256 of each file below ``root``, and the kind of everything else, by relative path. Follows no link."""
    found = {}
    for directory, names, files in os.walk(root):
        for name in (*names, *files):
            path = Path(directory, name)
            mode = path.lstat().st_mode
            if stat.S_ISREG(mode):
                try:
                    kind = hashlib.sha256(path.read_bytes()).hexdigest()
                except OSError:
                    kind = "unreadable"
            else:
                kind = "directory" if stat.S_ISDIR(mode) else "link or special file"
            found[path.relative_to(root).as_posix()] = kind
    return found


def _copy_files(source: Path, target: Path) -> None:
    """Copy a file, or a directory without links, pipes and the like."""
    if not _is_plain(source):
        return
    _make_accessible(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        shutil.copytree(source, target, ignore=lambda directory, names: [name for name in names if not _is_plain(Path(directory, name))])
    else:
        shutil.copy2(source, target)


def _remove(path: Path) -> None:
    """Delete a file or directory; a link is deleted itself, not what it shows."""
    if path.is_symlink() or not path.is_dir():
        path.unlink()
        return
    _make_accessible(path)
    shutil.rmtree(path)


def _is_plain(path: Path) -> bool:
    mode = path.lstat().st_mode
    return stat.S_ISREG(mode) or stat.S_ISDIR(mode)


def _make_accessible(root: Path) -> None:
    """Give the owner back the permissions that model code may have removed; without them, a rollback stops halfway."""
    def fix(path: Path) -> None:
        mode = path.lstat().st_mode
        needed = stat.S_IRWXU if stat.S_ISDIR(mode) else stat.S_IRUSR | stat.S_IWUSR
        if _is_plain(path) and mode & needed != needed:
            path.chmod(stat.S_IMODE(mode) | needed)

    fix(root)
    for directory, names, files in os.walk(root):  # top-down, so a directory is readable before it is entered
        for name in (*names, *files):
            fix(Path(directory, name))
