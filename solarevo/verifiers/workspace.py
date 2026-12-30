"""Per-episode isolated workspaces and the on-disk cache of exp_0 baseline results.

Workspace layout (``<runs_root>/<episode_id>/workspace``)::

    pipelines/ interfaces/ docs/ eval_shell/ train_shell/   real copies, frozen
    forecast_backbones/exp_<model>/                         mutable copy of forecast_backbones/<model>
    forecast_backbones/<model> -> exp_<model>               relative symlink

Frozen code is copied, not symlinked, because the target repo finds its root with
``Path(__file__).resolve()``: a symlinked ``pipelines/`` would silently train the unpatched source
model. ``ToolContext`` also rejects paths that resolve outside the workspace. The alias exists because
the frozen pipelines select a model by its name (``m6``), while tools may only write ``exp_*``.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import stat
import tempfile
import threading
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Set, Tuple, Union

PathLike = Union[str, Path]

DEFAULT_FROZEN_DIRS = ("pipelines", "interfaces", "docs", "eval_shell", "train_shell")
# Same names and order as pipelines/evaluation_metrics.py::METRICS in the target repo.
BASELINE_METRICS = ("ods_ultra_short", "ods_short", "nanwang_ultra_short", "nanwang_short")

_BACKBONES = "forecast_backbones"
_MUTABLE_PREFIX = f"{_BACKBONES}/exp_"
_EXCLUDED_NAMES = frozenset(
    {".git", "__pycache__", ".mypy_cache", ".ruff_cache", ".pytest_cache", ".ipynb_checkpoints", ".DS_Store"}
)
_BYTECODE_SUFFIXES = (".pyc", ".pyo")
# Extension modules and sourceless bytecode count as code: `x.so` is imported in preference to `x.py`.
_IMPORTABLE_SUFFIXES = (".py", ".so", ".pyd", ".pyc")
_FROZEN_SUFFIXES = _IMPORTABLE_SUFFIXES + (".yaml", ".yml")


class WorkspaceError(RuntimeError):
    """A workspace cannot be created, or is not owned by this manager."""


class FrozenIntegrityError(WorkspaceError):
    """Frozen code in a workspace no longer matches what was copied from the source repo."""

    def __init__(self, modified: List[str], added: List[str], deleted: List[str]) -> None:
        self.modified, self.added, self.deleted = modified, added, deleted
        parts = [
            f"{label}: {', '.join(paths[:10])}{' ...' if len(paths) > 10 else ''}"
            for label, paths in (("modified", modified), ("added", added), ("deleted", deleted))
            if paths
        ]
        super().__init__("Frozen workspace files were changed (" + "; ".join(parts) + ").")


@dataclass(frozen=True)
class _Record:
    """What the manager must remember to verify and delete one workspace safely."""

    identity: Tuple[int, int]
    manifest: Mapping[str, str]


class WorkspaceManager:
    """Creates, verifies and deletes isolated workspaces for one source repository.

    ``create`` / ``fork_workspace`` / ``cleanup`` / ``verify_frozen`` are thread-safe. ``session`` (or ``with manager as ws``)
    cleans up automatically. The manifests used by ``verify_frozen`` live only in this object's memory,
    so code running inside a workspace cannot rewrite them.

    Args:
        frozen_dirs: source-relative directories to copy. Add a sibling such as
            ``forecast_backbones/m8`` when the base model's configuration refers to it (m4 does).
        external_links: workspace-relative name -> existing path, for large data or weights only.
        keep_mutable: on cleanup, move ``exp_<model>`` to ``<episode>/artifacts/`` instead of deleting it.
    """

    def __init__(
        self,
        source_repo: PathLike,
        runs_root: PathLike,
        base_model: str = "m6",
        *,
        frozen_dirs: Sequence[str] = DEFAULT_FROZEN_DIRS,
        external_links: Optional[Mapping[str, PathLike]] = None,
        keep_mutable: bool = False,
    ) -> None:
        self.source_repo = Path(source_repo).resolve()
        self.runs_root = Path(runs_root).resolve()
        if _is_inside(self.runs_root, self.source_repo):
            raise ValueError(f"runs_root {self.runs_root} must be outside the source repo {self.source_repo}.")
        if not re.fullmatch(r"[A-Za-z0-9_]+", base_model) or base_model.startswith("exp_"):
            raise ValueError(f"base_model must be a plain directory name without an 'exp_' prefix: '{base_model}'.")

        self.base_model = base_model
        self.mutable_rel = f"{_MUTABLE_PREFIX}{base_model}"
        self.keep_mutable = keep_mutable
        self._alias_rel = f"{_BACKBONES}/{base_model}"
        self._frozen_dirs = tuple(_clean_relative(name) for name in frozen_dirs)
        self._links = {_clean_relative(name): Path(path).resolve() for name, path in (external_links or {}).items()}
        self._check_layout()

        self._records: Dict[Path, _Record] = {}
        self._lock = threading.Lock()
        self._entered = threading.local()

    def _check_layout(self) -> None:
        for rel in (*self._frozen_dirs, self._alias_rel):
            source = self.source_repo / rel
            if not source.is_dir() or not _is_inside(source.resolve(), self.source_repo):
                raise ValueError(f"'{rel}' is not a directory of the source repo {self.source_repo}.")
        for rel, target in self._links.items():
            if not target.exists():
                raise ValueError(f"External link '{rel}' points to a missing path: {target}.")
        # Snapshots copy exp_* with links followed, so nothing external or frozen may live there.
        placed = [*self._frozen_dirs, *self._links]
        if any(rel.startswith(_MUTABLE_PREFIX) for rel in placed):
            raise ValueError(f"Frozen directories and external links cannot be placed in '{_MUTABLE_PREFIX}*'.")
        placed.append(self._alias_rel)
        for index, first in enumerate(placed):
            for second in placed[index + 1 :]:
                if _is_inside(PurePosixPath(first), PurePosixPath(second)) or _is_inside(
                    PurePosixPath(second), PurePosixPath(first)
                ):
                    raise ValueError(f"Workspace entries overlap: '{first}' and '{second}'.")

    # -- lifecycle ---------------------------------------------------------------------------------

    def create(self, episode_id: Optional[str] = None) -> Path:
        """Build a workspace and return its root. An existing episode directory is never reused."""
        return self._create(episode_id, self._build)

    def fork_workspace(
        self, source_workspace: PathLike, episode_id: Optional[str] = None, *, snapshot_dir: Optional[PathLike] = None
    ) -> Path:
        """Build an independent workspace from one of this manager's, for a branch of its episode.

        The model code is that of ``snapshot_dir`` (``ExperimentNode.snapshot_dir``) if given, else the current
        one. Links that leave the workspace are dropped from the current code, as in ``create``; a snapshot
        never contains any, so one that does is refused.

        Raises:
            FrozenIntegrityError: The frozen code of ``source_workspace`` was changed; nothing is created.
            WorkspaceError: Not a workspace of this manager, or no usable model code.
        """
        source, record = self._lookup(source_workspace)
        self.verify_frozen(source)
        boundary = source if snapshot_dir is None else Path(snapshot_dir).resolve()
        mutable = boundary / self.mutable_rel
        if not mutable.is_dir() or mutable.resolve() != mutable:
            raise WorkspaceError(f"No model code to fork: {mutable} is not a real directory.")
        if snapshot_dir is not None:
            for path in mutable.rglob("*"):
                if path.is_symlink() and not _is_inside(Path(os.path.realpath(path)), mutable):
                    raise WorkspaceError(f"Refusing the snapshot: {path} is a link out of it.")

        def build(root: Path) -> None:
            self._build(root, frozen_from=source, mutable_from=mutable, mutable_boundary=boundary)

        return self._create(episode_id, build, expected=record.manifest)

    def _create(
        self, episode_id: Optional[str], build: Callable[[Path], None], expected: Optional[Mapping[str, str]] = None
    ) -> Path:
        if episode_id is None:
            episode_id = f"ep_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}"
        elif not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", episode_id):
            raise ValueError(f"Invalid episode_id '{episode_id}': use letters, digits, '.', '_' and '-'.")

        self.runs_root.mkdir(parents=True, exist_ok=True)
        episode_dir = self.runs_root / episode_id
        try:
            episode_dir.mkdir()  # Atomic claim, also between processes.
        except FileExistsError:
            raise WorkspaceError(f"Episode directory already exists: {episode_dir}") from None

        workspace = episode_dir / "workspace"
        # Build under another name, so that `workspace` is complete whenever it exists, even after SIGKILL.
        partial = episode_dir / ".workspace.partial"
        try:
            build(partial)
            manifest = self._scan_frozen(partial)
            if expected is not None:  # the source may have changed while it was copied
                _compare_frozen(expected, manifest)
            partial.rename(workspace)
            record = _Record(_identity(workspace), manifest)
        except BaseException:
            _remove_tree(episode_dir)
            raise
        with self._lock:
            self._records[workspace] = record
        return workspace

    def _build(
        self,
        root: Path,
        *,
        frozen_from: Optional[Path] = None,
        mutable_from: Optional[Path] = None,
        mutable_boundary: Optional[Path] = None,
    ) -> None:
        """Copy from the source repo, or for a fork from another workspace and maybe a snapshot."""
        frozen_from = frozen_from or self.source_repo
        root.mkdir()
        for rel in self._frozen_dirs:
            _copy_tree(frozen_from / rel, root / rel, frozen_from)
        _copy_tree(mutable_from or self.source_repo / self._alias_rel, root / self.mutable_rel, mutable_boundary or self.source_repo)
        (root / self._alias_rel).symlink_to(PurePosixPath(self.mutable_rel).name, target_is_directory=True)
        for rel, target in self._links.items():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).symlink_to(target, target_is_directory=target.is_dir())

    @staticmethod
    def snapshots_root(workspace_root: PathLike) -> Path:
        """Where the ``ToolContext`` of a workspace should keep its snapshots: beside the workspace, not in it.

        ``cleanup`` deletes the directory with the workspace.
        """
        return Path(workspace_root).resolve().parent / "snapshots"

    def cleanup(self, workspace_root: PathLike) -> Optional[Path]:
        """Delete one workspace and its ``snapshots_root``; return the kept artifact directory, if any.

        Links are removed, never followed. Only a directory that this manager created, and that is still
        the same inode, is deleted. Other files in the episode directory (traces, L2 output) stay.
        """
        workspace, record = self._lookup(workspace_root)
        episode_dir = workspace.parent
        artifact: Optional[Path] = None
        if os.path.lexists(workspace):
            if _identity(workspace) != record.identity:
                raise WorkspaceError(f"Refusing to delete {workspace}: it was replaced after creation.")
            mutable = workspace / self.mutable_rel
            if self.keep_mutable and mutable.is_dir() and not mutable.is_symlink():
                artifact = episode_dir / "artifacts" / mutable.name
                artifact.parent.mkdir(exist_ok=True)
                mutable.rename(artifact)
            _remove_tree(workspace)
        snapshots = self.snapshots_root(workspace)
        if snapshots.is_symlink():
            snapshots.unlink()
        elif snapshots.is_dir():
            _remove_tree(snapshots)
        with self._lock:
            self._records.pop(workspace, None)
        if episode_dir.is_dir() and not any(episode_dir.iterdir()):
            episode_dir.rmdir()
        return artifact

    @contextmanager
    def session(self, episode_id: Optional[str] = None) -> Iterator[Path]:
        """Yield a new workspace and clean it up on exit, also after an exception."""
        workspace = self.create(episode_id)
        try:
            yield workspace
        finally:
            with self._lock:
                active = workspace in self._records
            if active:  # The caller may already have cleaned it up.
                self.cleanup(workspace)

    def __enter__(self) -> Path:
        session = self.session()
        workspace = session.__enter__()
        if not hasattr(self._entered, "stack"):
            self._entered.stack = []
        self._entered.stack.append(session)
        return workspace

    def __exit__(self, *exc_info: Any) -> None:
        self._entered.stack.pop().__exit__(*exc_info)

    # -- integrity ---------------------------------------------------------------------------------

    def verify_frozen(self, workspace_root: PathLike) -> None:
        """Raise ``FrozenIntegrityError`` if frozen Python/YAML files or links changed since creation.

        Also reports modules added at the workspace root: it is ``sys.path[0]``, so ``torch.py`` there
        would shadow the real package. ``__pycache__`` is ignored; run the evaluator with a fresh
        ``PYTHONPYCACHEPREFIX`` if planted bytecode is a concern.
        """
        workspace, record = self._lookup(workspace_root)
        _compare_frozen(record.manifest, self._scan_frozen(workspace))

    def _scan_frozen(self, root: Path) -> Dict[str, str]:
        """Map each protected file to its digest and each link to its target."""
        frozen_tops = {PurePosixPath(rel).parts[0] for rel in self._frozen_dirs} | {_BACKBONES}
        found: Dict[str, str] = {}

        def visit(directory: Path, prefix: str) -> None:
            suffixes = _FROZEN_SUFFIXES if prefix else _IMPORTABLE_SUFFIXES
            with os.scandir(directory) as entries:
                for entry in entries:
                    rel = prefix + entry.name
                    if entry.name == "__pycache__" or rel.startswith(_MUTABLE_PREFIX):
                        continue
                    if entry.is_symlink():
                        found[rel] = f"link:{os.readlink(entry.path)}"
                    elif entry.is_dir():
                        if prefix or entry.name in frozen_tops:
                            visit(Path(entry.path), f"{rel}/")
                        elif os.path.lexists(os.path.join(entry.path, "__init__.py")):
                            found[f"{rel}/__init__.py"] = "package"
                    elif entry.name.endswith(suffixes):
                        found[rel] = _file_digest(Path(entry.path)) if entry.is_file() else "special"

        visit(root, "")
        return found

    def _lookup(self, workspace_root: PathLike) -> Tuple[Path, _Record]:
        workspace = Path(workspace_root).resolve()
        with self._lock:
            record = self._records.get(workspace)
        if record is None:
            raise WorkspaceError(f"{workspace_root} is not an active workspace of this manager.")
        return workspace, record


@dataclass(frozen=True)
class BaselineEntry:
    """Cached exp_0 result. A metric is None when upstream had too little valid data to score it."""

    fingerprint: str
    metrics: Dict[str, Optional[float]]
    diagnosis: Dict[str, Any]
    extras: Dict[str, Any] = field(default_factory=dict)  # other results of the same run, e.g. seed noise


class BaselineCache:
    """Fingerprint-keyed JSON cache of exp_0 metrics and diagnosis, safe across threads and processes."""

    _VERSION = 1

    def __init__(self, cache_dir: PathLike) -> None:
        self.cache_dir = Path(cache_dir).resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def fingerprint(
        self,
        *,
        station_id: str,
        split: Any,
        data_files: Mapping[str, Iterable[PathLike]],
        proxy_config: Mapping[str, Any],
        model_dir: PathLike,
        extra_code_dirs: Sequence[PathLike] = (),
        hash_data: bool = False,
    ) -> str:
        """Return a deterministic key for one baseline run.

        Args:
            split: JSON-serializable description of the data split.
            data_files: role (``train``, ``valid``) -> files or directories. Files are identified by path,
                size and mtime, or by content alone when ``hash_data`` is set (slower, relocatable).
            proxy_config: JSON-serializable L2 settings that influence the scores. Leave out per-run
                values such as the output directory, which would prevent every cache hit.
            extra_code_dirs: other code the scores depend on, such as the frozen ``pipelines``.
        """
        identity = {
            "version": self._VERSION,
            "station_id": station_id,
            "split": split,
            "data": {role: _data_identity(paths, hash_data) for role, paths in data_files.items()},
            "proxy_config": proxy_config,
            "model_code": _code_digest(Path(model_dir)),
            "extra_code": [_code_digest(Path(path)) for path in extra_code_dirs],
        }
        canonical = json.dumps(identity, sort_keys=True, allow_nan=False, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def get(self, fingerprint: str) -> Optional[BaselineEntry]:
        """Return the entry, or None if it is absent or unreadable as a valid entry."""
        path = self._path(fingerprint)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError, RecursionError):  # ValueError covers bad JSON and bad UTF-8.
            return None
        if (
            not isinstance(payload, dict)
            or payload.get("version") != self._VERSION
            or payload.get("fingerprint") != fingerprint
            or not isinstance(payload.get("diagnosis"), dict)
        ):
            return None
        try:
            metrics = _checked_metrics(payload.get("metrics"))
        except (TypeError, ValueError):
            return None
        extras = payload.get("extras")
        return BaselineEntry(fingerprint, metrics, payload["diagnosis"], extras if isinstance(extras, dict) else {})

    def put(
        self,
        fingerprint: str,
        metrics: Mapping[str, Optional[float]],
        diagnosis: Mapping[str, Any],
        extras: Optional[Mapping[str, Any]] = None,
    ) -> BaselineEntry:
        """Atomically write one entry. All four boards must be present; use None for "no score"."""
        path = self._path(fingerprint)
        payload = {
            "version": self._VERSION,
            "fingerprint": fingerprint,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "metrics": _checked_metrics(metrics),
            "diagnosis": dict(diagnosis),
            "extras": dict(extras or {}),
        }
        text = json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2)
        # Same directory as the target: os.replace is atomic only within one filesystem.
        descriptor, temp_name = tempfile.mkstemp(prefix=f".{fingerprint}.", suffix=".tmp", dir=self.cache_dir)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_name, path)
        except BaseException:
            Path(temp_name).unlink(missing_ok=True)
            raise
        # Return what a later get() returns (for example tuples become lists).
        stored = json.loads(text)
        return BaselineEntry(fingerprint, payload["metrics"], stored["diagnosis"], stored["extras"])

    def get_or_compute(
        self, fingerprint: str, compute: Callable[[], Tuple[Mapping[str, Any], ...]]
    ) -> BaselineEntry:
        """Return the cached entry, or run ``compute() -> (metrics, diagnosis[, extras])`` once and cache it.

        Concurrent callers with the same fingerprint wait for the running computation, so ``compute``
        needs its own timeout. If it raises, nothing is cached and the next waiter tries again.
        """
        entry = self.get(fingerprint)
        if entry is not None:
            return entry
        with self._locked(fingerprint):
            entry = self.get(fingerprint)
            return entry if entry is not None else self.put(fingerprint, *compute())

    @contextmanager
    def _locked(self, fingerprint: str) -> Iterator[None]:
        # The lock file stays: deleting it would let a waiter and a newcomer lock different inodes.
        with open(self._path(fingerprint).with_suffix(".lock"), "a", encoding="utf-8") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                # Closing alone would not release it if compute() forked a child that is still alive.
                fcntl.flock(handle, fcntl.LOCK_UN)

    def _path(self, fingerprint: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{64}", fingerprint):
            raise ValueError(f"Not a fingerprint: '{fingerprint}'.")
        return self.cache_dir / f"{fingerprint}.json"


# -- helpers ---------------------------------------------------------------------------------------


def _is_inside(path: PurePosixPath, parent: PurePosixPath) -> bool:
    return path == parent or parent in path.parents


def _compare_frozen(expected: Mapping[str, str], current: Mapping[str, str]) -> None:
    modified = sorted(rel for rel in expected.keys() & current.keys() if expected[rel] != current[rel])
    added = sorted(current.keys() - expected.keys())
    deleted = sorted(expected.keys() - current.keys())
    if modified or added or deleted:
        raise FrozenIntegrityError(modified, added, deleted)


def _clean_relative(name: str) -> str:
    path = PurePosixPath(name)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError(f"Expected a relative path without '..': '{name}'.")
    return path.as_posix()


def _identity(path: Path) -> Tuple[int, int]:
    info = path.lstat()
    return info.st_dev, info.st_ino


def _is_excluded(name: str) -> bool:
    return name in _EXCLUDED_NAMES or name.endswith(_BYTECODE_SUFFIXES)


def _copy_tree(source: Path, target: Path, boundary: Path, ancestors: Tuple[Path, ...] = ()) -> None:
    """Copy a directory without caches, special files, or links that leave ``boundary``.

    Links that stay inside are replaced by what they point to, so the copy never refers to the source.
    """
    real = source.resolve()
    if real in ancestors:
        return  # A link back to a parent directory.
    target.mkdir(parents=True)
    for item in sorted(source.iterdir()):
        if _is_excluded(item.name) or (item.is_symlink() and not _is_copyable_link(item, boundary, (*ancestors, real))):
            continue
        copy = target / item.name
        if item.is_dir():
            _copy_tree(item, copy, boundary, (*ancestors, real))
        elif item.is_file():
            shutil.copy2(item, copy)
            copy.chmod(stat.S_IMODE(copy.stat().st_mode) | stat.S_IWUSR)  # The source may be read-only.


def _is_copyable_link(link: Path, boundary: Path, ancestors: Tuple[Path, ...]) -> bool:
    try:
        real = link.resolve(strict=True)
    except (OSError, RuntimeError):  # Broken or circular.
        return False
    if real in ancestors or not _is_inside(real, boundary):
        return False
    return not any(_is_excluded(part) for part in real.relative_to(boundary).parts)


def _remove_tree(root: Path) -> None:
    """Delete a real directory; links inside it are unlinked, not followed."""
    for directory, dirnames, _ in os.walk(root):
        for path in (directory, *(os.path.join(directory, name) for name in dirnames)):
            info = os.lstat(path)
            # Model code may leave read-only directories, which rmtree cannot empty.
            if stat.S_ISDIR(info.st_mode) and info.st_mode & stat.S_IRWXU != stat.S_IRWXU:
                os.chmod(path, stat.S_IMODE(info.st_mode) | stat.S_IRWXU)
    shutil.rmtree(root)


def _file_digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _code_digest(root: Path) -> str:
    """Hash relative paths and contents, so a copy of the same code elsewhere has the same digest."""
    if not root.is_dir():
        raise FileNotFoundError(f"Code directory not found: {root}")
    files = {path.relative_to(root).as_posix(): _file_digest(path) for path in _iter_files(root)}
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode("utf-8")).hexdigest()


def _iter_files(root: Path) -> Iterator[Path]:
    for directory, dirnames, filenames in os.walk(root):
        dirnames[:] = [name for name in dirnames if not _is_excluded(name)]
        for name in filenames:
            path = Path(directory) / name
            if not _is_excluded(name) and path.is_file():
                yield path


def _data_identity(paths: Iterable[PathLike], hash_content: bool) -> List[Any]:
    if isinstance(paths, (str, Path)):
        raise TypeError("data_files values must be lists of paths, not a single path.")
    files: Set[Path] = set()
    for path in map(Path, paths):
        files.update(_iter_files(path) if path.is_dir() else [path])
    if hash_content:
        return sorted(_file_digest(path) for path in files)
    identities = []
    for path in files:
        info = path.stat()
        identities.append([str(path.resolve()), info.st_size, info.st_mtime_ns])
    return sorted(identities)


def _checked_metrics(metrics: Any) -> Dict[str, Optional[float]]:
    if not isinstance(metrics, Mapping):
        raise TypeError("metrics must be a mapping.")
    missing = [name for name in BASELINE_METRICS if name not in metrics]
    if missing:
        raise ValueError(f"metrics lack {missing}; use None for a board without a score.")
    checked: Dict[str, Optional[float]] = {}
    for name, value in metrics.items():
        if value is None:
            checked[name] = None
        elif isinstance(value, (str, bytes, bool)) or not math.isfinite(value):
            raise ValueError(f"metric '{name}' must be a finite number or None, got {value!r}.")
        else:
            checked[name] = float(value)
    return checked
