"""Portable outputs, published from a fresh sibling directory after validation."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dump(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")


def load(path: Path):
    return json.loads(path.read_text(encoding="utf8"))


def dump_rows(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")


def by_id(path: Path) -> dict[str, dict]:
    records = {}
    for i, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        key = row.get("paper_id") if isinstance(row, dict) else None
        if not isinstance(key, str) or not key or key in records:
            raise ValueError(f"{path}:{i} 缺少有效 ID 或重复 {key}")
        records[key] = row
    return records


def require(ok: object, message: str) -> None:
    if not ok:
        raise ValueError(message)


@contextmanager
def fresh_directory(destination: Path) -> Iterator[Path]:
    destination = destination.absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"输出已存在，请换一个新路径 {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".staging-", dir=destination.parent) as tmp:
        staging = Path(tmp) / "payload"
        staging.mkdir()
        yield staging
        require(not destination.exists() and not destination.is_symlink(), f"输出已被占用 {destination}")
        staging.rename(destination)
