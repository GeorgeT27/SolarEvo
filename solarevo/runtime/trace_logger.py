"""Append-only trace.jsonl writer (one episode per line)."""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, Sequence, Union

from .messages import drop_nulls

_MIN_SECRET_CHARS = 8  # a local server's dummy key such as "EMPTY" is not a secret, only a common word


def mask_secrets(text: str, secrets: Iterable[str]) -> str:
    for secret in secrets:
        if len(secret) >= _MIN_SECRET_CHARS:
            for form in (secret, json.dumps(secret)[1:-1], json.dumps(secret, ensure_ascii=False)[1:-1]):
                text = text.replace(form, "[REDACTED]")
    return text


class TraceLogger:
    """Writes episode records. Threads and processes on one machine may share a file.

    ``secrets`` (API keys) are replaced wherever they occur in a record.
    """

    def __init__(self, path: Union[str, Path], *, secrets: Sequence[str] = ()) -> None:
        self.path = Path(path)
        self._secrets = tuple(secrets)

    def write(self, record: Dict[str, Any]) -> None:
        line = mask_secrets(json.dumps(drop_nulls(record), ensure_ascii=False), self._secrets)
        data = (line + "\n").encode("utf-8")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("ab+") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)  # until the file is closed, which also flushes it
            if handle.seek(0, os.SEEK_END):
                handle.seek(-1, os.SEEK_END)
                if handle.read(1) != b"\n":  # a writer was killed halfway; do not join its line
                    data = b"\n" + data
            handle.write(data)
