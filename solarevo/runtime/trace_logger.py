"""Append-only trace.jsonl writer (one episode per line)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Union

from .messages import drop_nulls


class TraceLogger:
    """Writes episode records. Use one file per worker process when collecting in parallel."""

    def __init__(self, path: Union[str, Path]) -> None:
        self.path = Path(path)

    def write(self, record: Dict[str, Any]) -> None:
        line = json.dumps(drop_nulls(record), ensure_ascii=False)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
