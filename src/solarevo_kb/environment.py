"""Report the actual upstream checkout and runtime used to build a release."""

from __future__ import annotations

import platform
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path

import solarevo
from solarevo.paper_rag.store import SCHEMA_VERSION

from . import __version__


def runtime() -> dict:
    upstream = Path(solarevo.__file__).resolve().parent.parent
    revision = dirty = None
    if (upstream / ".git").exists():

        def git(*args):
            return subprocess.check_output(["git", "-C", str(upstream), *args], text=True).strip()

        try:
            revision = git("rev-parse", "HEAD")
            dirty = bool(git("status", "--porcelain", "--", "solarevo", "tests"))
        except (OSError, subprocess.CalledProcessError):
            pass
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE VIRTUAL TABLE probe USING fts5(text)")
    return {
        "tool_version": __version__,
        "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version,
        "fts5": True,
        "schema_version": SCHEMA_VERSION,
        "solarevo_commit": revision,
        "upstream_dirty": dirty,
    }
