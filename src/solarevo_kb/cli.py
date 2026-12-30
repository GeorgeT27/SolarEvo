"""SolarEvo 离线知识库工具。discover 与 collect 仅在显式指定 --online 时联网。"""

from __future__ import annotations

import argparse
import json
import sqlite3
import subprocess
import sys
from zipfile import BadZipFile

from . import __version__


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    try:
        from . import builder, discovery, enrich, ingest, provenance, release, snippets, vectors
        from .environment import runtime

        doctor = commands.add_parser("doctor", help="查看上游版本和 SQLite FTS5 支持")
        doctor.set_defaults(handler=lambda _: print(json.dumps(runtime(), indent=2)))
        for module in (discovery, ingest, enrich, snippets, provenance, vectors, builder, release):
            module.register(commands)
        args = parser.parse_args(argv)
        return args.handler(args) or 0
    except ImportError as exc:
        print(f"依赖加载失败，请检查 Python 环境及 SOLAREVO_ROOT。{exc}", file=sys.stderr)
    except (
        ValueError,
        OSError,
        KeyError,
        sqlite3.Error,
        RuntimeError,
        subprocess.CalledProcessError,
        BadZipFile,
    ) as exc:
        print(f"执行失败，{exc}", file=sys.stderr)
    return 1
