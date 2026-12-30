"""Run directly from a checkout without installing SolarEvo-KB."""

import sys
from pathlib import Path

if sys.version_info < (3, 11):
    raise SystemExit("请使用 Python 3.11+，例如 .venv/bin/python scripts/kb.py --help")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from solarevo_kb.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
