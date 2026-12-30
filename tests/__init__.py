"""Allow python -m unittest discover from a checkout with a sibling SolarEvo."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import solarevo_kb  # noqa: E402, F401
