"""Run the isolated SolarEvo episode and SFT export tests against a local KB."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from solarevo_kb.smoke import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
