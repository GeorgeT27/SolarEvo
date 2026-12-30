"""Build offline, versioned SolarEvo knowledge bases."""

import os
import sys
from pathlib import Path

__version__ = "0.2.0"
ROOT = Path(__file__).resolve().parents[2]


def configure_upstream() -> None:
    """Prefer the sibling checkout. An installed solar package is also supported."""
    existing = os.environ.get("SOLAREVO_ROOT")
    candidate = Path(existing).expanduser().resolve() if existing else ROOT.parent / "SolarEvo"
    if (candidate / "solarevo" / "paper_rag" / "store.py").is_file():
        if existing:
            # Keep child tools on the same checkout even when their cwd changes.
            os.environ["SOLAREVO_ROOT"] = str(candidate)
        if str(candidate) in sys.path:
            sys.path.remove(str(candidate))
        sys.path.insert(0, str(candidate))
    elif existing:
        raise ImportError(f"无效的 SOLAREVO_ROOT，请指向 SolarEvo 仓库根目录 {candidate}")


configure_upstream()
