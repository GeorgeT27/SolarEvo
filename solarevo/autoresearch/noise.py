"""How much scores move when only the random seed changes."""

from __future__ import annotations

import math
import statistics
from typing import Any, List, Mapping, Optional, Sequence, Tuple

from solarevo.verifiers.l2_proxy_runner import L2ProxyConfig, Metrics, compute_gain

from .roi_ledger import Noise


def estimate_noise(runs: Sequence[Tuple[Metrics, Mapping[str, Any]]], config: L2ProxyConfig) -> Noise:
    """Noise from (metrics, diagnosis summary) of the same model trained with different seeds.

    A changed model draws new random numbers even under the same seed, so a gain is the difference of two
    independent runs: its standard deviation is sqrt(2) times that of one run. With three seeds this is a
    rough figure, good enough to tell a dead zone of 0.2 % from one of 1 %.
    """
    floor = Noise()
    if len(runs) < 2:
        return floor
    first = runs[0][0]
    gains = [compute_gain(metrics, first, config)["delta_gain"] for metrics, _ in runs]
    return Noise(
        gain=_spread(gains, floor.gain),
        clear_sky=_spread([_regime(summary, "clear_sky") for _, summary in runs], floor.clear_sky),
        cloudy_ramp=_spread([_regime(summary, "cloudy_ramp") for _, summary in runs], floor.cloudy_ramp),
    )


def _spread(values: List[Optional[float]], floor: float) -> float:
    known = [value for value in values if value is not None]
    return max(floor, math.sqrt(2) * statistics.stdev(known)) if len(known) > 1 else floor


def _regime(summary: Mapping[str, Any], name: str) -> Optional[float]:
    return summary.get("regime_breakdown", {}).get(name, {}).get("nrmse_pct")
