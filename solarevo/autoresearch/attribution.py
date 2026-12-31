"""Which defects of a forecast are worth fixing, from its diagnosis summary. Costs no trial.

Fixed thresholds on ratios do not work here: cloudy hours are always harder than clear ones, so the best
possible forecast has the *highest* ramp-to-clear ratio. Each symptom is therefore measured by its ceiling:
how far the daytime nRMSE would drop if this defect alone were corrected completely. Error that nothing
marks as correctable, such as single clouds a day ahead, is not a symptom.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, List, Mapping, Optional, Tuple

from solarevo.tools.protocol import Region

from .regions import SYMPTOM_REGIONS, Symptom

MIN_LAG_STEPS = 2


@dataclass(frozen=True)
class Finding:
    symptom: Symptom
    evidence: str
    ceiling_pct: Optional[float] = None  # None: known to exist, size unknown

    @property
    def regions(self) -> Tuple[Region, ...]:
        return SYMPTOM_REGIONS[self.symptom]


def attribute(
    summary: Mapping[str, Any], *, probe: Optional[Mapping[str, Any]] = None, min_ceiling_pct: float = 2.0
) -> List[Finding]:
    """Findings with the largest ceiling first; those of unknown size last. Missing values are skipped.

    Ceilings overlap (a bias at noon is also a daily residual), so they must not be added up.
    """
    regimes = _section(summary, "regime_breakdown")
    clear, ramp = _section(regimes, "clear_sky"), _section(regimes, "cloudy_ramp")
    total = _number(_section(regimes, "overall"), "nrmse_pct") ** 2
    findings: List[Finding] = []

    def add(symptom: Symptom, removable: float, evidence: str) -> None:
        """``removable`` is in the units of ``total``: squared percent of capacity."""
        if total > 0 and removable > 0:
            ceiling = 100 * (1 - math.sqrt(max(0.0, 1 - removable / total)))
            if ceiling >= min_ceiling_pct:
                findings.append(Finding(symptom, evidence, ceiling))

    def energy(regime: Mapping[str, Any]) -> float:
        return _number(regime, "ratio") * _number(regime, "nrmse_pct") ** 2

    present = [(name, regime) for name, regime in (("clear", clear), ("ramp", ramp)) if regime]
    add(Symptom.MEAN_BIAS, sum(_number(regime, "ratio") * _number(regime, "bias_pct") ** 2 for _, regime in present),
        "bias " + ", ".join(f"{name} {_number(regime, 'bias_pct'):+.1f}" for name, regime in present))
    for symptom, regime, name in ((Symptom.STEADY_SKY_LEVEL, clear, "steady-sky"), (Symptom.RAMP_AMPLITUDE, ramp, "ramp")):
        share = _number(regime, "rescale_share_pct")
        add(symptom, abs(share) / 100 * energy(regime), f"{name} curve too {'flat' if share > 0 else 'lively'}")

    lag = _number(ramp, "ramp_lag_steps")
    if abs(lag) >= MIN_LAG_STEPS:
        add(Symptom.RAMP_LATE, _number(ramp, "shift_share_pct") / 100 * energy(ramp),
            f"ramps forecast {abs(lag):.0f} steps {'late' if lag > 0 else 'early'}")

    # A model that sees the hint forecast can always do at least as well as the hint.
    skill = {name: _number(_section(summary, "prompt_baseline"), f"{name}_skill_pct") for name in ("clear_sky", "cloudy_ramp")}
    worse = sum(energy(regime) * (1 - (1 - skill[name] / 100) ** -2)
                for name, regime in (("clear_sky", clear), ("cloudy_ramp", ramp)) if skill[name] < 0)
    add(Symptom.WORSE_THAN_HINT, worse, "skill vs the input forecast: " + ", ".join(f"{k} {v:+.0f}%" for k, v in skill.items()))

    tail = _section(summary, "tail_and_physics")
    peak = _number(tail, "high_power_peak_bias_pct")
    add(Symptom.PEAK_BIAS, 0.1 * peak**2,  # the diagnosis measures it on the highest tenth of the daytime steps
        f"bias {peak:+.1f} at peak power, top 5% of errors hold {_number(tail, 'top_5pct_mse_share'):.0%} of the MSE")

    horizon = _section(summary, "horizon_decay")
    removable = _day_two_excess(_section(horizon, "nrmse_pct"))
    add(Symptom.DAY_TWO_DECAY, removable, f"day 2 worse than day 1, d2/ultra ratio {_number(horizon, 'd2_to_ultra_ratio'):.2f}")

    # Correlation r with the error one day earlier means that r^2 of it was predictable.
    acf = _number(_section(summary, "residual_dynamics"), "acf_lag96")
    add(Symptom.DAILY_RESIDUAL, max(0.0, acf) ** 2 * total, f"error repeats after one day, r={acf:.2f}")

    training = _section(summary, "training_dynamics")
    best, final = _number(training, "eval_loss_best"), _number(training, "train_loss_final") + _number(training, "overfit_gap")
    if training.get("trend") == "overfitting" and 0 < best < final:
        findings.append(Finding(Symptom.OVERFITTING, f"eval loss rose from {best:.3g} to {final:.3g}", 100 * (1 - best / final)))

    findings.sort(key=lambda finding: -(finding.ceiling_pct or 0))
    inputs = (probe or {}).get("inputs", [])
    idle = [item["name"] for item in inputs if item["status"] in ("unused", "not_read")]
    # If no input matters, "unused" says nothing about a single one; see undertrained_note.
    if idle and any(item["status"] == "used" for item in inputs):
        findings.append(Finding(Symptom.UNUSED_INPUT, "exp_0 does not use, given its other inputs: " + ", ".join(idle)))
    return findings


def undertrained_note(probe: Optional[Mapping[str, Any]]) -> str:
    """A caution for the prompt if the probe found that exp_0 uses none of its inputs, else ""."""
    inputs = (probe or {}).get("inputs", [])
    if not inputs or any(item["status"] not in ("unused", "not_read") for item in inputs):
        return ""
    return ("Caution: the probe found that exp_0 uses none of its inputs. It is probably undertrained (too few steps or too low a "
            "learning rate), so the error attribution may reflect that rather than the architecture.")


def render_findings(exp_id: str, findings: List[Finding], limit: int = 3, *, regions: bool = True) -> str:
    """Short text for the prompt, "" without findings. The unused inputs are never cut off. ``regions`` adds where a fix usually sits."""
    if not findings:
        return ""
    sized = [finding for finding in findings if finding.ceiling_pct is not None][:limit]
    shown = sized + [finding for finding in findings if finding.ceiling_pct is None][: max(1, limit - len(sized))]
    lines = [f"Error attribution of {exp_id} (up to: nRMSE reduction if fully fixed; overlapping):"]
    for finding in shown:
        size = "" if finding.ceiling_pct is None else f" up to {finding.ceiling_pct:.0f}%"
        prior = f" -> {'/'.join(region.value for region in finding.regions)}" if regions else ""
        lines.append(f"- {finding.symptom.value}{size}: {finding.evidence}{prior}")
    return "\n".join(lines)


def _day_two_excess(by_horizon: Mapping[str, Any]) -> float:
    """MSE that day 2 has beyond day 1.

    Not compared with the first hours: those profit from persistence, which no model has a day ahead.
    """
    ranges = {match[1]: (int(match[3]) - int(match[2]) + 1, float(value)) for name, value in by_horizon.items()
              if (match := re.fullmatch(r"(\w+?)_(\d+)_(\d+)", name)) and isinstance(value, (int, float))}
    if "d1" not in ranges or "d2" not in ranges:
        return 0.0
    steps, day_two = ranges["d2"]
    return steps / sum(count for count, _ in ranges.values()) * max(0.0, day_two**2 - ranges["d1"][1] ** 2)


def _section(source: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = source.get(name)
    return value if isinstance(value, Mapping) else {}


def _number(source: Mapping[str, Any], name: str) -> float:
    value = source.get(name)
    return float(value) if isinstance(value, (int, float)) else 0.0
