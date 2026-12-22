"""From a symptom of the forecast to the words a paper about its fix would use.

The diagnosis speaks of a late ramp; papers speak of exogenous variables and cross attention. The rule
table bridges that gap at no cost. Each symptom has a few clusters of terms, each cluster one query, so that
different families of methods compete in the fusion instead of the most frequent words winning. Its own
name is always added: tagged papers match it in the ``tags`` column.

An optional ``QueryRewriter`` (an LLM, for example) can add queries of its own for the situation at hand.
"""

from __future__ import annotations

import logging
from typing import Any, List, Mapping, Optional, Protocol, Sequence, Tuple

from solarevo.autoresearch.regions import Symptom

logger = logging.getLogger(__name__)

Query = Tuple[str, ...]  # terms, any of which may match; a term of several words is a phrase

SYMPTOM_QUERIES: Mapping[Symptom, Tuple[Query, ...]] = {
    Symptom.MEAN_BIAS: (
        ("bias correction", "calibration", "systematic error", "offset", "偏差", "校准"),
        ("asymmetric loss", "quantile regression", "pinball loss", "loss weighting"),
        ("instance normalization", "distribution shift", "denormalization", "level shift"),
    ),
    Symptom.STEADY_SKY_LEVEL: (
        ("clear sky model", "clear-sky index", "normalized irradiance", "capacity normalization", "晴空", "归一化"),
        ("reversible instance normalization", "non-stationary", "series stationarization", "revin"),
        ("physics informed", "solar geometry", "solar zenith angle", "extraterrestrial irradiance"),
    ),
    Symptom.RAMP_AMPLITUDE: (
        ("ramp event", "sharp transition", "over-smoothing", "爬坡", "平滑"),
        ("frequency domain", "high frequency", "spectral loss", "fourier", "wavelet"),
        ("shape loss", "dynamic time warping", "temporal distortion", "dilate", "gradient loss"),
    ),
    Symptom.RAMP_LATE: (
        ("exogenous variables", "future covariates", "known future inputs", "协变量", "外生变量"),
        ("cross attention", "covariate fusion", "variable selection", "temporal fusion", "交叉注意力"),
        ("time lag", "phase shift", "time delay", "lead lag", "temporal alignment", "滞后"),
    ),
    Symptom.PEAK_BIAS: (
        ("peak", "extreme values", "heavy tail", "clipping", "峰值", "削峰"),
        ("asymmetric loss", "quantile loss", "pinball loss", "expectile", "非对称"),
        ("output scaling", "range constraint", "bounded output", "sigmoid head"),
    ),
    Symptom.DAY_TWO_DECAY: (
        ("long horizon", "long-term forecasting", "day-ahead", "multi-step", "日前", "长时"),
        ("numerical weather prediction", "nwp", "weather forecast", "forecast covariates"),
        ("error accumulation", "direct multi-output", "horizon embedding", "decoder"),
    ),
    Symptom.DAILY_RESIDUAL: (
        ("seasonality", "periodicity", "daily cycle", "diurnal", "周期", "季节"),
        ("seasonal decomposition", "trend decomposition", "frequency domain", "fourier basis", "频域"),
        ("temporal embedding", "calendar features", "time of day", "positional encoding"),
    ),
    Symptom.WORSE_THAN_HINT: (
        ("residual learning", "forecast correction", "error correction", "残差", "修正"),
        ("foundation model", "pretrained time series model", "zero-shot forecasting", "基础模型"),
        ("forecast combination", "ensemble", "stacking", "gated fusion"),
    ),
    Symptom.UNUSED_INPUT: (
        ("exogenous variables", "covariates", "auxiliary inputs", "协变量", "外生"),
        ("modality dropout", "feature masking", "input masking", "掩码"),
        ("variable selection", "feature importance", "channel attention", "cross attention"),
    ),
    Symptom.OVERFITTING: (
        ("overfitting", "regularization", "generalization", "过拟合", "正则"),
        ("dropout", "weight decay", "early stopping", "stochastic depth"),
        ("data augmentation", "mixup", "noise injection", "增强"),
    ),
    Symptom.REGIME_CONFLICT: (
        ("mixture of experts", "expert", "gating network", "router", "专家", "门控"),
        ("regime switching", "weather type", "clustering", "heterogeneous", "工况", "异质"),
        ("multi-task", "conditional computation", "adaptive", "meta learning"),
    ),
}


class QueryRewriter(Protocol):
    """Optional: more queries for this request, for example written by an LLM.

    Args:
        symptoms: In order of importance.
        trigger: Why the hints are asked for: start, structural_conflict, saturated, setback.
        shown: Papers shown in this episode so far; queries should look elsewhere.
        context: What ``ResearchContext`` knows, see ``ResearchContext.hint_context``; may be empty.
    Returns:
        Each string one query of terms separated by commas or line breaks.
    """

    def __call__(self, symptoms: Sequence[Symptom], trigger: str, shown: Sequence[str], context: Mapping[str, Any]) -> Sequence[str]: ...


def rule_queries(symptom: Symptom) -> List[Query]:
    return [(*cluster, symptom.value) for cluster in SYMPTOM_QUERIES[symptom]]


def rewritten_queries(
    rewriter: Optional[QueryRewriter], symptoms: Sequence[Symptom], trigger: str, shown: Sequence[str], context: Mapping[str, Any]
) -> List[Query]:
    """The rewriter's queries, or none if it fails: retrieval must not stop for an optional helper."""
    if rewriter is None:
        return []
    try:
        answers = rewriter(symptoms, trigger, shown, context)
        if isinstance(answers, str):
            answers = [answers]
        queries = []
        for answer in list(answers or [])[:5]:
            terms = tuple(term.strip() for term in str(answer).replace("\n", ",").split(",") if term.strip())
            if terms:
                queries.append(terms[:12])
        return queries
    except Exception:  # noqa: BLE001 -- any failure of an injected helper falls back to the rules
        logger.exception("The query rewriter failed; using the rule queries only")
        return []
