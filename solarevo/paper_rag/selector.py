"""Choose the cards that fit the symptoms, most important symptom first."""

from __future__ import annotations

import re
from typing import Collection, List, Mapping, Sequence, Tuple

from solarevo.autoresearch.regions import Symptom

from .cards import MethodCard

MIN_WORD_HITS = 2

# Only for cards without tags. Chinese terms match anywhere, Latin ones as the start of a word.
_TERMS: Mapping[Symptom, Tuple[str, ...]] = {
    Symptom.MEAN_BIAS: ("bias", "calibrat", "offset", "偏差", "校准", "系统性"),
    Symptom.STEADY_SKY_LEVEL: ("clear-sky", "clear sky", "normaliz", "capacity", "晴空", "归一化", "容量"),
    Symptom.RAMP_AMPLITUDE: ("ramp", "over-smooth", "oversmooth", "blurr", "sharp", "平滑", "爬坡", "幅度"),
    Symptom.RAMP_LATE: ("lag", "delay", "future covariate", "exogenous", "cross attention", "cross-attention", "滞后", "协变量", "交叉注意力"),
    Symptom.PEAK_BIAS: ("peak", "asymmetric", "quantile", "pinball", "heavy-tail", "峰值", "削峰", "非对称", "分位"),
    Symptom.DAY_TWO_DECAY: ("long-term", "long horizon", "day-ahead", "nwp", "长时", "日前", "衰减"),
    Symptom.DAILY_RESIDUAL: ("period", "seasonal", "daily", "frequency", "周期", "季节", "频域"),
    Symptom.WORSE_THAN_HINT: ("residual", "foundation model", "correction", "残差", "基础模型", "修正"),
    Symptom.UNUSED_INPUT: ("covariate", "exogenous", "masking", "modality dropout", "协变量", "掩码", "外生"),
    Symptom.OVERFITTING: ("overfit", "regulariz", "dropout", "augment", "过拟合", "正则", "增强"),
    Symptom.REGIME_CONFLICT: ("mixture of experts", "expert", "regime", "gating", "router", "heterogene", "专家", "门控", "工况", "异质"),
}


def select_cards(
    cards: Sequence[MethodCard], symptoms: Sequence[Symptom], *, limit: int = 2, exclude: Collection[str] = ()
) -> List[MethodCard]:
    """One card per symptom in the order of ``symptoms``, then further ones until ``limit``.

    Returns fewer, or none, rather than cards that do not fit.
    """
    queues = [_ranked([card for card in cards if card.card_id not in exclude], symptom) for symptom in dict.fromkeys(symptoms)]
    chosen: List[MethodCard] = []
    for depth in range(max(map(len, queues), default=0)):
        for queue in queues:
            if depth < len(queue) and queue[depth] not in chosen and len(chosen) < limit:
                chosen.append(queue[depth])
    return chosen


def _ranked(cards: Sequence[MethodCard], symptom: Symptom) -> List[MethodCard]:
    """Cards tagged with the symptom, the most specific first, then untagged ones that mention it often enough."""
    tagged = sorted((card for card in cards if symptom in card.symptoms), key=lambda card: (len(card.symptoms), card.card_id))
    hits = {card.card_id: _hits(card, symptom) for card in cards if not card.symptoms}
    worded = sorted((card for card in cards if hits.get(card.card_id, 0) >= MIN_WORD_HITS), key=lambda card: (-hits[card.card_id], card.card_id))
    return tagged + worded


def _hits(card: MethodCard, symptom: Symptom) -> int:
    text = f"{card.title}\n{card.body}".lower()
    return sum(bool(re.search(rf"(?<![a-z]){re.escape(term)}" if term.isascii() else re.escape(term), text)) for term in _TERMS[symptom])
