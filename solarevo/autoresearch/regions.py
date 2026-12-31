"""Shared vocabulary: symptoms of a forecast, the model regions they point to, and what a patch touched."""

from __future__ import annotations

import ast
import difflib
import re
from collections import Counter
from enum import Enum
from typing import Iterable, List, Mapping, Set, Tuple

from solarevo.tools.protocol import ActionType, Region


class Symptom(str, Enum):
    """A measurable defect. Paper cards use the same names."""

    MEAN_BIAS = "mean_bias"
    STEADY_SKY_LEVEL = "steady_sky_level"
    RAMP_AMPLITUDE = "ramp_amplitude"
    RAMP_LATE = "ramp_late"
    PEAK_BIAS = "peak_bias"
    DAY_TWO_DECAY = "day_two_decay"
    DAILY_RESIDUAL = "daily_residual"
    WORSE_THAN_HINT = "worse_than_hint"
    UNUSED_INPUT = "unused_input"
    OVERFITTING = "overfitting"
    REGIME_CONFLICT = "regime_conflict"


# Where a fix usually sits. A prior from the literature, not a measurement; the ledger shows whether it holds.
SYMPTOM_REGIONS: Mapping[Symptom, Tuple[Region, ...]] = {
    Symptom.MEAN_BIAS: (Region.LOSS_HEAD, Region.NORM_EMBED),
    Symptom.STEADY_SKY_LEVEL: (Region.COVARIATE_FUSION, Region.NORM_EMBED),
    Symptom.RAMP_AMPLITUDE: (Region.LOSS_HEAD, Region.MACRO_TOPOLOGY),
    Symptom.RAMP_LATE: (Region.COVARIATE_FUSION,),
    Symptom.PEAK_BIAS: (Region.LOSS_HEAD,),
    Symptom.DAY_TWO_DECAY: (Region.COVARIATE_FUSION, Region.BACKBONE_BLOCK),
    Symptom.DAILY_RESIDUAL: (Region.BACKBONE_BLOCK, Region.NORM_EMBED),
    Symptom.WORSE_THAN_HINT: (Region.COVARIATE_FUSION,),
    Symptom.UNUSED_INPUT: (Region.COVARIATE_FUSION,),
    Symptom.OVERFITTING: (Region.REGULARIZATION_CAPACITY,),
    Symptom.REGIME_CONFLICT: (Region.MACRO_TOPOLOGY,),
}

_WORDS: Mapping[Region, Set[str]] = {
    Region.NORM_EMBED: set("norm normalization normalisation revin denorm embed embedding embeddings patch patching slot slots position positional calendar affine".split()),
    Region.BACKBONE_BLOCK: set("attention attn axial temporal encoder mixer conv lstm mamba backbone block blocks".split()),
    Region.COVARIATE_FUSION: set("covariate covariates cov ghi nwp irradiance temp temperature weather future cross exogenous tsfm fusion".split()),
    Region.LOSS_HEAD: set("loss losses huber quantile pinball asymmetric penalty clamp criterion".split()),
    Region.MACRO_TOPOLOGY: set("moe expert experts gate gating router routing branch branches tower towers dual mixture regime".split()),
    Region.REGULARIZATION_CAPACITY: set("dropout decay regularization regularisation regularizer overfitting capacity".split()),
}
# As configuration keys these are capacity or training settings; in code almost every line mentions d_model.
_CAPACITY_KEYS = set("d_model d_ff n_heads e_layers n_layers num_layers depth hidden_size learning_rate lr epochs batch_size warmup_steps".split())


def infer_region(path: str, before: str, after: str, action_type: str, hypothesis: str) -> Region:
    """Classify an edit that carries no label.

    Most edits of a model fall into one large file, so what counts is where in the file the change is:
    its function and class weigh most, then the words on the new lines, then the old lines, the hypothesis
    and the action type.
    """
    votes: Counter = Counter()
    old, new = before.splitlines(), after.splitlines()
    removed, added = _changed_lines(old, new)
    changed = [old[i] for i in removed] + [new[i] for i in added]
    _vote(votes, [path.rsplit("/", 1)[-1]], 3)
    _vote(votes, [new[i] for i in added], 2)
    _vote(votes, [old[i] for i in removed], 1)
    _vote(votes, [hypothesis], 1)
    votes[Region.MACRO_TOPOLOGY] += action_type == ActionType.COMPOSITION.value
    if path.endswith((".yaml", ".yml", ".json")):
        keys = {line.split(":", 1)[0].strip(" -\"'").lower() for line in changed}
        votes[Region.REGULARIZATION_CAPACITY] += 3 * bool(keys & _CAPACITY_KEYS)
    else:
        _vote(votes, _enclosing_names(before, removed) + _enclosing_names(after, added), 3)
    if not votes.total():
        return Region.BACKBONE_BLOCK
    return max(Region, key=lambda region: votes[region])  # ties go to the first region in the enum


def _vote(votes: Counter, texts: Iterable[str], weight: int) -> None:
    words = {word for text in texts for word in _split(text)}
    for region, known in _WORDS.items():
        votes[region] += weight * len(words & known)


def _split(text: str) -> List[str]:
    """Words of identifiers too: ``_AxialBlock`` and ``future_grid`` both give two."""
    return re.findall(r"[a-z]+", re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text).lower())


def _changed_lines(old: List[str], new: List[str]) -> Tuple[List[int], List[int]]:
    removed: List[int] = []
    added: List[int] = []
    for tag, a, b, c, d in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if tag != "equal":
            removed += range(a, b)
            added += range(c, d)
    return removed, added


def _enclosing_names(source: str, lines: List[int]) -> List[str]:
    """Names of the functions and classes that contain any of the (0-based) lines."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError, MemoryError):  # the last two: nested too deeply
        return []
    scopes = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    return [node.name for node in ast.walk(tree) if isinstance(node, scopes)
            and any(node.lineno <= line + 1 <= (node.end_lineno or node.lineno) for line in lines)]
