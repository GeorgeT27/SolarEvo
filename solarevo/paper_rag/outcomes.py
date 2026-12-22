"""Paper-to-Gain: what showing a paper was worth in real L2 runs, kept next to the knowledge base.

``paper_outcomes.jsonl``, one record per paper and trial::

    {"paper_id": "timexer", "symptoms": ["ramp_late"], "delta_gain": 0.012, "episode_id": "e1",
     "exp_id": "exp_2", "split_group": "held_in", "region": "covariate_fusion", "patch_summary": "..."}

``delta_gain`` is the paper's share of the trial's marginal gain; a change within the noise counts as 0.
Only episodes of the training split may write or read it (``TRAINING_SPLITS``): a ranking learnt on
evaluation stations would leak them into later runs.

Several episodes may append at the same time: each call writes all of its lines with one ``write`` on a
file opened for appending, under an exclusive ``flock`` where the platform has one.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

logger = logging.getLogger(__name__)

OUTCOMES_FILE = "paper_outcomes.jsonl"
OUTCOME_MODES = ("off", "read", "write")  # write includes read
TRAINING_SPLITS = frozenset({"held_in", "train"})
PRIOR_TRIALS = 2.0  # pseudo-observations of gain 0: one lucky trial must not decide
GAIN_SCALE = 0.025  # a shrunk mean gain of this size moves the weight by 1
MIN_WEIGHT, MAX_WEIGHT = 0.6, 1.4


@dataclass(frozen=True)
class Outcome:
    paper_id: str
    delta_gain: float
    symptoms: Tuple[str, ...] = ()
    episode_id: str = ""
    exp_id: str = ""
    split_group: str = ""
    region: str = ""
    patch_summary: str = ""  # the hypothesis of a trial that gained; empty otherwise


@dataclass(frozen=True)
class PaperRecord:
    trials: int
    total_gain: float
    by_symptom: Dict[str, Tuple[int, float]] = field(default_factory=dict)


def weight(trials: int, total_gain: float) -> float:
    """The factor for a paper's retrieval score: 1 without evidence, above 1 for gains, below for losses."""
    shrunk = total_gain / (trials + PRIOR_TRIALS)
    return min(MAX_WEIGHT, max(MIN_WEIGHT, 1.0 + shrunk / GAIN_SCALE))


class OutcomeLedger:
    def __init__(self, path: Union[str, Path]) -> None:
        self.path = Path(path)
        self._records: Optional[Dict[str, PaperRecord]] = None

    def append(self, outcomes: Iterable[Outcome]) -> int:
        lines = [json.dumps({**asdict(outcome), "symptoms": list(outcome.symptoms)}, ensure_ascii=False) for outcome in outcomes]
        if not lines:
            return 0
        data = ("\n".join(lines) + "\n").encode("utf-8")
        descriptor = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            _lock(descriptor)
            written = 0
            while written < len(data):  # one call in practice; a short write continues where it stopped
                written += os.write(descriptor, data[written:])
            os.fsync(descriptor)
        finally:
            os.close(descriptor)  # also releases the lock
        self._records = None
        return len(lines)

    def read(self) -> List[Outcome]:
        """Records of the training split; damaged lines (say, from a full disk) are skipped with a warning."""
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()
        except FileNotFoundError:
            return []
        outcomes, bad = [], 0
        for line in lines:
            if not line.strip():
                continue
            try:
                values = {key: value for key, value in json.loads(line).items() if key in Outcome.__dataclass_fields__}
                outcome = Outcome(**{**values, "symptoms": tuple(values.get("symptoms") or ()), "delta_gain": float(values["delta_gain"])})
            except (ValueError, TypeError, KeyError):
                bad += 1
                continue
            if outcome.split_group in TRAINING_SPLITS:
                outcomes.append(outcome)
        if bad:
            logger.warning("Skipped %d damaged lines of %s", bad, self.path)
        return outcomes

    def records(self) -> Dict[str, PaperRecord]:
        if self._records is None:
            totals: Dict[str, List[float]] = {}
            symptoms: Dict[str, Dict[str, List[float]]] = {}
            for outcome in self.read():
                totals.setdefault(outcome.paper_id, []).append(outcome.delta_gain)
                for symptom in outcome.symptoms:
                    symptoms.setdefault(outcome.paper_id, {}).setdefault(symptom, []).append(outcome.delta_gain)
            self._records = {
                paper_id: PaperRecord(len(gains), sum(gains), {key: (len(values), sum(values)) for key, values in symptoms.get(paper_id, {}).items()})
                for paper_id, gains in totals.items()
            }
        return self._records

    def weight(self, paper_id: str, symptom: Optional[str] = None) -> float:
        """From the trials of this symptom where there are any, else from all trials of the paper."""
        record = self.records().get(paper_id)
        if record is None:
            return 1.0
        trials, total = record.by_symptom.get(symptom or "", (record.trials, record.total_gain))
        return weight(trials, total)

    def summary(self) -> Sequence[Tuple[str, int, float]]:
        """``(paper_id, trials, weight)``, the most helpful first."""
        rows = [(paper_id, record.trials, weight(record.trials, record.total_gain)) for paper_id, record in self.records().items()]
        return sorted(rows, key=lambda row: (-row[2], row[0]))


def _lock(descriptor: int) -> None:
    try:
        import fcntl
    except ImportError:  # Windows: appends of one write are still not interleaved in practice
        return
    fcntl.flock(descriptor, fcntl.LOCK_EX)
