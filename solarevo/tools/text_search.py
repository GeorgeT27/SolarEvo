"""Finding lines by a pattern and texts by a question, without any dependency."""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from collections import Counter
from typing import List, Sequence, Tuple

MAX_PATTERN_CHARS = 200
_MAX_LINE_CHARS = 2000
_TIMEOUT_S = 5.0
_SPECIAL = set(r"\.^$*+?{}[]|()")
_STOP_WORDS = set("a an and are as at be by can do does for from how in into is it its of on or that the this to use using was we what when which "
                  "why with".split())

# A pattern with nested repetitions can take longer than the age of the universe, and re cannot be interrupted.
_WORKER = """
import json, re, sys
request = json.load(sys.stdin)
try:
    search = re.compile(request["pattern"], re.IGNORECASE).search
except (re.error, OverflowError, RecursionError, MemoryError) as exc:
    print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}))
else:
    print(json.dumps({"lines": [i for i, line in enumerate(request["lines"]) if search(line)]}))
"""


class PatternError(ValueError):
    """The pattern is no regular expression, or takes too long."""


def match_lines(pattern: str, lines: Sequence[str]) -> List[int]:
    """Indices of the lines that contain the pattern, a regular expression; case does not matter."""
    if not pattern.strip():
        raise PatternError("The pattern is empty.")
    if len(pattern) > MAX_PATTERN_CHARS:
        raise PatternError(f"The pattern has {len(pattern)} characters; the limit is {MAX_PATTERN_CHARS}.")
    if not _SPECIAL & set(pattern):
        wanted = pattern.casefold()
        return [i for i, line in enumerate(lines) if wanted in line.casefold()]
    request = json.dumps({"pattern": pattern, "lines": [line[:_MAX_LINE_CHARS] for line in lines]})
    try:
        done = subprocess.run([sys.executable, "-I", "-S", "-c", _WORKER], input=request, capture_output=True, text=True, timeout=_TIMEOUT_S)
        reply = json.loads(done.stdout)
    except subprocess.TimeoutExpired:
        raise PatternError(f"The pattern took longer than {_TIMEOUT_S:g}s; avoid nested repetitions such as (a+)+.") from None
    except ValueError:
        raise PatternError("The pattern could not be evaluated.") from None
    if "error" in reply:
        raise PatternError(f"Not a valid regular expression: {reply['error']}")
    return list(reply["lines"])


def query_words(query: str) -> List[str]:
    return [word for word in re.findall(r"\w[\w-]*", query) if word.lower() not in _STOP_WORDS]


def rank(query: str, texts: Sequence[str]) -> List[Tuple[int, float]]:
    """BM25: ``(index, score)`` of the texts that share a word stem with the query, best first."""
    from solarevo.paper_rag.textnorm import stem, tokens  # not at the top: that package imports this one

    documents = [Counter(map(stem, tokens(text))) for text in texts]
    average = sum(document.total() for document in documents) / max(1, len(documents)) or 1.0
    scores = [0.0] * len(texts)
    for word in {stem(token) for word in query_words(query) for token in tokens(word)}:
        found = sum(word in document for document in documents)
        weight = math.log(1 + (len(documents) - found + 0.5) / (found + 0.5))
        for i, document in enumerate(documents):
            count = document[word]
            scores[i] += weight * count * 2.2 / (count + 1.2 * (0.25 + 0.75 * document.total() / average))
    return sorted(((i, score) for i, score in enumerate(scores) if score > 0), key=lambda item: -item[1])
