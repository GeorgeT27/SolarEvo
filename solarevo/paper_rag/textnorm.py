"""One tokenizer for the index and the queries, so that both see the same words.

SQLite's own tokenizers cannot do both languages: ``unicode61`` keeps a run of Chinese characters as one
token, and ``trigram`` cannot match two-character terms such as 专家 or 门控. So the text is tokenized here
and stored as space-separated tokens, which ``unicode61`` (with ``porter`` stemming) then only splits:

* Latin words are lowercased; identifiers give their parts and themselves: ``future_grid`` gives
  ``future grid future_grid``, ``CrossAttention`` gives ``cross attention crossattention``.
* Chinese text gives overlapping bigrams, ``专家混合`` gives ``专家 家混 混合``, so a phrase query of
  bigrams matches any term of two or more characters.
"""

from __future__ import annotations

import re
from typing import Iterable, List, Set

_WORD = re.compile(r"[A-Za-z0-9_]+|[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")
_PART = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+")
_SUFFIXES = ("izations", "ization", "ations", "ation", "ings", "ing", "ies", "es", "ed", "s")

# The FTS5 tokenizer that reads the output of ``tokens``. Underscores stay inside identifiers.
FTS_TOKENIZER = "porter unicode61 remove_diacritics 2 tokenchars '_'"


def tokens(text: str) -> List[str]:
    result: List[str] = []
    for match in _WORD.finditer(text):
        word = match.group(0)
        if not word.isascii():
            result += [word] if len(word) == 1 else [word[i : i + 2] for i in range(len(word) - 1)]
            continue
        parts = [part.lower() for part in _PART.findall(word)]
        result += parts
        if len(parts) > 1:
            result.append(word.lower())
    return result


def fts_text(text: str) -> str:
    return " ".join(tokens(text))


def match_expression(terms: Iterable[str]) -> str:
    """An FTS5 query that matches any of the terms; a term of several words must occur as a phrase."""
    phrases = dict.fromkeys(f'"{" ".join(found)}"' for found in map(tokens, terms) if found)
    return " OR ".join(phrases)


def stems(text: str) -> Set[str]:
    """Rough word stems, enough to compare a sentence with query terms."""
    return {stem(token) for token in tokens(text)}


def stem(token: str) -> str:
    for suffix in _SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 4:
            return token[: -len(suffix)]
    return token
