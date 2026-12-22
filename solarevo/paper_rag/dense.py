"""Optional dense vectors: a NumPy matrix with one row per id, compared by cosine similarity.

Two pairs of files in the knowledge base use this, both written on the machine that builds it:
``embeddings.npy`` + ``embedding_ids.json`` (one row per paper) and ``symptom_query_embeddings.npy`` +
``symptom_query_ids.json`` (one row per symptom name, from the same embedding model). Nothing here needs
the embedding model. Files that are missing or do not fit give ``None``, and retrieval uses BM25 alone.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Collection, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

PAPER_VECTORS = ("embeddings.npy", "embedding_ids.json")
SYMPTOM_VECTORS = ("symptom_query_embeddings.npy", "symptom_query_ids.json")


class DenseIndex:
    def __init__(self, ids: Sequence[str], matrix: Any) -> None:
        import numpy as np

        matrix = np.asarray(matrix, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != len(ids) or not len(ids):
            raise ValueError(f"needs one row per id: {len(ids)} ids, matrix of shape {matrix.shape}")
        if len(set(ids)) != len(ids):
            raise ValueError("ids occur twice")
        if not np.isfinite(matrix).all():
            raise ValueError("the matrix has NaN or infinite values")
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        self.ids: List[str] = list(ids)
        self.matrix = matrix / np.where(norms == 0, 1.0, norms)
        self._rows: Dict[str, int] = {key: row for row, key in enumerate(self.ids)}

    @property
    def dim(self) -> int:
        return int(self.matrix.shape[1])

    @classmethod
    def load(cls, directory: Path, names: Tuple[str, str]) -> Optional["DenseIndex"]:
        matrix_path, ids_path = directory / names[0], directory / names[1]
        if not matrix_path.is_file() and not ids_path.is_file():
            return None
        try:
            import numpy as np

            ids = json.loads(ids_path.read_text(encoding="utf-8"))
            if not isinstance(ids, list) or not all(isinstance(key, str) for key in ids):
                raise ValueError(f"{ids_path.name} must be a JSON list of ids")
            return cls(ids, np.load(matrix_path, allow_pickle=False))
        except (ImportError, OSError, ValueError) as exc:
            logger.warning("Dense vectors %s not used, retrieval falls back to BM25: %s", matrix_path.name, exc)
            return None

    def save(self, directory: Path, names: Tuple[str, str]) -> None:
        import numpy as np

        np.save(directory / names[0], self.matrix)
        (directory / names[1]).write_text(json.dumps(self.ids, ensure_ascii=False), encoding="utf-8")

    def vector(self, key: str) -> Any:
        row = self._rows.get(key)
        return None if row is None else self.matrix[row]

    def mean(self, keys: Sequence[str]) -> Any:
        """The normalised mean of the rows of these ids, or None if none has a row."""
        import numpy as np

        rows = [self._rows[key] for key in keys if key in self._rows]
        if not rows:
            return None
        vector = self.matrix[rows].mean(axis=0)
        norm = float(np.linalg.norm(vector))
        return vector / norm if norm else None

    def search(self, query: Any, limit: int, exclude: Collection[str] = ()) -> List[Tuple[str, float]]:
        """The most similar ids, best first; ties in id order."""
        import numpy as np

        query = np.asarray(query, dtype=np.float32).reshape(-1)
        if query.shape[0] != self.dim:
            logger.warning("A query vector of dimension %d does not fit vectors of dimension %d", query.shape[0], self.dim)
            return []
        norm = float(np.linalg.norm(query))
        if not norm:
            return []
        scores = self.matrix @ (query / norm)
        ranked = sorted(((-float(score), key) for key, score in zip(self.ids, scores) if key not in exclude))
        return [(key, -score) for score, key in ranked[:limit]]

    def neighbours(self, key: str, limit: int, exclude: Collection[str] = ()) -> List[Tuple[str, float]]:
        vector = self.vector(key)
        return [] if vector is None else self.search(vector, limit, {*exclude, key})
