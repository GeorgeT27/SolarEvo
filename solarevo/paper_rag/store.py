"""The offline knowledge base ``pv_paper_kb/``: build it once, then read it without a network.

    pv_paper_kb/
      papers.sqlite                    papers, FTS5 index, citation edges, stored digests
      embeddings.npy, embedding_ids.json                     optional, one row per paper
      symptom_query_embeddings.npy, symptom_query_ids.json   optional, one row per symptom
      paper_outcomes.jsonl             grows at run time, see ``outcomes``

``build_kb`` adds or updates papers by content hash, so running it again with more sources is an update.
``PaperKB`` opens the database read-only, so any number of episodes can share it.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Collection, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from solarevo.autoresearch.regions import Symptom

from .dense import PAPER_VECTORS, SYMPTOM_VECTORS, DenseIndex
from .schema import Paper, PaperError, load_papers
from .textnorm import FTS_TOKENIZER, fts_text, match_expression

KB_FILE = "papers.sqlite"
SCHEMA_VERSION = "1"
# Weights of the FTS columns paper_id (not indexed), title, abstract, method, extra, tags.
_BM25 = "bm25(papers_fts, 0.0, 5.0, 2.0, 1.0, 0.5, 3.0)"
_TABLES = f"""
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS papers (
    paper_id TEXT PRIMARY KEY, title TEXT NOT NULL, year INTEGER, content_hash TEXT NOT NULL, data TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS citation_edges (src TEXT NOT NULL, dst TEXT NOT NULL, PRIMARY KEY (src, dst)) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS citation_edges_dst ON citation_edges (dst, src);
CREATE TABLE IF NOT EXISTS digests (paper_id TEXT PRIMARY KEY, text TEXT NOT NULL);
CREATE VIRTUAL TABLE IF NOT EXISTS papers_fts USING fts5(
    paper_id UNINDEXED, title, abstract, method, extra, tags, tokenize = "{FTS_TOKENIZER}"
);
"""
PathLike = Union[str, Path]


@dataclass(frozen=True)
class BuildReport:
    papers: int
    added: int
    updated: int
    unchanged: int
    removed: int
    edges: int
    dangling_edges: int  # cites of papers that are not in the knowledge base
    paper_vectors: int  # rows of embeddings.npy, 0 without
    symptom_vectors: int


def is_paper_kb(directory: PathLike) -> bool:
    return (Path(directory) / KB_FILE).is_file()


def build_kb(
    sources: Iterable[PathLike],
    out_dir: PathLike,
    *,
    prune: bool = False,
    embeddings: Optional[Tuple[PathLike, PathLike]] = None,
    symptom_embeddings: Optional[Tuple[PathLike, PathLike]] = None,
) -> BuildReport:
    """Create or update ``out_dir`` from ``.jsonl``/``.md`` sources (see ``schema``).

    Args:
        prune: Also remove papers that are in the knowledge base but in none of the sources.
        embeddings: ``(matrix.npy, ids.json)``, one row per paper, copied into the knowledge base.
        symptom_embeddings: ``(matrix.npy, ids.json)``, one row per symptom name, from the same model.
    Raises:
        PaperError: A bad source, vectors that do not fit, or a database of another schema version.
    """
    papers = load_papers(sources)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    counts = {"added": 0, "updated": 0, "unchanged": 0, "removed": 0}
    con = _connect_rw(out / KB_FILE)
    try:
        with con:
            known = dict(con.execute("SELECT paper_id, content_hash FROM papers"))
            for paper in papers:
                digest = paper.content_hash()
                if known.get(paper.paper_id) == digest:
                    counts["unchanged"] += 1
                    continue
                counts["updated" if paper.paper_id in known else "added"] += 1
                _delete(con, paper.paper_id)
                _insert(con, paper, digest)
            if prune:
                for paper_id in set(known) - {paper.paper_id for paper in papers}:
                    _delete(con, paper_id)
                    counts["removed"] += 1
            con.execute("INSERT OR REPLACE INTO meta VALUES ('schema_version', ?)", (SCHEMA_VERSION,))
        total = con.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
        edges = con.execute("SELECT COUNT(*) FROM citation_edges").fetchone()[0]
        dangling = con.execute("SELECT COUNT(*) FROM citation_edges WHERE dst NOT IN (SELECT paper_id FROM papers)").fetchone()[0]
        ids = {row[0] for row in con.execute("SELECT paper_id FROM papers")}
    finally:
        con.close()
    paper_vectors = _copy_vectors(embeddings, out, PAPER_VECTORS) if embeddings else DenseIndex.load(out, PAPER_VECTORS)
    if paper_vectors is not None and not set(paper_vectors.ids) & ids:
        raise PaperError(f"{PAPER_VECTORS[1]} names none of the papers")
    symptom_vectors = _copy_vectors(symptom_embeddings, out, SYMPTOM_VECTORS) if symptom_embeddings else DenseIndex.load(out, SYMPTOM_VECTORS)
    if symptom_vectors is not None:
        _check_symptom_vectors(symptom_vectors, paper_vectors)
    return BuildReport(papers=total, edges=edges, dangling_edges=dangling, paper_vectors=len(paper_vectors.ids) if paper_vectors else 0,
                       symptom_vectors=len(symptom_vectors.ids) if symptom_vectors else 0, **counts)


def _connect_rw(path: Path) -> sqlite3.Connection:
    con = sqlite3.connect(path)
    try:
        version = None
        if con.execute("SELECT name FROM sqlite_master WHERE name = 'meta'").fetchone():
            version = (con.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone() or [None])[0]
        if version not in (None, SCHEMA_VERSION):
            raise PaperError(f"{path} has schema version {version}, this code writes {SCHEMA_VERSION}; build it in a new directory")
        con.executescript(_TABLES)
    except sqlite3.OperationalError as exc:
        con.close()
        raise PaperError(f"Cannot create {path}: {exc} (needs SQLite with FTS5)") from exc
    except PaperError:
        con.close()
        raise
    return con


def _insert(con: sqlite3.Connection, paper: Paper, digest: str) -> None:
    con.execute("INSERT INTO papers VALUES (?, ?, ?, ?, ?)",
                (paper.paper_id, paper.title, paper.year, digest, json.dumps(paper.to_mapping(), ensure_ascii=False)))
    extra = "\n".join([paper.experiments_text, *(snippet.name for snippet in paper.code_snippets)])
    tags = " ".join([*(symptom.value for symptom in paper.symptoms), *(region.value for region in paper.regions)])
    con.execute("INSERT INTO papers_fts VALUES (?, ?, ?, ?, ?, ?)",
                (paper.paper_id, *map(fts_text, (paper.title, paper.abstract, paper.method_text, extra, tags))))
    con.executemany("INSERT OR IGNORE INTO citation_edges VALUES (?, ?)", [(paper.paper_id, cited) for cited in paper.cites])
    if paper.digest:
        con.execute("INSERT INTO digests VALUES (?, ?)", (paper.paper_id, paper.digest))


def _delete(con: sqlite3.Connection, paper_id: str) -> None:
    """Everything of one paper, except the edges of papers that cite it: those belong to the citing paper."""
    for table, column in (("papers", "paper_id"), ("papers_fts", "paper_id"), ("citation_edges", "src"), ("digests", "paper_id")):
        con.execute(f"DELETE FROM {table} WHERE {column} = ?", (paper_id,))


def _copy_vectors(files: Tuple[PathLike, PathLike], out: Path, names: Tuple[str, str]) -> DenseIndex:
    matrix, ids = map(Path, files)
    try:
        import numpy as np

        index = DenseIndex(json.loads(ids.read_text(encoding="utf-8")), np.load(matrix, allow_pickle=False))
    except (ImportError, OSError, ValueError, TypeError) as exc:
        raise PaperError(f"Cannot use {matrix} with {ids}: {exc}") from exc
    index.save(out, names)
    return index


def _check_symptom_vectors(symptoms: DenseIndex, papers: Optional[DenseIndex]) -> None:
    known = {symptom.value for symptom in Symptom}
    if unknown := sorted(set(symptoms.ids) - known):
        raise PaperError(f"{SYMPTOM_VECTORS[1]}: unknown symptoms {', '.join(unknown)}; known: {', '.join(sorted(known))}")
    if papers is None:
        raise PaperError(f"{SYMPTOM_VECTORS[0]} needs {PAPER_VECTORS[0]} from the same embedding model")
    if papers.dim != symptoms.dim:
        raise PaperError(f"{SYMPTOM_VECTORS[0]} has dimension {symptoms.dim}, {PAPER_VECTORS[0]} {papers.dim}: not the same model")


class PaperKB:
    """Read-only access for one episode or many; safe to share between threads."""

    def __init__(self, directory: PathLike) -> None:
        self.directory = Path(directory)
        path = self.directory / KB_FILE
        if not path.is_file():
            raise PaperError(f"No {KB_FILE} in {self.directory}")
        try:
            self._con = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, check_same_thread=False)
            version = (self._con.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone() or [None])[0]
        except sqlite3.DatabaseError as exc:
            raise PaperError(f"Cannot read {path}: {exc}") from exc
        if version != SCHEMA_VERSION:
            self._con.close()
            raise PaperError(f"{path} has schema version {version}, this code reads {SCHEMA_VERSION}; rebuild it")
        self._lock = threading.Lock()
        self.dense = DenseIndex.load(self.directory, PAPER_VECTORS)
        self.symptom_vectors = DenseIndex.load(self.directory, SYMPTOM_VECTORS) if self.dense else None
        if self.symptom_vectors is not None and self.symptom_vectors.dim != self.dense.dim:
            self.symptom_vectors = None

    def close(self) -> None:
        self._con.close()

    def _rows(self, sql: str, parameters: Sequence[object] = ()) -> List[Tuple]:
        with self._lock:
            return self._con.execute(sql, parameters).fetchall()

    def search(self, terms: Iterable[str], limit: int, exclude: Collection[str] = (), within: Optional[Collection[str]] = None) -> List[Tuple[str, float]]:
        """BM25 over title, abstract, method and tags: ``(paper_id, score)``, best first, a higher score is better.

        ``within`` restricts the search to these papers.
        """
        expression = match_expression(terms)
        if not expression or (within is not None and not within):
            return []
        sql = f"SELECT paper_id, {_BM25} AS rank FROM papers_fts WHERE papers_fts MATCH ?"
        parameters: List[object] = [expression]
        if within is not None:
            sql += f" AND paper_id IN ({', '.join('?' * len(within))})"
            parameters += sorted(within)
        sql += " ORDER BY rank, paper_id LIMIT ?"
        parameters.append(limit + len(exclude))
        return [(paper_id, -rank) for paper_id, rank in self._rows(sql, parameters) if paper_id not in exclude][:limit]

    def cites(self, paper_id: str) -> List[str]:
        """Papers of the knowledge base that this one cites."""
        return [row[0] for row in self._rows(
            "SELECT dst FROM citation_edges JOIN papers ON dst = papers.paper_id WHERE src = ? ORDER BY dst", (paper_id,))]

    def cited_by(self, paper_id: str) -> List[str]:
        """Papers of the knowledge base that cite this one."""
        return [row[0] for row in self._rows("SELECT src FROM citation_edges WHERE dst = ? ORDER BY src", (paper_id,))]

    def get(self, paper_id: str) -> Optional[Paper]:
        rows = self._rows("SELECT data FROM papers WHERE paper_id = ?", (paper_id,))
        return Paper.from_mapping(json.loads(rows[0][0])) if rows else None

    def stored_digest(self, paper_id: str) -> str:
        rows = self._rows("SELECT text FROM digests WHERE paper_id = ?", (paper_id,))
        return rows[0][0] if rows else ""

    def ids(self) -> List[str]:
        return [row[0] for row in self._rows("SELECT paper_id FROM papers ORDER BY paper_id")]

    def tagged(self, symptom: Symptom) -> List[str]:
        return [paper_id for paper_id in self.ids() if symptom in self.get(paper_id).symptoms]  # type: ignore[union-attr]

    def stats(self) -> Dict[str, int]:
        count = lambda sql: self._rows(sql)[0][0]  # noqa: E731
        return {
            "papers": count("SELECT COUNT(*) FROM papers"),
            "edges": count("SELECT COUNT(*) FROM citation_edges WHERE dst IN (SELECT paper_id FROM papers)"),
            "dangling_edges": count("SELECT COUNT(*) FROM citation_edges WHERE dst NOT IN (SELECT paper_id FROM papers)"),
            "digests": count("SELECT COUNT(*) FROM digests"),
            "code_papers": sum(bool(self.get(paper_id).code_snippets) for paper_id in self.ids()),  # type: ignore[union-attr]
            "paper_vectors": len(self.dense.ids) if self.dense else 0,
            "symptom_vectors": len(self.symptom_vectors.ids) if self.symptom_vectors else 0,
        }
