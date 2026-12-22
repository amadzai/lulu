"""The Retrieval index: one SQLite file, rebuilt from the Knowledge base at any time (ADR 0003)."""

import hashlib
import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import astuple, dataclass
from pathlib import Path

import sqlite_vec

from .chunks import Chunk, split_notes
from .embeddings import EMBEDDING_MODEL, ChunkEmbeddings, LocalEmbeddings
from .keywords import keyword_query
from .knowledge import Note
from .settings import SettingsError

INDEX_FILE = "index.db"
LOCK_TIMEOUT_SECONDS = 60  # another update may be embedding a large Knowledge base
CHUNK_TABLE = """
CREATE TABLE IF NOT EXISTS chunk (
    hash TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    url TEXT,
    section TEXT NOT NULL,
    text TEXT NOT NULL,
    vector BLOB NOT NULL
)
"""
KEYWORD_TABLE = """
CREATE VIRTUAL TABLE IF NOT EXISTS keyword USING fts5(hash UNINDEXED, title, section, text)
"""

# Hybrid search merges two rankings with reciprocal rank fusion: a chunk scores 1/rank in each
# ranking that has it, and the scores add up. Only ranks count, because BM25 scores and cosine
# distances are on different scales. The usual formula is 1/(60 + rank), but the 60 lets chunks
# that are average in both rankings beat one that only the keywords find. Without it, the best
# chunk of each ranking always scores at least 1, so with k of 2 or more it is always returned.
# For the same reason, equal chunks get places in a row, never the same place.
HYBRID_SEARCH = """
WITH by_vector AS (
    SELECT hash, row_number() OVER (ORDER BY vec_distance_cosine(vector, :vector), hash) AS place
    FROM chunk
), by_keyword AS (
    SELECT hash, row_number() OVER (ORDER BY keyword.rank, by_vector.place) AS place
    FROM keyword JOIN by_vector USING (hash) WHERE keyword MATCH :words
)
SELECT title, url, section, text
FROM chunk JOIN by_vector USING (hash) LEFT JOIN by_keyword USING (hash)
ORDER BY 1.0 / by_vector.place + coalesce(1.0 / by_keyword.place, 0) DESC, by_vector.place
LIMIT :k
"""


@dataclass(frozen=True)
class IndexReport:
    chunks: tuple[Chunk, ...]
    embedded: int
    removed: int

    def __str__(self) -> str:
        return f"{len(self.chunks)} chunks: {self.embedded} embedded, {self.removed} removed"


def _content_hash(chunk: Chunk) -> str:
    # The model is part of the hash, so changing it embeds everything again.
    content = json.dumps([EMBEDDING_MODEL, *astuple(chunk)])
    return hashlib.sha256(content.encode()).hexdigest()


class SearchIndex:
    def __init__(self, path: Path, embeddings: ChunkEmbeddings) -> None:
        self._path = path
        self._embeddings = embeddings

    @contextmanager
    def _open(self) -> Iterator[sqlite3.Connection]:
        """A connection per use, because searches run on several threads."""
        with closing(sqlite3.connect(self._path, timeout=LOCK_TIMEOUT_SECONDS)) as db:
            db.enable_load_extension(True)
            sqlite_vec.load(db)
            db.enable_load_extension(False)
            yield db

    def update(self, chunks: tuple[Chunk, ...]) -> IndexReport:
        """Make the index hold exactly these chunks, embedding only the ones it does not have."""
        wanted = {_content_hash(chunk): chunk for chunk in chunks}
        with self._open() as db:
            db.execute(CHUNK_TABLE)
            db.execute(KEYWORD_TABLE)
            with db:  # one transaction: searches see all of an update or none of it
                db.execute("BEGIN IMMEDIATE")  # a second update waits, so the last one wins
                indexed = {row[0] for row in db.execute("SELECT hash FROM chunk")}
                new = {key: chunk for key, chunk in wanted.items() if key not in indexed}
                gone = indexed - wanted.keys()
                vectors = self._embeddings.embed_documents(
                    [chunk.embedding_text for chunk in new.values()]
                )
                rows = [
                    (key, *astuple(chunk), sqlite_vec.serialize_float32(vector))
                    for (key, chunk), vector in zip(new.items(), vectors, strict=True)
                ]
                db.executemany("DELETE FROM chunk WHERE hash = ?", [(key,) for key in gone])
                db.executemany("INSERT INTO chunk VALUES (?, ?, ?, ?, ?, ?)", rows)
                # Compared with the chunks, not with this update: an older file has no keywords yet.
                db.execute("DELETE FROM keyword WHERE hash NOT IN (SELECT hash FROM chunk)")
                db.execute(
                    "INSERT INTO keyword SELECT hash, title, section, text FROM chunk "
                    "WHERE hash NOT IN (SELECT hash FROM keyword)"
                )
        return IndexReport(tuple(wanted.values()), embedded=len(new), removed=len(gone))

    def search(self, question: str, k: int) -> tuple[Chunk, ...]:
        """The k best chunks for the question by Hybrid search, best first."""
        vector = sqlite_vec.serialize_float32(self._embeddings.embed_query(question))
        with self._open() as db:
            rows = db.execute(
                HYBRID_SEARCH, {"vector": vector, "words": keyword_query(question), "k": k}
            ).fetchall()
        return tuple(Chunk(*row) for row in rows)


def build_search_index(
    notes: tuple[Note, ...], cache_dir: Path, embeddings: ChunkEmbeddings | None = None
) -> tuple[SearchIndex, IndexReport]:
    """Open the index in the cache folder and bring it up to date with the Knowledge base."""
    path = cache_dir / INDEX_FILE
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        embeddings = embeddings or LocalEmbeddings(cache_dir)
        index = SearchIndex(path, embeddings)
        return index, index.update(split_notes(notes, embeddings.fits))
    except (OSError, sqlite3.Error) as error:
        raise SettingsError(
            f"Cannot build the search index at {path}: {error}\n"
            "If the file is damaged, delete it: lulu builds it again from the Notes."
        ) from error
