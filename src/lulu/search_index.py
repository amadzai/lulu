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
from .knowledge import Note
from .settings import SettingsError

INDEX_FILE = "index.db"
LOCK_TIMEOUT_SECONDS = 60  # another update may be embedding a large Knowledge base
SCHEMA = """
CREATE TABLE IF NOT EXISTS chunk (
    hash TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    url TEXT,
    section TEXT NOT NULL,
    text TEXT NOT NULL,
    vector BLOB NOT NULL
)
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
            db.execute(SCHEMA)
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
        return IndexReport(tuple(wanted.values()), embedded=len(new), removed=len(gone))

    def search(self, question: str, k: int) -> tuple[Chunk, ...]:
        """The k chunks closest in meaning to the question, best first."""
        vector = sqlite_vec.serialize_float32(self._embeddings.embed_query(question))
        with self._open() as db:
            rows = db.execute(
                "SELECT title, url, section, text FROM chunk "
                "ORDER BY vec_distance_cosine(vector, ?) LIMIT ?",
                (vector, k),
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
