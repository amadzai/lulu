"""The log and budget store, kept apart from the search index so re-indexing never wipes it."""

import sqlite3
import weakref
from dataclasses import asdict, dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Protocol

from ..settings import SettingsError

STORE_FILE = "lulu.db"
LOCK_TIMEOUT_S = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS daily_spend (
    day TEXT PRIMARY KEY,
    usd REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS request_log (
    id INTEGER PRIMARY KEY,
    time TEXT NOT NULL,
    kind TEXT NOT NULL,
    guard_result TEXT,
    context_mode TEXT,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    cost_usd REAL NOT NULL,
    latency_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS saved_message (
    id INTEGER PRIMARY KEY,
    time TEXT NOT NULL,
    conversation_id TEXT,
    kind TEXT NOT NULL,
    message TEXT NOT NULL,
    reply TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS request_log_time ON request_log (time);
CREATE INDEX IF NOT EXISTS saved_message_time ON saved_message (time);
"""


@dataclass(frozen=True)
class LogEntry:
    """Metadata of one chat request. Never add message text here."""

    time: datetime  # UTC
    kind: str
    guard_result: str | None
    context_mode: str | None
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: int


@dataclass(frozen=True)
class SavedMessage:
    """One Visitor message and its reply, kept only if the Owner turned message logging on."""

    time: datetime  # UTC
    conversation_id: str | None
    kind: str
    message: str
    reply: str


class Store(Protocol):
    """What a storage backend must provide."""

    def spent_on(self, day: date) -> float:
        """Dollars spent on this UTC day."""
        ...

    def add_request(self, entry: LogEntry) -> None:
        """Log one request, and add its cost to the spend of its day."""
        ...

    def save_message(self, saved: SavedMessage) -> None: ...

    def saved_messages(self) -> list[SavedMessage]:
        """Oldest first, but with the messages of one conversation next to each other."""
        ...

    def delete_logs_before(self, time: datetime) -> None:
        """Delete older saved messages and request logs, but keep the daily spend."""
        ...


class SqliteStore:
    """The default backend: one local SQLite file."""

    def __init__(self, path: Path | str) -> None:
        try:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            # The server may start on another thread; every call then comes from its event loop.
            # A short timeout, because waiting for a lock holds up every reply.
            self._db = sqlite3.connect(path, timeout=LOCK_TIMEOUT_S, check_same_thread=False)
            weakref.finalize(self, self._db.close)
            self._db.execute("PRAGMA journal_mode = WAL")
            self._db.execute("PRAGMA secure_delete = ON")  # overwrite deleted messages
            self._db.executescript(SCHEMA)
        except (OSError, sqlite3.Error) as error:
            raise SettingsError(f"Cannot open the store at {path}: {error}") from None

    def spent_on(self, day: date) -> float:
        row = self._db.execute(
            "SELECT usd FROM daily_spend WHERE day = ?", (day.isoformat(),)
        ).fetchone()
        return row[0] if row else 0.0

    def add_request(self, entry: LogEntry) -> None:
        with self._db:
            self._db.execute(
                "INSERT INTO request_log (time, kind, guard_result, context_mode, "
                "input_tokens, output_tokens, cost_usd, latency_ms) "
                "VALUES (:time, :kind, :guard_result, :context_mode, "
                ":input_tokens, :output_tokens, :cost_usd, :latency_ms)",
                {**asdict(entry), "time": entry.time.isoformat()},
            )
            self._db.execute(
                "INSERT INTO daily_spend VALUES (?, ?) "
                "ON CONFLICT (day) DO UPDATE SET usd = usd + excluded.usd",
                (entry.time.date().isoformat(), entry.cost_usd),
            )

    def save_message(self, saved: SavedMessage) -> None:
        with self._db:
            self._db.execute(
                "INSERT INTO saved_message (time, conversation_id, kind, message, reply) "
                "VALUES (:time, :conversation_id, :kind, :message, :reply)",
                {**asdict(saved), "time": saved.time.isoformat()},
            )

    def saved_messages(self) -> list[SavedMessage]:
        rows = self._db.execute(
            "SELECT time, conversation_id, kind, message, reply FROM saved_message "
            "ORDER BY min(id) OVER (PARTITION BY coalesce(conversation_id, id)), id"
        )
        return [SavedMessage(datetime.fromisoformat(time), *rest) for time, *rest in rows]

    def delete_logs_before(self, time: datetime) -> None:
        cutoff = (time.isoformat(),)
        with self._db:
            self._db.execute("DELETE FROM saved_message WHERE time < ?", cutoff)
            self._db.execute("DELETE FROM request_log WHERE time < ?", cutoff)
        # The write-ahead log holds deleted text until it is emptied. A reader can block that
        # without an error, so do it every time, not only after a deletion.
        self._db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
