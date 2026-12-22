"""The log and budget store, kept apart from the search index so re-indexing never wipes it."""

import sqlite3
import weakref
from dataclasses import asdict, dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Protocol

from .settings import SettingsError

STORE_FILE = "lulu.db"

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


class Store(Protocol):
    """What a storage backend must provide."""

    def spent_on(self, day: date) -> float:
        """Dollars spent on this UTC day."""
        ...

    def add_request(self, entry: LogEntry) -> None:
        """Log one request, and add its cost to the spend of its day."""
        ...


class SqliteStore:
    """The default backend: one local SQLite file."""

    def __init__(self, path: Path | str) -> None:
        try:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            # The server may start on another thread; every call then comes from its event loop.
            self._db = sqlite3.connect(path, check_same_thread=False)
            weakref.finalize(self, self._db.close)
            self._db.execute("PRAGMA journal_mode = WAL")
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
