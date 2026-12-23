import sqlite3
import time
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from lulu.storage import request_log
from lulu.storage.store import SqliteStore

from .conftest import change_settings, make_client
from .fakes import RecordingFakeChatModel
from .test_message_logging import NOW, saved, say
from .test_request_log import logs


class SettableNow:
    """A wall clock that moves only when a test moves it."""

    def __init__(self) -> None:
        self.time = NOW

    def __call__(self) -> datetime:
        return self.time


@pytest.fixture
def now() -> SettableNow:
    return SettableNow()


@pytest.fixture
def saving_instance(instance: Path) -> Path:
    change_settings(instance, message_logging="all", log_retention_days=7)
    return instance


def test_a_request_deletes_logs_older_than_the_retention_days(
    saving_instance: Path, store_path: Path, now: SettableNow
) -> None:
    model = RecordingFakeChatModel(replies=["Old.", "Newer.", "Newest."])
    client = make_client(model, saving_instance, store=SqliteStore(store_path), now=now)

    say(client, "zebra one")
    now.time = NOW + timedelta(days=1)
    say(client, "two")
    now.time = NOW + timedelta(days=7, seconds=1)
    say(client, "three")

    assert [row["message"] for row in saved(store_path)] == ["two", "three"]
    assert len(logs(store_path)) == 2


def test_deleted_messages_leave_no_text_in_the_store_files(
    saving_instance: Path, store_path: Path, now: SettableNow
) -> None:
    model = RecordingFakeChatModel(replies=["zebra-reply.", "Newer."])
    client = make_client(model, saving_instance, store=SqliteStore(store_path), now=now)

    say(client, "zebra-question")
    now.time = NOW + timedelta(days=8)
    say(client, "two")

    stored = b"".join(path.read_bytes() for path in store_path.parent.glob("lulu.db*"))
    assert b"two" in stored
    assert b"zebra" not in stored


def test_deleted_text_goes_at_the_next_request_if_a_reader_was_in_the_way(
    saving_instance: Path, store_path: Path, now: SettableNow
) -> None:
    model = RecordingFakeChatModel(replies=["zebra-reply.", "Newer.", "Newest."])
    client = make_client(model, saving_instance, store=SqliteStore(store_path), now=now)
    say(client, "zebra-question")
    now.time = NOW + timedelta(days=8)

    with closing(sqlite3.connect(store_path)) as reader:
        reader.execute("BEGIN")
        reader.execute("SELECT * FROM saved_message").fetchall()
        say(client, "two")
    say(client, "three")

    stored = b"".join(path.read_bytes() for path in store_path.parent.glob("lulu.db*"))
    assert b"zebra" not in stored


def test_messages_are_deleted_at_startup_even_after_logging_is_turned_off(
    saving_instance: Path, store_path: Path, now: SettableNow
) -> None:
    model = RecordingFakeChatModel(replies=["Go."])
    say(make_client(model, saving_instance, store=SqliteStore(store_path), now=now), "one")
    change_settings(saving_instance, message_logging="off")
    now.time = NOW + timedelta(days=8)

    with make_client(model, saving_instance, store=SqliteStore(store_path), now=now) as client:
        client.get("/config")

    assert saved(store_path) == []


def test_messages_are_deleted_while_no_visitor_comes(
    saving_instance: Path, store_path: Path, now: SettableNow, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(request_log, "CLEANUP_INTERVAL_S", 0.01)
    model = RecordingFakeChatModel(replies=["Go."])

    with make_client(model, saving_instance, store=SqliteStore(store_path), now=now) as client:
        say(client, "one")
        assert len(saved(store_path)) == 1
        now.time = datetime(2027, 1, 22, tzinfo=UTC)
        deadline = time.monotonic() + 5
        while saved(store_path) and time.monotonic() < deadline:
            time.sleep(0.01)

    assert saved(store_path) == []


def test_the_daily_spend_is_kept_when_logs_are_deleted(
    saving_instance: Path, store_path: Path, now: SettableNow
) -> None:
    model = RecordingFakeChatModel(replies=["Go.", "Go."], usage=(1000, 100))
    store = SqliteStore(store_path)
    client = make_client(model, saving_instance, store=store, now=now)

    say(client, "one")
    now.time = NOW + timedelta(days=8)
    say(client, "two")

    assert store.spent_on(NOW.date()) > 0
