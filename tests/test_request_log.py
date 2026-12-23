import asyncio
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from lulu.app import create_app
from lulu.store import SqliteStore

from .conftest import SECRET_ENV, change_settings, make_client
from .fakes import RecordingFakeChatModel, RecordingFakeEmbeddings
from .sse import ask
from .test_budget import MODEL, leave_after_first_text

QUESTION = "Which languages does Test Owner use?"
TURNS = [{"role": "visitor", "content": QUESTION}]
NOW = datetime(2026, 12, 22, 9, 30, tzinfo=UTC)


@pytest.fixture
def store_path(tmp_path: Path) -> Path:
    return tmp_path / "lulu.db"


def logs(store_path: Path) -> list[dict[str, Any]]:
    """The rows an Owner sees when they open the store file."""
    with closing(sqlite3.connect(store_path)) as db:
        db.row_factory = sqlite3.Row
        return [dict(row) for row in db.execute("SELECT * FROM request_log ORDER BY id")]


class SteppingClock:
    """Each reading is a quarter of a second after the last."""

    now = 0.0

    def __call__(self) -> float:
        self.now += 0.25
        return self.now


def test_an_answer_writes_one_metadata_log(instance: Path, store_path: Path) -> None:
    change_settings(instance, prices={MODEL: {"input_per_mtok": 1, "output_per_mtok": 2}})
    model = RecordingFakeChatModel(replies=["Go."], usage=(1000, 100))
    client = make_client(
        model, instance, store=SqliteStore(store_path), now=lambda: NOW, clock=SteppingClock()
    )

    ask(client, TURNS)

    [entry] = logs(store_path)
    assert entry.pop("latency_ms") > 0
    assert entry.pop("cost_usd") == pytest.approx(0.0024)
    assert entry == {
        "id": 1,
        "time": "2026-12-22T09:30:00+00:00",
        "kind": "answered",
        "context_mode": "stuff",
        "guard_result": "on_topic",
        "input_tokens": 2000,
        "output_tokens": 200,
    }


def test_the_log_names_the_context_mode_that_auto_chose(instance: Path, store_path: Path) -> None:
    change_settings(instance, context_mode="auto", stuffing_threshold_tokens=1)
    model = RecordingFakeChatModel(replies=["Go."])
    client = make_client(
        model,
        instance,
        store=SqliteStore(store_path),
        embeddings=RecordingFakeEmbeddings(),
        cache_dir=store_path.parent / "cache",
    )

    ask(client, TURNS)

    assert [row["context_mode"] for row in logs(store_path)] == ["rag"]


def test_every_outcome_is_logged_with_its_kind(instance: Path, store_path: Path) -> None:
    change_settings(instance, limits={"messages_per_minute": 4, "daily_budget_usd": 0.01})
    model = RecordingFakeChatModel(replies=[], labels=["injection"], usage=(100_000, 0))
    client = make_client(model, instance, store=SqliteStore(store_path))

    for _ in range(5):
        ask(client, TURNS)

    rows = [(row["kind"], row["guard_result"], row["context_mode"]) for row in logs(store_path)]
    assert rows == [
        ("declined", "injection", None),
        ("resting", None, None),
        ("resting", None, None),
        ("resting", None, None),
        ("rate_limited", None, None),
    ]


def test_a_failed_reply_is_logged_as_an_error(store_path: Path) -> None:
    model = RecordingFakeChatModel(replies=["Go and Python."], break_after=0)
    client = make_client(model, store=SqliteStore(store_path))

    ask(client, TURNS)

    [entry] = logs(store_path)
    assert (entry["kind"], entry["guard_result"]) == ("error", "on_topic")


@pytest.mark.parametrize(
    "request_options",
    [
        {"json": {"turns": [{"role": "visitor", "content": "a" * 501}]}},
        {"json": {"turns": []}},
        {"content": "not json"},
        {"content": "a" * 300_000},
    ],
)
def test_a_rejected_request_is_logged_without_any_cost(
    fake_model: RecordingFakeChatModel, store_path: Path, request_options: dict[str, Any]
) -> None:
    client = make_client(fake_model, store=SqliteStore(store_path))

    assert client.post("/chat", **request_options).status_code in (413, 422)

    [entry] = logs(store_path)
    assert (entry["kind"], entry["cost_usd"], entry["input_tokens"]) == ("rejected", 0, 0)


def test_a_visitor_who_leaves_early_is_logged_as_interrupted(
    instance: Path, store_path: Path
) -> None:
    model = RecordingFakeChatModel(replies=["word " * 500])
    app = create_app(instance, SqliteStore(store_path), env=SECRET_ENV, chat_model=model)

    asyncio.run(leave_after_first_text(app))

    [entry] = logs(store_path)
    assert entry["kind"] == "interrupted"
    assert entry["cost_usd"] > 0


def test_leaving_early_cannot_hide_a_message_that_is_dense_in_tokens(
    instance: Path, store_path: Path
) -> None:
    model = RecordingFakeChatModel(replies=["word " * 500])
    app = create_app(instance, SqliteStore(store_path), env=SECRET_ENV, chat_model=model)

    asyncio.run(leave_after_first_text(app, content="\U00012000" * 500))

    # A token holds at least one byte: 500 characters of 4 bytes, sent in both calls.
    [entry] = logs(store_path)
    assert entry["input_tokens"] >= 4000


def test_only_chat_requests_are_logged(store_path: Path) -> None:
    client = make_client(RecordingFakeChatModel(replies=[]), store=SqliteStore(store_path))

    client.get("/config")
    client.get("/chat")

    assert logs(store_path) == []


def test_no_message_text_is_stored(store_path: Path) -> None:
    replies = ["Mostly zebra-reply.", "It broke-reply."]
    model = RecordingFakeChatModel(replies=replies, labels=["on_topic", "off_topic"])
    client = make_client(model, store=SqliteStore(store_path))

    for question in ("zebra-question?", "another zebra-question?"):
        ask(client, [{"role": "visitor", "content": question}])
    client.post("/chat", json={"turns": [{"role": "visitor", "content": "zebra-question" * 99}]})

    assert len(logs(store_path)) == 3
    stored = b"".join(path.read_bytes() for path in store_path.parent.glob("lulu.db*"))
    assert b"answered" in stored
    assert b"zebra" not in stored
