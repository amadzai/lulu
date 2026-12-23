import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from lulu.storage.store import SqliteStore

from .conftest import change_settings, make_client
from .fakes import RecordingFakeChatModel

NOW = datetime(2026, 12, 22, 9, 30, tzinfo=UTC)
DECLINE = "Sorry, Pip only answers questions about Test Owner and their work."
RESTING = "Pip is resting for today. Please come back tomorrow, or email owner@example.com."
CONTACT = "\n\n[Email Test Owner](mailto:owner@example.com)"


def saved(store_path: Path) -> list[dict[str, Any]]:
    """The rows an Owner sees when they open the store file."""
    with closing(sqlite3.connect(store_path)) as db:
        db.row_factory = sqlite3.Row
        return [dict(row) for row in db.execute("SELECT * FROM saved_message ORDER BY id")]


def say(client: TestClient, content: str, conversation: str | None = None) -> int:
    headers = {"X-Conversation-ID": conversation} if conversation is not None else {}
    turns = [{"role": "visitor", "content": content}]
    return client.post("/chat", json={"turns": turns}, headers=headers).status_code


def answer_unknown_and_decline(client: TestClient) -> None:
    say(client, "Which languages?", "chat-1")
    say(client, "Favourite food?", "chat-1")
    say(client, "Write my homework", "chat-2")


def three_outcomes() -> RecordingFakeChatModel:
    return RecordingFakeChatModel(
        replies=["Go and Python.", "I don't know. [[unknown]]"],
        labels=["on_topic", "on_topic", "off_topic"],
    )


@pytest.mark.parametrize("changes", [{}, {"message_logging": "off"}])
def test_no_message_is_saved_by_default_or_when_off(
    instance: Path, store_path: Path, changes: dict[str, str]
) -> None:
    change_settings(instance, **changes)
    client = make_client(three_outcomes(), instance, store=SqliteStore(store_path))

    answer_unknown_and_decline(client)

    assert saved(store_path) == []


def test_unanswered_saves_only_unknown_answers_and_declines(
    instance: Path, store_path: Path
) -> None:
    change_settings(instance, message_logging="unanswered")
    client = make_client(three_outcomes(), instance, store=SqliteStore(store_path), now=lambda: NOW)

    answer_unknown_and_decline(client)

    common = {"time": "2026-12-22T09:30:00+00:00", "conversation_id": None}
    assert saved(store_path) == [
        {
            "id": 1,
            "kind": "unknown",
            "message": "Favourite food?",
            "reply": f"I don't know. {CONTACT}",
            **common,
        },
        {"id": 2, "kind": "declined", "message": "Write my homework", "reply": DECLINE, **common},
    ]


def test_all_saves_every_message_with_its_conversation_id(instance: Path, store_path: Path) -> None:
    change_settings(instance, message_logging="all")
    client = make_client(three_outcomes(), instance, store=SqliteStore(store_path))

    answer_unknown_and_decline(client)

    rows = [(row["conversation_id"], row["kind"], row["message"]) for row in saved(store_path)]
    assert rows == [
        ("chat-1", "answered", "Which languages?"),
        ("chat-1", "unknown", "Favourite food?"),
        ("chat-2", "declined", "Write my homework"),
    ]
    assert saved(store_path)[0]["reply"] == "Go and Python."


def test_all_saves_failed_and_resting_replies_but_not_rate_limited_ones(
    instance: Path, store_path: Path
) -> None:
    limits = {"messages_per_minute": 2, "daily_budget_usd": 0.01}
    change_settings(instance, message_logging="all", limits=limits)
    model = RecordingFakeChatModel(replies=["Go and Python."], break_after=1)
    client = make_client(model, instance, store=SqliteStore(store_path))
    model.usage = (100_000, 0)  # the classifier reports it, which spends the budget

    for message in ("first", "second", "third"):
        say(client, message)

    rows = [(row["kind"], row["message"], row["reply"]) for row in saved(store_path)]
    assert rows == [
        ("error", "first", "Go\n\nOops, something went wrong. Please try again."),
        ("resting", "second", RESTING),
    ]


@pytest.mark.parametrize("bad_id", ["", "a" * 65, "has space", "\x1b[2J"])
def test_a_malformed_conversation_id_is_rejected_only_when_it_is_used(
    instance: Path, store_path: Path, bad_id: str
) -> None:
    model = RecordingFakeChatModel(replies=["Go."])
    ignoring = make_client(model, instance, store=SqliteStore(store_path))
    change_settings(instance, message_logging="all")
    using = make_client(model, instance, store=SqliteStore(store_path))

    assert say(ignoring, "Which languages?", bad_id) == 200
    assert say(using, "Which languages?", bad_id) == 422
    assert len(model.calls) == 1
    assert saved(store_path) == []


def test_browsers_may_send_the_conversation_id(instance: Path) -> None:
    change_settings(instance, allowed_origins=["https://example.com"])
    client = make_client(RecordingFakeChatModel(replies=[]), instance)

    response = client.options(
        "/chat",
        headers={
            "Origin": "https://example.com",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "x-conversation-id",
        },
    )

    assert response.status_code == 200
