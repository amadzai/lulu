import asyncio
import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx2
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from lulu.api.app import create_app
from lulu.settings import SettingsError
from lulu.storage.store import LogEntry, SqliteStore

from .conftest import SECRET_ENV, change_settings, make_client, token_price
from .fakes import ProviderHttpError, RecordingFakeChatModel, RecordingFakeEmbeddings
from .sse import ask, parse_events

MODEL = "claude-haiku-5-5"
TURNS = [{"role": "visitor", "content": "Which languages does Test Owner use?"}]
RESTING = [
    ("text", {"text": "Resting until tomorrow."}),
    ("done", {"kind": "resting"}),
]


def set_budget(instance: Path, usd: float, **price: Any) -> None:
    change_settings(
        instance,
        resting_message="Resting until tomorrow.",
        limits={"daily_budget_usd": usd},
        prices={MODEL: {**token_price(1, 2), **price}},
    )


def kinds(client: TestClient, count: int) -> list[str]:
    return [ask(client, TURNS)[-1][1]["kind"] for _ in range(count)]


def test_past_the_daily_budget_the_chat_rests_without_calling_the_model(instance: Path) -> None:
    set_budget(instance, usd=1)
    # Each call costs 0.1 + 0.1 dollars and a message makes two calls, so three pass the cap.
    model = RecordingFakeChatModel(replies=["Go."] * 9, usage=(100_000, 50_000))
    client = make_client(model, instance)

    assert kinds(client, 3) == ["answered"] * 3
    assert ask(client, TURNS) == RESTING
    assert len(model.classifier_calls) == 3
    assert len(model.calls) == 3


def test_a_declined_message_spends_only_the_classifier_call(instance: Path) -> None:
    set_budget(instance, usd=0.5)
    model = RecordingFakeChatModel(replies=[], labels=[*["off_topic"] * 9], usage=(100_000, 50_000))

    assert kinds(make_client(model, instance), 4) == ["declined"] * 3 + ["resting"]


def test_a_long_prompt_is_priced_at_its_own_rate(instance: Path) -> None:
    long_prompt = {"above_tokens": 100_000, **token_price(5, 10)}
    set_budget(instance, usd=1, long_prompt=long_prompt)
    at_threshold = RecordingFakeChatModel(replies=["Go."] * 9, usage=(100_000, 0))
    above = RecordingFakeChatModel(replies=["Go."] * 9, usage=(100_001, 0))

    assert kinds(make_client(at_threshold, instance), 5) == ["answered"] * 5
    assert kinds(make_client(above, instance), 2) == ["answered", "resting"]


def test_the_budget_starts_again_on_a_new_utc_day(instance: Path) -> None:
    set_budget(instance, usd=0.1)
    times = iter(
        [
            datetime(2026, 12, 22, 23, 58, tzinfo=UTC),
            datetime(2026, 12, 22, 23, 59, tzinfo=UTC),
            datetime(2026, 12, 23, 0, 0, tzinfo=UTC),
        ]
    )
    model = RecordingFakeChatModel(replies=["Go."] * 9, usage=(100_000, 50_000))
    client = make_client(model, instance, now=lambda: next(times))

    assert kinds(client, 3) == ["answered", "resting", "answered"]


def test_the_spend_survives_a_restart(instance: Path, tmp_path: Path) -> None:
    set_budget(instance, usd=0.1)
    model = RecordingFakeChatModel(replies=["Go."] * 9, usage=(100_000, 50_000))
    path = tmp_path / "data" / "lulu.db"

    assert kinds(make_client(model, instance, store=SqliteStore(path)), 1) == ["answered"]
    assert kinds(make_client(model, instance, store=SqliteStore(path)), 1) == ["resting"]


def test_a_provider_that_reports_no_usage_still_spends_the_budget(instance: Path) -> None:
    set_budget(instance, usd=1, output_per_mtok=10_000)
    client = make_client(RecordingFakeChatModel(replies=["Go."] * 9), instance)

    assert kinds(client, 2) == ["answered", "resting"]


@pytest.mark.parametrize(
    ("break_after", "error", "next_kind"),
    [
        (0, ProviderHttpError(), "error"),  # refused outright, so not billed
        (0, TimeoutError(), "resting"),  # the provider may have done the work
        (2, ProviderHttpError(), "resting"),
    ],
)
def test_a_failed_reply_is_free_only_when_the_provider_refused_it(
    instance: Path, break_after: int, error: Exception, next_kind: str
) -> None:
    # A whole reply costs about 0.04 dollars; an interrupted one is assumed to cost 4.
    set_budget(instance, usd=1, output_per_mtok=10_000)
    model = RecordingFakeChatModel(
        replies=["Mostly Go and Python."] * 9,
        usage=(1, 2),
        break_after=break_after,
        break_error=error,
    )

    assert kinds(make_client(model, instance), 2) == ["error", next_kind]


async def leave_after_first_text(app: FastAPI, content: str = "Which languages?") -> None:
    """Post one message, then disconnect as soon as the reply starts."""
    has_text = asyncio.Event()
    turns = {"turns": [{"role": "visitor", "content": content}]}
    body = [{"type": "http.request", "body": json.dumps(turns).encode()}]

    async def receive() -> dict:
        if body:
            return body.pop()
        await has_text.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict) -> None:
        if b"event: text" in message.get("body", b""):
            has_text.set()
            await asyncio.sleep(0)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "method": "POST",
        "path": "/chat",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
        "client": ("203.0.113.1", 1),
    }
    await app(scope, receive, send)  # type: ignore[arg-type]


def test_a_visitor_who_leaves_early_still_spends_the_budget(instance: Path) -> None:
    set_budget(instance, usd=1, output_per_mtok=10_000)
    model = RecordingFakeChatModel(replies=["word " * 500] * 2, usage=(1, 2))
    app = create_app(instance, SqliteStore(":memory:"), env=SECRET_ENV, chat_model=model)

    asyncio.run(leave_after_first_text(app))

    assert kinds(TestClient(app), 1) == ["resting"]


async def kinds_with_one_request_held_open(app: FastAPI, gate: threading.Event) -> list[str]:
    """The kinds of: a request sent while another runs, that other one, and a later one."""

    async def kind() -> str:
        response = await client.post("/chat", json={"turns": TURNS})
        return parse_events(response.text)[-1][1]["kind"]

    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        running = asyncio.create_task(kind())
        await asyncio.sleep(0.2)  # long enough to be accepted and reach the gate
        during = await kind()
        gate.set()
        return [during, await running, await kind()]


def test_a_running_request_reserves_its_cost_until_it_ends(instance: Path) -> None:
    # A request may cost up to 8 dollars, but these really cost about 0.04.
    set_budget(instance, usd=1, output_per_mtok=10_000)
    gate = threading.Event()
    model = RecordingFakeChatModel(replies=["Go."] * 9, usage=(1, 2), gate=gate)
    app = create_app(instance, SqliteStore(":memory:"), env=SECRET_ENV, chat_model=model)

    kinds_seen = asyncio.run(kinds_with_one_request_held_open(app, gate))

    assert kinds_seen == ["resting", "answered", "answered"]


class BriefGate(threading.Event):
    """Opens by itself, for a test where both requests are let in."""

    def wait(self, timeout: float | None = None) -> bool:
        return super().wait(0.5)


@pytest.mark.parametrize(("context_mode", "during"), [("stuff", "resting"), ("rag", "answered")])
def test_a_retrieval_request_reserves_only_the_chunks_it_may_send(
    instance: Path, tmp_path: Path, context_mode: str, during: str
) -> None:
    for number in range(100):
        text = f"# Topic {number}\n\n{'word ' * 250}\n"
        (instance / "notes" / f"note{number}.md").write_text(text)
    # Sending the whole Knowledge base costs about 0.06 dollars, and one chunk about 0.0006.
    set_budget(instance, usd=0.01, output_per_mtok=0)
    change_settings(instance, context_mode=context_mode, retrieval_k=1)
    gate = BriefGate()
    app = create_app(
        instance,
        SqliteStore(":memory:"),
        env=SECRET_ENV,
        chat_model=RecordingFakeChatModel(replies=["Go."] * 9, usage=(1, 2), gate=gate),
        embeddings=RecordingFakeEmbeddings(),
        cache_dir=tmp_path / "cache",
    )

    assert asyncio.run(kinds_with_one_request_held_open(app, gate))[0] == during


class FullDiskStore(SqliteStore):
    def add_request(self, entry: LogEntry) -> None:
        raise OSError("disk full")


def test_spend_still_counts_when_the_store_cannot_save_it(
    instance: Path, caplog: pytest.LogCaptureFixture
) -> None:
    set_budget(instance, usd=0.3)
    model = RecordingFakeChatModel(replies=["Go."] * 9, usage=(100_000, 50_000))
    client = make_client(model, instance, store=FullDiskStore(":memory:"))

    assert kinds(client, 3) == ["answered", "resting", "resting"]
    assert "disk full" in caplog.text


def test_startup_fails_when_the_model_has_no_price(instance: Path) -> None:
    change_settings(instance, prices={"another-model": token_price(1, 2)})

    with pytest.raises(SettingsError, match=f"prices.*{MODEL}"):
        create_app(instance, SqliteStore(":memory:"), env=SECRET_ENV)


def test_startup_fails_when_the_store_cannot_be_opened(tmp_path: Path) -> None:
    (tmp_path / "file").write_text("not a folder")

    with pytest.raises(SettingsError, match="Cannot open the store"):
        SqliteStore(tmp_path / "file" / "lulu.db")


@pytest.mark.parametrize(
    ("input_tokens", "cache_write_name", "usd"),
    [
        # The classifier's 100,000 at 1 dollar, then the answer's 10,000 at 1 dollar,
        # 60,000 written at 2 and 30,000 read at 0.50.
        (100_000, "cache_creation", 0.245),
        (100_000, "ephemeral_5m_input_tokens", 0.245),
        # One token more, at ten times the price: cached tokens count as length.
        (100_001, "cache_creation", 2.45002),
    ],
)
def test_cached_tokens_are_priced_at_their_own_rates(
    instance: Path, tmp_path: Path, input_tokens: int, cache_write_name: str, usd: float
) -> None:
    prices = {
        "input_per_mtok": 1,
        "output_per_mtok": 0,
        "cache_write_per_mtok": 2,
        "cache_read_per_mtok": 0.5,
    }
    long_prompt = {"above_tokens": 100_000, **{name: usd * 10 for name, usd in prices.items()}}
    change_settings(instance, prices={MODEL: {**prices, "long_prompt": long_prompt}})
    model = RecordingFakeChatModel(
        replies=["Go."],
        usage=(input_tokens, 0),
        cached=(60_000, 30_000),
        cache_write_name=cache_write_name,
    )
    store = SqliteStore(tmp_path / "lulu.db")
    now = datetime(2026, 12, 24, tzinfo=UTC)

    ask(make_client(model, instance, store=store, now=lambda: now), TURNS)

    assert store.spent_on(now.date()) == pytest.approx(usd)


@pytest.mark.parametrize(("prompt_caching", "second"), [(True, "resting"), (False, "answered")])
def test_a_marked_prompt_is_assumed_to_be_written_to_the_cache(
    instance: Path, prompt_caching: bool, second: str
) -> None:
    # The provider reports no usage, so only the estimate can use the budget up.
    set_budget(instance, usd=1, cache_write_per_mtok=10_000)
    change_settings(instance, prompt_caching=prompt_caching)
    client = make_client(RecordingFakeChatModel(replies=["Go."] * 9), instance)

    assert kinds(client, 2) == ["answered", second]


def test_a_running_request_reserves_the_price_of_a_cache_write(instance: Path) -> None:
    set_budget(instance, usd=1, cache_write_per_mtok=10_000)
    gate = threading.Event()
    model = RecordingFakeChatModel(replies=["Go."] * 9, usage=(1, 2), gate=gate)
    app = create_app(instance, SqliteStore(":memory:"), env=SECRET_ENV, chat_model=model)

    kinds_seen = asyncio.run(kinds_with_one_request_held_open(app, gate))

    assert kinds_seen == ["resting", "answered", "answered"]
