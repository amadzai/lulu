"""Records each chat request once it is over, however it ended."""

import asyncio
import logging
from collections.abc import AsyncGenerator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

from langsmith import tracing_context
from starlette.types import ASGIApp, Receive, Scope, Send

from ..answering.usage import UsageMeter
from ..settings import Settings
from .budget import Budget
from .store import LogEntry, SavedMessage, Store

logger = logging.getLogger(__name__)

CHAT_PATH = "/chat"
UNANSWERED_KINDS = ("unknown", "declined")
CLEANUP_INTERVAL_S = 3600


@dataclass
class RequestRecord:
    """What the chat endpoint learns about its request, filled in as the request runs."""

    day: date  # the UTC day whose budget pays for this request
    meter: UsageMeter
    reserved_usd: float = 0.0
    kind: str = "rejected"  # until the endpoint starts a reply
    guard_result: str | None = None
    context_mode: str | None = None
    message: str | None = None  # stays None for a request that protection turned away
    reply: str = ""
    conversation_id: str | None = None


def _delete_expired(store: Store, settings: Settings, time: datetime) -> None:
    try:
        store.delete_logs_before(time - timedelta(days=settings.log_retention_days))
    except Exception:
        logger.exception("could not delete old logs from the store")


def regular_cleanup(
    store: Store, settings: Settings, now: Callable[[], datetime]
) -> Callable[[object], AbstractAsyncContextManager[None]]:
    """An app lifespan that deletes old logs at startup, then also while no Visitor comes."""

    async def repeat() -> None:
        while True:
            _delete_expired(store, settings, now().astimezone(UTC))
            await asyncio.sleep(CLEANUP_INTERVAL_S)

    @asynccontextmanager
    async def lifespan(_app: object) -> AsyncGenerator[None]:
        task = asyncio.create_task(repeat())
        yield
        task.cancel()

    return lifespan


class RequestLogMiddleware:
    """Writes the logs and the spend, even after a rejection or a disconnect."""

    def __init__(
        self,
        app: ASGIApp,
        settings: Settings,
        budget: Budget,
        store: Store,
        now: Callable[[], datetime],
        clock: Callable[[], float],
    ) -> None:
        self._app = app
        self._settings = settings
        self._budget = budget
        self._store = store
        self._now = now
        self._clock = clock

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or (scope["method"], scope["path"]) != ("POST", CHAT_PATH):
            await self._app(scope, receive, send)
            return
        time = self._now().astimezone(UTC)
        started = self._clock()
        record = RequestRecord(day=time.date(), meter=UsageMeter(self._settings))
        state = {**scope.get("state", {}), "record": record}
        try:
            # Set either way, so that LangSmith's own environment variable cannot turn it on.
            with tracing_context(enabled=self._settings.langsmith_tracing):
                await self._app({**scope, "state": state}, receive, send)
        finally:
            latency_ms = round((self._clock() - started) * 1000)
            self._budget.settle(_log_entry(record, time, latency_ms), record.reserved_usd)
            self._save_message(record, time)
            _delete_expired(self._store, self._settings, time)

    def _save_message(self, record: RequestRecord, time: datetime) -> None:
        mode = self._settings.message_logging
        is_wanted = mode == "all" or (mode == "unanswered" and record.kind in UNANSWERED_KINDS)
        if record.message is None or not is_wanted:
            return
        saved = SavedMessage(
            time, record.conversation_id, record.kind, record.message, record.reply
        )
        try:
            self._store.save_message(saved)
        except Exception:
            logger.exception("could not save a message to the store")


def _log_entry(record: RequestRecord, time: datetime, latency_ms: int) -> LogEntry:
    tokens = record.meter.tokens
    return LogEntry(
        time=time,
        kind=record.kind,
        guard_result=record.guard_result,
        context_mode=record.context_mode,
        input_tokens=tokens.input,
        output_tokens=tokens.output,
        cost_usd=record.meter.cost_usd,
        latency_ms=latency_ms,
    )
