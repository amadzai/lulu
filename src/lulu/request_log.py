"""Records each chat request once it is over, however it ended."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime

from starlette.types import ASGIApp, Receive, Scope, Send

from .budget import Budget
from .settings import Settings
from .store import LogEntry
from .usage import UsageMeter

CHAT_PATH = "/chat"


@dataclass
class RequestRecord:
    """What the chat endpoint learns about its request, filled in as the request runs."""

    day: date  # the UTC day whose budget pays for this request
    meter: UsageMeter
    reserved_usd: float = 0.0
    kind: str = "rejected"  # until the endpoint starts a reply
    guard_result: str | None = None
    context_mode: str | None = None


class RequestLogMiddleware:
    """Writes the metadata log and the spend, even after a rejection or a disconnect."""

    def __init__(
        self,
        app: ASGIApp,
        settings: Settings,
        budget: Budget,
        now: Callable[[], datetime],
        clock: Callable[[], float],
    ) -> None:
        self._app = app
        self._settings = settings
        self._budget = budget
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
            await self._app({**scope, "state": state}, receive, send)
        finally:
            latency_ms = round((self._clock() - started) * 1000)
            self._budget.settle(_log_entry(record, time, latency_ms), record.reserved_usd)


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
