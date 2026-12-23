"""HTTP API: the chat endpoint and the public settings endpoint."""

import logging
import os
import time
from collections.abc import AsyncIterable, Awaitable, Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal

import httpx2
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.sse import EventSourceResponse, ServerSentEvent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, SystemMessage
from langgraph.graph.state import CompiledStateGraph

from ..answering.context_mode import choose_context_mode
from ..answering.graph import GENERATE, ReplyKind, build_graph, reply_kind
from ..answering.model import build_chat_model
from ..answering.prompt import answer_message, format_knowledge_base, largest_retrieval
from ..answering.unknown import split_visible
from ..answering.usage import build_cost_estimate
from ..knowledge.embeddings import ChunkEmbeddings
from ..knowledge.notes import Note, load_knowledge_base
from ..knowledge.search_index import SearchIndex, build_search_index
from ..settings import Settings, load_secrets, load_settings
from ..storage.budget import Budget
from ..storage.request_log import (
    CHAT_PATH,
    RequestLogMiddleware,
    RequestRecord,
    regular_cleanup,
)
from ..storage.store import Store
from .chat_request import (
    CONVERSATION_HEADER,
    MAX_BODY_BYTES,
    BadConversationId,
    ChatRequest,
    MessageTooLong,
    read_conversation_id,
)
from .protection import TURNSTILE_HEADER, build_protection

logger = logging.getLogger(__name__)

ERROR_MESSAGE = "Oops, something went wrong. Please try again."
RATE_LIMITED_MESSAGE = "You've sent too many messages. Please wait a minute and try again."
UNKNOWN_MESSAGE = "I don't know."  # used only when the model sends the bare signal

DEFAULT_CACHE = "cache"  # folder for the search index and the embedding model

BlockedKind = Literal["rate_limited", "resting"]
DoneKind = ReplyKind | Literal["error"] | BlockedKind


def _done(kind: DoneKind, **extra: object) -> ServerSentEvent:
    return ServerSentEvent(event="done", data={"kind": kind, **extra})


def _text(text: str) -> ServerSentEvent:
    return ServerSentEvent(event="text", data={"text": text})


def _ending(settings: Settings, final_state: dict) -> list[ServerSentEvent]:
    """The events that close a reply once the graph has finished without an error."""
    kind = reply_kind(final_state)
    if kind == "declined":
        return [
            _text(settings.decline_message),
            _done(kind, suggested_questions=settings.suggested_questions),
        ]
    if kind == "unknown":
        contact_link = _text(f"\n\n[{settings.contact.label}]({settings.contact.url})")
        fallback = [] if final_state["answer"] else [_text(UNKNOWN_MESSAGE)]
        return [*fallback, contact_link, _done(kind)]
    return [_done(kind)]


async def _answer(
    graph: CompiledStateGraph, settings: Settings, turns: list[BaseMessage], record: RequestRecord
) -> AsyncIterable[ServerSentEvent]:
    """Run the graph and stream its reply as events."""
    state = {"turns": turns}
    final_state: dict = {}
    held = ""  # may be the start of the unknown signal, so not streamed yet
    has_streamed = False
    try:
        async for part in graph.astream(
            state, {"callbacks": [record.meter]}, stream_mode=["messages", "values"], version="v2"
        ):
            if part["type"] == "values":
                final_state = part["data"]
                record.guard_result = final_state.get("guard_label")
                record.context_mode = final_state.get("context_mode")
                continue
            if part["type"] != "messages":
                continue
            chunk, metadata = part["data"]
            if metadata.get("langgraph_node") != GENERATE:
                continue
            visible, held = split_visible(held + chunk.text)
            if visible:
                has_streamed = True
                yield _text(visible)
    except Exception:
        logger.exception("chat request failed")
        yield _text(f"\n\n{ERROR_MESSAGE}" if has_streamed else ERROR_MESSAGE)
        yield _done("error")
        return
    if held:
        yield _text(held)
    for event in _ending(settings, final_state):
        yield event


async def _short_validation_error(request: Request, error: Exception) -> JSONResponse:
    """FastAPI's default 422 body echoes the whole input back."""
    assert isinstance(error, RequestValidationError)
    first = error.errors()[0]
    where = ".".join(str(part) for part in first["loc"])
    message = first["msg"].removeprefix("Value error, ")
    return JSONResponse({"detail": f"{where}: {message}"}, status_code=422)


def _build_accepted_turns(
    settings: Settings,
    budget: Budget,
    cost_estimate: Callable[[list[BaseMessage]], float],
    protect: Callable[[Request], Awaitable[bool]],
) -> Callable[..., Awaitable[list[BaseMessage] | BlockedKind]]:
    async def accepted_turns(
        request: Request, body: ChatRequest, is_rate_limited: Annotated[bool, Depends(protect)]
    ) -> list[BaseMessage] | BlockedKind:
        """The turns for the model, or why the model must not be called."""
        if is_rate_limited:
            return "rate_limited"
        record: RequestRecord = request.state.record
        try:
            record.conversation_id = read_conversation_id(request.headers, settings)
            turns = body.to_messages(settings.limits)
        except BadConversationId as error:
            raise HTTPException(422, str(error)) from None
        except MessageTooLong as error:
            raise HTTPException(413, str(error)) from None
        record.message = turns[-1].text
        cost = cost_estimate(turns)
        if not budget.reserve(record.day, cost):
            return "resting"
        record.reserved_usd = cost
        return turns

    return accepted_turns


def _open_context(
    settings: Settings,
    notes: tuple[Note, ...],
    cache_dir: Path,
    embeddings: ChunkEmbeddings | None,
) -> tuple[SearchIndex | None, SystemMessage]:
    """The search index if the mode is Retrieval, and the largest prompt an answer can need."""
    knowledge_base = format_knowledge_base(notes)
    choice = choose_context_mode(settings, knowledge_base)
    logger.info("%s", choice)
    if choice.mode == "stuff":
        return None, answer_message(settings, "stuff", knowledge_base)
    search_index, report = build_search_index(notes, cache_dir, embeddings)
    logger.info("search index ready: %s", report)
    largest_context = largest_retrieval(report.chunks, settings.retrieval_k)
    return search_index, answer_message(settings, "rag", largest_context)


def create_app(
    instance_dir: Path,
    store: Store,
    env: Mapping[str, str] = os.environ,
    chat_model: BaseChatModel | None = None,
    embeddings: ChunkEmbeddings | None = None,
    cache_dir: Path = Path(DEFAULT_CACHE),
    clock: Callable[[], float] = time.monotonic,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
    turnstile_transport: httpx2.AsyncBaseTransport | None = None,
) -> FastAPI:
    settings = load_settings(instance_dir)
    secrets = load_secrets(settings, env)
    notes = load_knowledge_base(instance_dir / settings.knowledge_base)
    search_index, largest_prompt = _open_context(settings, notes, cache_dir, embeddings)
    model = chat_model or build_chat_model(settings, secrets)
    graph = build_graph(settings, notes, search_index, model)
    protect = build_protection(settings, secrets, clock, turnstile_transport)
    budget = Budget(store, settings.limits.daily_budget_usd)
    cost_estimate = build_cost_estimate(settings, largest_prompt)
    accepted_turns = _build_accepted_turns(settings, budget, cost_estimate, protect)
    app = FastAPI(title="lulu", lifespan=regular_cleanup(store, settings, now))
    app.add_exception_handler(RequestValidationError, _short_validation_error)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", TURNSTILE_HEADER, CONVERSATION_HEADER],
    )
    app.add_middleware(
        RequestLogMiddleware,
        settings=settings,
        budget=budget,
        store=store,
        now=now,
        clock=clock,
    )

    @app.get("/config")
    def public_settings() -> dict:
        return settings.public()

    @app.post(CHAT_PATH, response_class=EventSourceResponse, max_body_size=MAX_BODY_BYTES)
    async def chat(
        request: Request,
        turns: Annotated[list[BaseMessage] | BlockedKind, Depends(accepted_turns)],
    ) -> AsyncIterable[ServerSentEvent]:
        record: RequestRecord = request.state.record
        if isinstance(turns, str):
            record.kind = turns
            record.reply = settings.resting_message if turns == "resting" else RATE_LIMITED_MESSAGE
            yield _text(record.reply)
            yield _done(turns)
            return
        record.kind = "interrupted"  # stays so if the Visitor leaves before the done event
        async for event in _answer(graph, settings, turns, record):
            if event.event == "done":
                record.kind = event.data["kind"]
            else:
                record.reply += event.data["text"]
            yield event

    return app
