"""HTTP API: the chat endpoint and the public settings endpoint."""

import logging
import os
from collections.abc import AsyncIterable, Mapping
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI
from fastapi.sse import EventSourceResponse, ServerSentEvent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from pydantic import BaseModel, Field, StringConstraints, model_validator

from .graph import GENERATE, build_graph, is_declined
from .knowledge import load_knowledge_base
from .model import build_chat_model
from .settings import Settings, load_secrets, load_settings
from .unknown import split_visible

logger = logging.getLogger(__name__)

ERROR_MESSAGE = "Sorry, something went wrong. Please try again."
UNKNOWN_MESSAGE = "I don't know."  # used only when the model sends the bare signal

DoneKind = Literal["answered", "unknown", "declined", "error"]


class Turn(BaseModel):
    role: Literal["visitor", "assistant"]
    content: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

    def to_message(self) -> BaseMessage:
        if self.role == "visitor":
            return HumanMessage(self.content)
        return AIMessage(self.content)


class ChatRequest(BaseModel):
    turns: list[Turn] = Field(min_length=1)

    @model_validator(mode="after")
    def _ends_with_visitor(self) -> "ChatRequest":
        if self.turns[-1].role != "visitor":
            raise ValueError("the last turn must be from the visitor")
        return self


def _done(kind: DoneKind, **extra: object) -> ServerSentEvent:
    return ServerSentEvent(event="done", data={"kind": kind, **extra})


def _text(text: str) -> ServerSentEvent:
    return ServerSentEvent(event="text", data={"text": text})


def _ending(settings: Settings, final_state: dict) -> list[ServerSentEvent]:
    """The events that close a reply once the graph has finished without an error."""
    if is_declined(final_state):
        return [
            _text(settings.decline_message),
            _done("declined", suggested_questions=settings.suggested_questions),
        ]
    if final_state["is_unknown"]:
        contact_link = _text(f"\n\n[{settings.contact.label}]({settings.contact.url})")
        fallback = [] if final_state["answer"] else [_text(UNKNOWN_MESSAGE)]
        return [*fallback, contact_link, _done("unknown")]
    return [_done("answered")]


def create_app(
    instance_dir: Path,
    env: Mapping[str, str] = os.environ,
    chat_model: BaseChatModel | None = None,
) -> FastAPI:
    settings = load_settings(instance_dir)
    secrets = load_secrets(settings, env)
    notes = load_knowledge_base(instance_dir / settings.knowledge_base)
    graph = build_graph(settings, notes, chat_model or build_chat_model(settings, secrets))
    app = FastAPI(title="lulu")

    @app.get("/config")
    def public_settings() -> dict:
        return settings.public()

    @app.post("/chat", response_class=EventSourceResponse)
    async def chat(request: ChatRequest) -> AsyncIterable[ServerSentEvent]:
        state = {"turns": [turn.to_message() for turn in request.turns]}
        final_state: dict = {}
        held = ""  # may be the start of the unknown signal, so not streamed yet
        has_streamed = False
        try:
            async for part in graph.astream(
                state, stream_mode=["messages", "values"], version="v2"
            ):
                if part["type"] == "values":
                    final_state = part["data"]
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

    return app
