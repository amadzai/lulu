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
from .settings import load_secrets, load_settings

logger = logging.getLogger(__name__)

ERROR_MESSAGE = "Sorry, something went wrong. Please try again."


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


def _done(kind: str, **extra: object) -> ServerSentEvent:
    return ServerSentEvent(event="done", data={"kind": kind, **extra})


def _text(text: str) -> ServerSentEvent:
    return ServerSentEvent(event="text", data={"text": text})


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
                if metadata.get("langgraph_node") == GENERATE and chunk.text:
                    yield _text(chunk.text)
        except Exception:
            logger.exception("chat request failed")
            yield _text(ERROR_MESSAGE)
            yield _done("error")
            return
        if is_declined(final_state):
            yield _text(settings.decline_message)
            yield _done("declined", suggested_questions=settings.suggested_questions)
            return
        yield _done("answered")

    return app
