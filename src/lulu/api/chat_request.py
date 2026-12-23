"""The chat request, and the caps that bound what reaches the model."""

import re
from collections.abc import Mapping
from typing import Annotated, Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from pydantic import BaseModel, Field, StringConstraints, model_validator

from ..settings import Limits, Settings

MAX_BODY_BYTES = 256 * 1024
CONVERSATION_HEADER = "X-Conversation-ID"
MAX_CHARS_PER_TOKEN = 8  # generous, so a real reply sent back is not cut


class MessageTooLong(Exception):
    """A Visitor message is over the length cap."""


class BadConversationId(Exception):
    """The UI sent a conversation ID that lulu will not store."""


def read_conversation_id(headers: Mapping[str, str], settings: Settings) -> str | None:
    """The ID that groups saved messages, read only when every message is saved."""
    conversation_id = headers.get(CONVERSATION_HEADER)
    if settings.message_logging != "all" or conversation_id is None:
        return None
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", conversation_id):
        raise BadConversationId(
            f"{CONVERSATION_HEADER} must be 1 to 64 letters, digits, hyphens or underscores"
        )
    return conversation_id


class Turn(BaseModel):
    role: Literal["visitor", "assistant"]
    content: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

    def to_message(self, limits: Limits) -> BaseMessage:
        if self.role == "assistant":
            # The client sends these back, so they can be forged to any length.
            return AIMessage(self.content[: limits.max_tokens * MAX_CHARS_PER_TOKEN])
        if len(self.content) > limits.message_chars:
            raise MessageTooLong(f"message longer than {limits.message_chars} characters")
        return HumanMessage(self.content)


class ChatRequest(BaseModel):
    turns: list[Turn] = Field(min_length=1)

    @model_validator(mode="after")
    def _ends_with_visitor(self) -> "ChatRequest":
        if self.turns[-1].role != "visitor":
            raise ValueError("the last turn must be from the visitor")
        return self

    def to_messages(self, limits: Limits) -> list[BaseMessage]:
        """The last turns within the cap, starting with the Visitor as some providers require."""
        recent = self.turns[-limits.turns :]
        start = next(index for index, turn in enumerate(recent) if turn.role == "visitor")
        return [turn.to_message(limits) for turn in recent[start:]]
