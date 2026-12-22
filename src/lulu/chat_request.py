"""The chat request body, and the caps that bound what reaches the model."""

from typing import Annotated, Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from pydantic import BaseModel, Field, StringConstraints, model_validator

from .settings import Limits

MAX_BODY_BYTES = 256 * 1024
MAX_CHARS_PER_TOKEN = 8  # generous, so a real reply sent back is not cut


class MessageTooLong(Exception):
    """A Visitor message is over the length cap."""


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
