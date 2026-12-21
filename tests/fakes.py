from typing import Any

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatResult
from pydantic import Field


class RecordingFakeChatModel(GenericFakeChatModel):
    """Scripted replies, streamed word by word, with every model input recorded."""

    calls: list[list[BaseMessage]] = Field(default_factory=list)

    def __init__(self, replies: list[str], **kwargs: Any) -> None:
        super().__init__(messages=iter(replies), **kwargs)

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> ChatResult:
        self.calls.append(messages)
        return super()._generate(messages, *args, **kwargs)
