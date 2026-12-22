from collections.abc import Iterator
from typing import Any

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import Field


class RecordingFakeChatModel(GenericFakeChatModel):
    """Scripted replies, streamed word by word, with every model input recorded.

    Structured output (the input guard's classifier) returns the scripted labels in
    order, then "on_topic". A label that is an exception is raised instead.
    break_after: the answer stream raises after that many chunks.
    chunk_chars: the answer streams in pieces of that many characters, not words.
    """

    calls: list[list[BaseMessage]] = Field(default_factory=list)
    labels: list[str | Exception] = Field(default_factory=list)
    classifier_calls: list[list[BaseMessage]] = Field(default_factory=list)
    break_after: int | None = None
    chunk_chars: int | None = None

    def __init__(
        self, replies: list[str], labels: list[str | Exception] | None = None, **kwargs: Any
    ) -> None:
        super().__init__(messages=iter(replies), **kwargs)
        self.labels = list(labels or [])

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> ChatResult:
        self.calls.append(messages)
        return super()._generate(messages, *args, **kwargs)

    def _stream(self, *args: Any, **kwargs: Any) -> Iterator[ChatGenerationChunk]:
        for index, chunk in enumerate(self._chunks(*args, **kwargs)):
            if index == self.break_after:
                raise RuntimeError("stream broke")
            yield chunk

    def _chunks(self, *args: Any, **kwargs: Any) -> Iterator[ChatGenerationChunk]:
        if self.chunk_chars is None:
            yield from super()._stream(*args, **kwargs)
            return
        text = self._generate(*args, **kwargs).generations[0].message.text
        for start in range(0, len(text), self.chunk_chars):
            piece = text[start : start + self.chunk_chars]
            yield ChatGenerationChunk(message=AIMessageChunk(content=piece))

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Runnable:
        def classify(messages: list[BaseMessage]) -> Any:
            self.classifier_calls.append(messages)
            label = self.labels.pop(0) if self.labels else "on_topic"
            if isinstance(label, Exception):
                raise label
            return schema(label=label)

        return RunnableLambda(classify)
