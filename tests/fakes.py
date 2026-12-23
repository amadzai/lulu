import re
import threading
import zlib
from collections import Counter
from collections.abc import Iterator
from typing import Any, cast

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessageChunk, BaseMessage
from langchain_core.messages.ai import InputTokenDetails, UsageMetadata
from langchain_core.outputs import ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import Field

from lulu.embeddings import ChunkEmbeddings


class ProviderHttpError(Exception):
    """The provider answered with an error status, as provider SDKs raise it."""

    status_code = 529


class RecordingFakeChatModel(GenericFakeChatModel):
    """Scripted replies, streamed word by word, with every model input recorded.

    Structured output (the input guard's classifier) returns the scripted labels in
    order, then "on_topic". A label that is an exception is raised instead.
    break_after: the answer stream raises break_error after that many chunks.
    chunk_chars: the answer streams in pieces of that many characters, not words.
    gate: every classifier call waits for this event, so a request can be held open.
    usage: (input, output) tokens that every call reports in its last chunk, as real
    providers do. None: the provider reports no usage.
    cached: how many of an answer's input tokens it reports as (written to, read from) the cache.
    cache_write_name: the name it reports the written ones under.
    """

    calls: list[list[BaseMessage]] = Field(default_factory=list)
    labels: list[str | Exception] = Field(default_factory=list)
    classifier_calls: list[list[BaseMessage]] = Field(default_factory=list)
    break_after: int | None = None
    break_error: Exception = RuntimeError("stream broke")
    chunk_chars: int | None = None
    usage: tuple[int, int] | None = None
    cached: tuple[int, int] | None = None
    cache_write_name: str = "cache_creation"
    gate: threading.Event | None = None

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
                raise self.break_error
            yield chunk
        if self.usage:
            input_tokens, output_tokens = self.usage
            written, read = self.cached or (0, 0)
            details = {self.cache_write_name: written, "cache_read": read}
            # As langchain-anthropic reports them: the input total includes both.
            usage = UsageMetadata(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=input_tokens + output_tokens,
                input_token_details=cast(InputTokenDetails, details),
            )
            yield ChatGenerationChunk(message=AIMessageChunk(content="", usage_metadata=usage))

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
            if self.gate:
                self.gate.wait(timeout=5)
            label = self.labels.pop(0) if self.labels else "on_topic"
            if isinstance(label, Exception):
                raise label
            RecordingFakeChatModel(replies=[label], usage=self.usage).invoke(messages)
            return schema(label=label)

        return RunnableLambda(classify)


class RecordingFakeEmbeddings(ChunkEmbeddings):
    """Counts words, so texts that share words are close. Records every Note text embedded."""

    DIMENSIONS = 4096  # large, so few words share a slot
    MAX_CHARS = 1500

    def __init__(self) -> None:
        self.embedded: list[str] = []

    def fits(self, text: str) -> bool:
        return len(text) <= self.MAX_CHARS

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.embedded.extend(texts)
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)

    def _vector(self, text: str) -> list[float]:
        slots = Counter(
            zlib.crc32(word.encode()) % self.DIMENSIONS for word in re.findall(r"\w+", text.lower())
        )
        return [float(slots[slot]) for slot in range(self.DIMENSIONS)]
