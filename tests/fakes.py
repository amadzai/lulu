from typing import Any

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import Field


class RecordingFakeChatModel(GenericFakeChatModel):
    """Scripted replies, streamed word by word, with every model input recorded.

    Structured output (the input guard's classifier) returns the scripted labels in
    order, then "on_topic". A label that is an exception is raised instead.
    """

    calls: list[list[BaseMessage]] = Field(default_factory=list)
    labels: list[str | Exception] = Field(default_factory=list)
    classifier_calls: list[list[BaseMessage]] = Field(default_factory=list)

    def __init__(
        self, replies: list[str], labels: list[str | Exception] | None = None, **kwargs: Any
    ) -> None:
        super().__init__(messages=iter(replies), **kwargs)
        self.labels = list(labels or [])

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> ChatResult:
        self.calls.append(messages)
        return super()._generate(messages, *args, **kwargs)

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Runnable:
        def classify(messages: list[BaseMessage]) -> Any:
            self.classifier_calls.append(messages)
            label = self.labels.pop(0) if self.labels else "on_topic"
            if isinstance(label, Exception):
                raise label
            return schema(label=label)

        return RunnableLambda(classify)
