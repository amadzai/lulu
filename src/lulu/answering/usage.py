"""Token usage of the model calls in one request, and what it cost."""

from collections.abc import Callable
from dataclasses import replace
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_core.messages.ai import UsageMetadata
from langchain_core.outputs import ChatGeneration, LLMResult

from ..settings import Settings, Tokens
from .prompt import classifier_prompt, is_marked_for_caching

# Low on purpose, so an estimate is more likely too high than too low: English Notes and
# prompts measured 2.2 to 3.0 on claude-haiku-5-5.
PROMPT_BYTES_PER_TOKEN = 2
CALL_OVERHEAD_TOKENS = 600  # message framing, and the classifier's structured-output schema


def _byte_size(text: str) -> int:
    return len(text.encode(errors="surrogatepass"))


def estimate_prompt_tokens(text: str) -> int:
    """Tokens in the Owner's own text. Not for a Visitor's text, which can be far denser."""
    return _byte_size(text) // PROMPT_BYTES_PER_TOKEN


def _most_tokens(message: BaseMessage) -> int:
    if isinstance(message, SystemMessage):
        return estimate_prompt_tokens(message.text)
    # A Visitor can choose text that needs one token per byte.
    return _byte_size(message.text)


def _estimate(messages: list[BaseMessage], max_tokens: int) -> Tokens:
    """What one call may use: its prompt, not cached yet, and a full-length reply."""
    return Tokens(
        input=CALL_OVERHEAD_TOKENS + sum(map(_most_tokens, messages)),
        output=max_tokens,
        cache_write=sum(
            _most_tokens(message) for message in messages if is_marked_for_caching(message)
        ),
    )


def _reported(usage: UsageMetadata) -> Tokens:
    details = usage.get("input_token_details", {})
    # langchain-anthropic uses the second name, and zeroes the first, when it knows the lifetime.
    writes = ("cache_creation", "ephemeral_5m_input_tokens")
    return Tokens(
        input=usage["input_tokens"],
        output=usage["output_tokens"],
        cache_write=sum(details.get(name) or 0 for name in writes),
        cache_read=details.get("cache_read") or 0,
    )


def build_cost_estimate(
    settings: Settings, largest_answer_prompt: SystemMessage
) -> Callable[[list[BaseMessage]], float]:
    """What a request with these turns may cost: one classifier call and one answer."""
    price = settings.prices[settings.model.name]
    prompts = (SystemMessage(classifier_prompt(settings)), largest_answer_prompt)

    def cost_estimate(turns: list[BaseMessage]) -> float:
        calls = [_estimate([prompt, *turns], settings.limits.max_tokens) for prompt in prompts]
        return sum(price.cost_usd(call) for call in calls)

    return cost_estimate


class UsageMeter(BaseCallbackHandler):
    """Counts every model call in one request.

    Providers report usage only when a call ends. Until then a call counts as an estimate
    with a full-length reply, so a Visitor who leaves early cannot avoid the budget.
    """

    run_inline = True  # keeps the callbacks in order, on the request's own thread

    def __init__(self, settings: Settings) -> None:
        self._price = settings.prices[settings.model.name]
        self._max_tokens = settings.limits.max_tokens
        self._calls: dict[UUID, Tokens] = {}
        self._with_output: frozenset[UUID] = frozenset()

    @property
    def tokens(self) -> Tokens:
        calls = self._calls.values()
        return Tokens(sum(call.input for call in calls), sum(call.output for call in calls))

    @property
    def cost_usd(self) -> float:
        return sum(self._price.cost_usd(call) for call in self._calls.values())

    @property
    def cold_cost_usd(self) -> float:
        """The cost if no earlier request had filled the prompt cache."""
        return sum(
            self._price.cost_usd(
                replace(call, cache_write=call.cache_write + call.cache_read, cache_read=0)
            )
            for call in self._calls.values()
        )

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        self._calls = {**self._calls, run_id: _estimate(messages[0], self._max_tokens)}

    def on_llm_new_token(self, token: Any, *, run_id: UUID, **kwargs: Any) -> None:
        self._with_output |= {run_id}

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        generation = response.generations[0][0]
        if not isinstance(generation, ChatGeneration):
            return
        message = generation.message
        if isinstance(message, AIMessage) and (usage := message.usage_metadata):
            self._calls = {**self._calls, run_id: _reported(usage)}

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        was_refused = isinstance(getattr(error, "status_code", None), int)
        if not was_refused or run_id in self._with_output:
            return  # keep the estimate: the provider may have done the work and billed it
        self._calls = {key: call for key, call in self._calls.items() if key != run_id}
