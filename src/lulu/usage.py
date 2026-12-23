"""Token usage of the model calls in one request, and what it cost."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from .prompt import classifier_prompt, system_prompt
from .settings import Settings

PROMPT_BYTES_PER_TOKEN = 3  # low on purpose, so an estimate is more likely too high than too low
CALL_OVERHEAD_TOKENS = 600  # message framing, and the classifier's structured-output schema


@dataclass(frozen=True)
class Tokens:
    input: int
    output: int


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
    """What one call may use: its prompt and a full-length reply."""
    return Tokens(CALL_OVERHEAD_TOKENS + sum(map(_most_tokens, messages)), max_tokens)


def build_cost_estimate(
    settings: Settings, largest_context: str
) -> Callable[[list[BaseMessage]], float]:
    """What a request with these turns may cost: one classifier call and one answer."""
    price = settings.prices[settings.model.name]
    prompts = (
        SystemMessage(classifier_prompt(settings)),
        SystemMessage(system_prompt(settings, largest_context)),
    )

    def cost_estimate(turns: list[BaseMessage]) -> float:
        calls = [_estimate([prompt, *turns], settings.limits.max_tokens) for prompt in prompts]
        return sum(price.cost_usd(call.input, call.output) for call in calls)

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
        return sum(self._price.cost_usd(call.input, call.output) for call in self._calls.values())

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
            tokens = Tokens(usage["input_tokens"], usage["output_tokens"])
            self._calls = {**self._calls, run_id: tokens}

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        was_refused = isinstance(getattr(error, "status_code", None), int)
        if not was_refused or run_id in self._with_output:
            return  # keep the estimate: the provider may have done the work and billed it
        self._calls = {key: call for key, call in self._calls.items() if key != run_id}
