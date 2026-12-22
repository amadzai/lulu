"""Token usage of the model calls in one request, and what it cost."""

from dataclasses import dataclass
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.outputs import ChatGeneration, LLMResult

from .settings import Settings

CHARS_PER_TOKEN = 3  # low on purpose, so an estimate is more likely too high than too low


@dataclass(frozen=True)
class Tokens:
    input: int
    output: int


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
        prompt = count_tokens_approximately(messages[0], chars_per_token=CHARS_PER_TOKEN)
        self._calls = {**self._calls, run_id: Tokens(prompt, self._max_tokens)}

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
        # shortcut: retries inside the provider's SDK are not seen, so a call that times out
        # and is retried counts once; set max_retries on the model if that ever matters.
        self._calls = {key: call for key, call in self._calls.items() if key != run_id}
