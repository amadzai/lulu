"""The eval: asks a model the Instance's questions in both Context modes and scores the replies."""

import asyncio
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langgraph.graph.state import CompiledStateGraph
from langsmith import tracing_context

from ..answering.graph import build_graph, reply_kind
from ..answering.model import build_chat_model
from ..answering.usage import UsageMeter
from ..knowledge.embeddings import ChunkEmbeddings
from ..knowledge.notes import load_knowledge_base
from ..knowledge.search_index import build_search_index
from ..settings import ContextMode, Settings, load_secrets, load_settings
from .eval_report import EvalReport, QuestionResult, Run
from .judge import Judge, build_judge
from .question_set import Question, load_question_set, states

RUNS_PER_MODE = 3  # so that one lucky run cannot hide a flaky answer
RUNS_AT_ONCE = 4


def _describe(error: Exception) -> str:
    return f"{type(error).__name__}: {error}"


@dataclass(frozen=True)
class _Runner:
    """Asks one question once, and scores the reply."""

    settings: Settings
    graphs: Mapping[ContextMode, CompiledStateGraph]
    judge: Judge
    clock: Callable[[], float]
    slots: asyncio.Semaphore

    async def run(self, question: Question, mode: ContextMode) -> Run:
        async with self.slots:
            reply = await self._reply(question, mode)
            if reply.kind != "answered":
                return reply  # already wrong if facts were wanted, so the judge would be wasted
            meter = UsageMeter(self.settings)
            try:
                missing = await self._missing_facts(question, reply.reply, meter)
            except Exception as error:
                text = f"{reply.reply} (judge failed: {_describe(error)})"
                return replace(reply, kind="judge error", reply=text, judge_usd=meter.cost_usd)
            return replace(reply, missing=missing, judge_usd=meter.cost_usd)

    async def _reply(self, question: Question, mode: ContextMode) -> Run:
        """The reply, not checked for facts yet."""
        meter = UsageMeter(self.settings)
        turns = question.to_messages(self.settings.limits)
        state: dict = {}
        started = self.clock()
        try:
            async for latest in self.graphs[mode].astream(
                {"turns": turns}, {"callbacks": [meter]}, stream_mode="values"
            ):
                state = latest  # kept, so a failed answer still shows what was retrieved
            kind, reply = reply_kind(state), state.get("answer", "")
        except Exception as error:  # one failed call must not lose the rest of the report
            kind, reply = "error", _describe(error)
        return Run(
            kind=kind,
            reply=reply,
            context=state.get("context"),
            reply_usd=meter.cost_usd,
            cold_reply_usd=meter.cold_cost_usd,
            latency_s=self.clock() - started,
        )

    async def _missing_facts(
        self, question: Question, answer: str, meter: UsageMeter
    ) -> tuple[str, ...]:
        unmatched = [fact for fact in question.facts if not states(answer, fact)]
        return tuple(
            [fact for fact in unmatched if not await self.judge(question.text, answer, fact, meter)]
        )


async def evaluate(
    instance_dir: Path,
    cache_dir: Path,
    env: Mapping[str, str] = os.environ,
    chat_model: BaseChatModel | None = None,
    embeddings: ChunkEmbeddings | None = None,
    clock: Callable[[], float] = time.monotonic,
    at_once: int = RUNS_AT_ONCE,
) -> EvalReport:
    settings = load_settings(instance_dir)
    # No Visitor calls the eval, so it must not ask for the Turnstile secret.
    secrets = load_secrets(settings.model_copy(update={"turnstile": None}), env)
    notes = load_knowledge_base(instance_dir / settings.knowledge_base)
    questions = load_question_set(instance_dir, settings.limits, notes)
    search_index, _ = build_search_index(notes, cache_dir, embeddings)
    model = chat_model or build_chat_model(settings, secrets)
    runner = _Runner(
        settings=settings,
        graphs={
            "stuff": build_graph(settings, notes, None, model),
            "rag": build_graph(settings, notes, search_index, model),
        },
        judge=build_judge(model),
        clock=clock,
        slots=asyncio.Semaphore(at_once),
    )

    async def ask(question: Question, mode: ContextMode) -> QuestionResult:
        runs = await asyncio.gather(*(runner.run(question, mode) for _ in range(RUNS_PER_MODE)))
        return QuestionResult(question, mode, tuple(runs))

    # Set either way, so that LangSmith's own environment variable cannot turn it on.
    with tracing_context(enabled=settings.langsmith_tracing):
        results = await asyncio.gather(
            *(ask(question, mode) for question in questions for mode in runner.graphs)
        )
    return EvalReport(settings, tuple(results))
