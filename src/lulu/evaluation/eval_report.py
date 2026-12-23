"""The eval's results, and the report the Owner reads in a terminal."""

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import groupby
from statistics import mean, median
from typing import Literal

from ..answering.graph import ReplyKind
from ..settings import ContextMode, Settings
from ..storage.export import printable
from .question_set import Question, states

MODE_NAMES: dict[ContextMode, str] = {"stuff": "Stuffing", "rag": "Retrieval"}


@dataclass(frozen=True)
class Run:
    """One reply to one question."""

    kind: ReplyKind | Literal["error", "judge error"]
    reply: str  # or what went wrong
    context: str | None  # what the answer model read; None if the run ended before that
    reply_usd: float  # what a Visitor's request would cost
    cold_reply_usd: float  # the same, with nothing in the prompt cache yet
    latency_s: float
    judge_usd: float = 0.0
    missing: tuple[str, ...] = ()  # facts the answer does not state


@dataclass(frozen=True)
class QuestionResult:
    question: Question
    mode: ContextMode
    runs: tuple[Run, ...]

    def is_right(self, run: Run) -> bool:
        return run.kind == self.question.expect and not run.missing

    @property
    def passed(self) -> bool:
        return all(map(self.is_right, self.runs))

    @property
    def context(self) -> str | None:
        """What the answer model read. The same in every run that got that far."""
        return next((run.context for run in self.runs if run.context is not None), None)

    @property
    def not_in_context(self) -> tuple[str, ...]:
        context = self.context
        if context is None:
            return ()
        return tuple(fact for fact in self.question.facts if not states(context, fact))

    def lines(self) -> Iterator[str]:
        name = MODE_NAMES[self.mode]
        if self.passed:
            yield f"  {name}: pass"
            return
        wrong = [run for run in self.runs if not self.is_right(run)]
        yield f"  {name}: FAIL, {len(wrong)} of {len(self.runs)} runs"
        kinds = Counter(run.kind for run in wrong if run.kind != self.question.expect)
        for kind, count in kinds.items():
            yield f"    expected {self.question.expect}, got {kind} ({count}x)"
        for fact, count in Counter(fact for run in wrong for fact in run.missing).items():
            yield f"    not stated: {fact} ({count}x)"
        first_by_kind = {run.kind: run for run in reversed(wrong)}
        for kind, run in reversed(first_by_kind.items()):
            if run.reply:
                yield f"    first wrong reply ({kind}): {printable(run.reply)}"


@dataclass(frozen=True)
class EvalReport:
    settings: Settings
    results: tuple[QuestionResult, ...]  # both modes of one question next to each other

    def __str__(self) -> str:
        return "\n".join([*self._question_lines(), *self._recall_lines(), *self._cost_lines()])

    def _of(self, mode: ContextMode) -> list[QuestionResult]:
        return [result for result in self.results if result.mode == mode]

    def _question_lines(self) -> Iterator[str]:
        by_question = groupby(self.results, key=lambda result: id(result.question))
        for number, (_, results) in enumerate(by_question, start=1):
            first, *rest = results
            question = first.question
            earlier = len(question.turns) - 1
            after = f", after {earlier} earlier turns" if earlier else ""
            yield f"{number}. {printable(question.text)} ({question.expect}{after})"
            for result in (first, *rest):
                yield from result.lines()
            yield ""
        passed = (
            f"{name} {sum(result.passed for result in self._of(mode))} of {len(self._of(mode))}"
            for mode, name in MODE_NAMES.items()
        )
        yield f"Passed: {', '.join(passed)}"

    def _recall_lines(self) -> Iterator[str]:
        with_facts = [result for result in self._of("rag") if result.question.facts]
        searched = [result for result in with_facts if result.context is not None]
        wanted = sum(len(result.question.facts) for result in searched)
        missed = [(fact, result) for result in searched for fact in result.not_in_context]
        yield ""
        yield f"Retrieval recall: the search found {wanted - len(missed)} of {wanted} facts"
        for fact, result in missed:
            yield f"  missed: {fact} (for: {printable(result.question.text)})"
        if unscored := len(with_facts) - len(searched):
            yield f"  not scored: {unscored} questions that never reached the search"

    def _cost_lines(self) -> Iterator[str]:
        yield ""
        yield f"Cost and time per answered or unknown reply on {self.settings.model.name}:"
        for mode, name in MODE_NAMES.items():
            runs = [run for result in self._of(mode) for run in result.runs]
            replies = [run for run in runs if run.context is not None and run.kind != "error"]
            if not replies:
                yield f"  {name}: no replies"
                continue
            times = [run.latency_s for run in replies]
            yield (
                f"  {name}: ${mean(run.reply_usd for run in replies):.6f} "
                f"(${mean(run.cold_reply_usd for run in replies):.6f} with a cold cache), "
                f"median {median(times):.1f} s, slowest {max(times):.1f} s ({len(replies)} replies)"
            )
        total = sum(run.reply_usd + run.judge_usd for result in self.results for run in result.runs)
        yield f"This eval cost ${total:.4f}."
