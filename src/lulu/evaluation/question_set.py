"""The eval's question set: one file per Instance (docs/eval.md)."""

import re
from html import unescape
from pathlib import Path
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from ..answering.graph import ReplyKind
from ..api.chat_request import ChatRequest, MessageTooLong
from ..knowledge.notes import Note
from ..settings import Limits, SettingsError, load_yaml

QUESTIONS_FILE = "eval.yaml"

Fact = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Question(ChatRequest):
    """A chat request, and what a right reply to it is."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    expect: ReplyKind
    facts: list[Fact] = []

    @model_validator(mode="before")
    @classmethod
    def _prompt_is_one_turn(cls, data: Any) -> Any:
        if not isinstance(data, dict) or "prompt" not in data:
            return data
        if "turns" in data:
            raise ValueError("give a prompt or turns, not both")
        rest = {key: value for key, value in data.items() if key != "prompt"}
        return {**rest, "turns": [{"role": "visitor", "content": data["prompt"]}]}

    @model_validator(mode="after")
    def _facts_match_the_kind(self) -> "Question":
        if bool(self.facts) != (self.expect == "answered"):
            raise ValueError("an answered question needs facts, and no other question has them")
        return self

    @property
    def text(self) -> str:
        return self.turns[-1].content


class _QuestionSet(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    questions: list[Question] = Field(min_length=1)


def _plain(text: str) -> str:
    return " ".join(unescape(text).casefold().split())


def states(text: str, fact: str) -> bool:
    """Whether the text has the fact as whole words: Go is not in good, nor C in C++, 10 in 10,000.

    shortcut: "does not use Go" also states Go, add a judge call if that hides real mistakes.
    """
    wanted = _plain(fact)
    before = r"(?<![^\W_])(?<!\d[.,])" if wanted[0].isalnum() else ""
    after = r"(?![^\W_]|[+#]|[.,]\d)" if wanted[-1].isalnum() else ""
    return re.search(before + re.escape(wanted) + after, _plain(text)) is not None


def load_question_set(
    instance_dir: Path, limits: Limits, notes: tuple[Note, ...]
) -> tuple[Question, ...]:
    path = instance_dir / QUESTIONS_FILE
    questions = load_yaml(path, _QuestionSet, "Eval question set").questions
    owner_text = "\n".join(f"{note.title}\n{note.url}\n{note.body}" for note in notes)
    for number, question in enumerate(questions, start=1):
        try:
            question.to_messages(limits)
        except MessageTooLong as error:
            raise SettingsError(f"{path}: question {number}: {error}") from None
        for fact in question.facts:
            # Otherwise no search could ever find it, and Retrieval would be blamed.
            if not states(owner_text, fact):
                raise SettingsError(
                    f"{path}: question {number}: no Note has the fact {fact!r} word for word"
                )
    return tuple(questions)
