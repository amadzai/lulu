from pathlib import Path
from typing import Any

import pytest

from .conftest import change_settings, make_client
from .fakes import RecordingFakeChatModel, RecordingFakeEmbeddings
from .sse import ask

QUESTION = "Which limits does the Harbour rate limiter support?"


def answer_prompt(instance: Path, embeddings: RecordingFakeEmbeddings, **settings: Any) -> str:
    """Start the Instance with these settings; the prompt its model gets for one question."""
    change_settings(instance, retrieval_k=1, **settings)
    model = RecordingFakeChatModel(replies=["An answer."])
    client = make_client(
        model, instance, embeddings=embeddings, cache_dir=instance.parent / "cache"
    )
    ask(client, [{"role": "visitor", "content": QUESTION}])
    return str(model.calls[0][0].content)


def is_whole_knowledge_base(prompt: str) -> bool:
    return "token-bucket" in prompt and "film cameras" in prompt


@pytest.fixture
def embeddings() -> RecordingFakeEmbeddings:
    return RecordingFakeEmbeddings()


def test_auto_retrieves_when_the_knowledge_base_is_over_the_threshold(
    instance: Path, embeddings: RecordingFakeEmbeddings
) -> None:
    prompt = answer_prompt(instance, embeddings, context_mode="auto", stuffing_threshold_tokens=100)

    assert "token-bucket" in prompt
    assert not is_whole_knowledge_base(prompt)


def test_auto_is_the_default_and_stuffs_a_small_knowledge_base(
    instance: Path, embeddings: RecordingFakeEmbeddings
) -> None:
    settings = instance / "settings.yaml"
    kept = [
        line
        for line in settings.read_text().splitlines()
        if not line.startswith(("context_mode", "stuffing_threshold_tokens"))
    ]
    settings.write_text("\n".join(kept))

    prompt = answer_prompt(instance, embeddings)

    assert is_whole_knowledge_base(prompt)
    assert embeddings.embedded == []
    assert not (instance.parent / "cache").exists()


def test_the_default_threshold_is_50_000_tokens(
    instance: Path, embeddings: RecordingFakeEmbeddings
) -> None:
    for note in (instance / "notes").rglob("*.md"):
        note.unlink()
    # With its 25 characters of <note title="a"> tags, this is 100,000 bytes: 50,000 tokens.
    at_threshold = "four " * 19_994 + "fives"
    note = instance / "notes" / "a.md"

    note.write_text(at_threshold[1:])
    answer_prompt(instance, embeddings)
    assert embeddings.embedded == []

    note.write_text(at_threshold)
    answer_prompt(instance, embeddings)
    assert embeddings.embedded != []


@pytest.mark.parametrize(
    ("forced", "threshold", "is_whole"), [("stuff", 1, True), ("rag", 1_000_000, False)]
)
def test_a_forced_mode_overrides_the_threshold(
    instance: Path,
    embeddings: RecordingFakeEmbeddings,
    forced: str,
    threshold: int,
    is_whole: bool,
) -> None:
    prompt = answer_prompt(
        instance, embeddings, context_mode=forced, stuffing_threshold_tokens=threshold
    )

    assert is_whole_knowledge_base(prompt) == is_whole
    assert (embeddings.embedded == []) == is_whole
