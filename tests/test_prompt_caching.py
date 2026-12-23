from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import BaseMessage

from .conftest import change_settings, make_client
from .fakes import RecordingFakeChatModel, RecordingFakeEmbeddings
from .sse import ask

FIVE_MINUTES = {"type": "ephemeral"}  # Anthropic's default cache lifetime


def answer_prefixes(instance: Path, env: dict[str, str] | None = None) -> list[BaseMessage]:
    """What the model gets ahead of the chat turns, for two requests with different turns."""
    model = RecordingFakeChatModel(replies=["Go."] * 2)
    options: dict[str, Any] = {"env": env} if env else {}
    client = make_client(
        model,
        instance,
        embeddings=RecordingFakeEmbeddings(),
        cache_dir=instance.parent / "cache",
        **options,
    )
    ask(client, [{"role": "visitor", "content": "Which limits does the rate limiter support?"}])
    ask(
        client,
        [
            {"role": "visitor", "content": "Hello"},
            {"role": "assistant", "content": "Hi."},
            {"role": "visitor", "content": "What are the hobbies?"},
        ],
    )
    return [call[0] for call in model.calls]


def is_marked(prefix: BaseMessage) -> bool:
    return "cache_control" in str(prefix.content)


def test_the_stuffed_knowledge_base_is_an_identical_marked_prefix(instance: Path) -> None:
    first, second = answer_prefixes(instance)

    assert first.content == second.content
    [block] = first.content
    assert isinstance(block, dict)
    assert "token-bucket" in block["text"] and "film cameras" in block["text"]
    assert block["cache_control"] == FIVE_MINUTES


OTHER_PROVIDER = {"provider": "openai", "name": "claude-haiku-5-5"}


@pytest.mark.parametrize(
    "settings", [{"prompt_caching": False}, {"context_mode": "rag"}, {"model": OTHER_PROVIDER}]
)
def test_no_marker_is_sent_when_caching_is_off_or_cannot_be_used(
    instance: Path, settings: dict[str, Any]
) -> None:
    change_settings(instance, **settings)
    env = {"ANTHROPIC_API_KEY": "sk-test", "OPENAI_API_KEY": "sk-test"}

    assert not any(is_marked(prefix) for prefix in answer_prefixes(instance, env))
