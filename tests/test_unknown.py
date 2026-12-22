import pytest
from fastapi.testclient import TestClient

from .conftest import make_client
from .fakes import RecordingFakeChatModel
from .sse import answer_text, ask

QUESTION = {"role": "visitor", "content": "Does Test Owner have a driving licence?"}
CONTACT_LINK = "[Email Test Owner](mailto:owner@example.com)"


@pytest.mark.parametrize(
    "reply",
    [
        "I don't know that. [[unknown]]",
        "[[unknown]] I don't know that.",
        "I don't know [[unknown]]that.",
        "I don't know that. [[Unknown]]",
    ],
)
def test_unknown_signal_gives_the_contact_link_and_is_hidden(reply: str) -> None:
    events = ask(make_client(RecordingFakeChatModel(replies=[reply])), [QUESTION])

    text = answer_text(events)
    assert "I don't know" in text
    assert text.endswith(CONTACT_LINK)
    assert "[[unknown]]" not in text.lower()
    assert events[-1] == ("done", {"kind": "unknown"})


def test_unknown_signal_split_across_chunks_is_hidden() -> None:
    model = RecordingFakeChatModel(replies=["No idea. [[unknown]]"], chunk_chars=3)

    events = ask(make_client(model), [QUESTION])

    assert answer_text(events) == f"No idea. \n\n{CONTACT_LINK}"
    assert events[-1] == ("done", {"kind": "unknown"})


def test_unknown_signal_alone_still_says_it_does_not_know() -> None:
    events = ask(make_client(RecordingFakeChatModel(replies=["[[unknown]]"])), [QUESTION])

    assert answer_text(events) == f"I don't know.\n\n{CONTACT_LINK}"
    assert events[-1] == ("done", {"kind": "unknown"})


@pytest.mark.parametrize("reply", ["See [Harbour](https://example.com/harbour)", "It ends with [["])
def test_brackets_in_a_normal_answer_are_kept(reply: str) -> None:
    events = ask(make_client(RecordingFakeChatModel(replies=[reply])), [QUESTION])

    assert answer_text(events) == reply
    assert events[-1] == ("done", {"kind": "answered"})


def test_answer_prompt_tells_the_model_the_unknown_signal(
    client: TestClient, fake_model: RecordingFakeChatModel
) -> None:
    ask(client, [QUESTION])

    [messages] = fake_model.calls
    assert "[[unknown]]" in str(messages[0].content)
