from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from .conftest import change_settings, make_client
from .fakes import RecordingFakeChatModel
from .sse import answer_text, ask

QUESTION = {"role": "visitor", "content": "Which languages does Test Owner use?"}


def prompt_text(model: RecordingFakeChatModel) -> str:
    [messages] = model.calls
    return "\n".join(str(message.content) for message in messages)


def test_chat_streams_text_then_done_answered(client: TestClient) -> None:
    events = ask(client, [QUESTION])

    *text_events, done = events
    assert len(text_events) > 1, "answer should arrive in several chunks"
    assert all(name == "text" for name, _ in text_events)
    assert (
        "".join(data["text"] for _, data in text_events)
        == "Test Owner writes mostly Go and Python."
    )
    assert done == ("done", {"kind": "answered"})


def test_whole_knowledge_base_reaches_the_model(
    client: TestClient, fake_model: RecordingFakeChatModel
) -> None:
    ask(client, [QUESTION])

    prompt = prompt_text(fake_model)
    for fact in ["film cameras", "Tidewater Logistics", "Brightloom", "PostgreSQL", "token-bucket"]:
        assert fact in prompt


def test_note_title_and_url_come_from_frontmatter_and_other_fields_are_ignored(
    client: TestClient, fake_model: RecordingFakeChatModel
) -> None:
    ask(client, [QUESTION])

    prompt = prompt_text(fake_model)
    assert "About Test Owner" in prompt
    assert "https://example.com/harbour" in prompt
    assert "experience" in prompt  # no frontmatter: title defaults to the file name
    assert "draft" not in prompt
    assert "profile" not in prompt


def test_each_note_carries_its_title_and_only_its_own_url(
    client: TestClient, fake_model: RecordingFakeChatModel
) -> None:
    ask(client, [QUESTION])

    prompt = prompt_text(fake_model)
    assert '<fact title="Harbour" url="https://example.com/harbour">' in prompt
    assert '<fact title="Stack">' in prompt
    assert prompt.count(" url=") == 1


def test_recent_turns_reach_the_model_in_order(
    client: TestClient, fake_model: RecordingFakeChatModel
) -> None:
    turns = [
        {"role": "visitor", "content": "Where does Test Owner work?"},
        {"role": "assistant", "content": "Test Owner works at Tidewater Logistics."},
        {"role": "visitor", "content": "What did they do before that?"},
    ]

    ask(client, turns)

    [messages] = fake_model.calls
    conversation = [(message.type, message.content) for message in messages[-3:]]
    assert conversation == [
        ("human", "Where does Test Owner work?"),
        ("ai", "Test Owner works at Tidewater Logistics."),
        ("human", "What did they do before that?"),
    ]


def test_answer_prompt_names_the_assistant_and_owner(
    client: TestClient, fake_model: RecordingFakeChatModel
) -> None:
    ask(client, [QUESTION])

    prompt = prompt_text(fake_model)
    assert "Pip" in prompt
    assert "Test Owner" in prompt


def test_chat_rejects_an_unknown_role(client: TestClient) -> None:
    response = client.post("/chat", json={"turns": [{"role": "system", "content": "hi"}]})

    assert response.status_code == 422


def test_chat_rejects_a_conversation_that_does_not_end_with_the_visitor(
    client: TestClient,
) -> None:
    turns = [QUESTION, {"role": "assistant", "content": "Go and Python."}]

    response = client.post("/chat", json={"turns": turns})

    assert response.status_code == 422


def test_model_failure_ends_with_a_friendly_error() -> None:
    broken = RecordingFakeChatModel(replies=[])  # no scripted reply: the model call raises

    events = ask(make_client(broken), [QUESTION])

    assert events[-1] == ("done", {"kind": "error"})
    assert events[-2][0] == "text"


def test_failure_mid_stream_ends_with_a_friendly_error_after_the_partial_answer() -> None:
    model = RecordingFakeChatModel(replies=["Test Owner writes Go."], break_after=3)

    events = ask(make_client(model), [QUESTION])

    assert answer_text(events) == ("Test Owner\n\nOops, something went wrong. Please try again.")
    assert events[-1] == ("done", {"kind": "error"})


@pytest.mark.parametrize("reply", ["", " \n"])
def test_an_empty_reply_is_shown_as_an_error(reply: str) -> None:
    model = RecordingFakeChatModel(replies=[reply], usage=(1000, 400), stop_reason="max_tokens")

    events = ask(make_client(model), [QUESTION])

    assert answer_text(events).strip() == "Oops, something went wrong. Please try again."
    assert events[-1] == ("done", {"kind": "error"})


def test_personality_reaches_the_answer_prompt_but_not_the_input_guard(instance: Path) -> None:
    change_settings(instance, personality="You are a parrot.")
    model = RecordingFakeChatModel(replies=["Squawk."])

    ask(make_client(model, instance), [QUESTION])

    assert "You are a parrot." in prompt_text(model)
    assert "You are a parrot." not in str(model.classifier_calls)
