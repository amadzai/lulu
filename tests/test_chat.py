from fastapi.testclient import TestClient

from .fakes import RecordingFakeChatModel
from .sse import parse_events

QUESTION = {"role": "visitor", "content": "Which languages does Test Owner use?"}


def ask(client: TestClient, turns: list[dict]) -> list[tuple[str, dict]]:
    response = client.post("/chat", json={"turns": turns})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    return parse_events(response.text)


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
    from lulu.app import create_app

    from .conftest import SAMPLE_OWNER, SECRET_ENV

    broken = RecordingFakeChatModel(replies=[])  # no scripted reply: the model call raises
    client = TestClient(create_app(SAMPLE_OWNER, env=SECRET_ENV, chat_model=broken))

    events = ask(client, [QUESTION])

    assert events[-1] == ("done", {"kind": "error"})
    assert events[-2][0] == "text"
