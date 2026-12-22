import json

from fastapi.testclient import TestClient


def parse_events(body: str) -> list[tuple[str, dict]]:
    """Split a Server-Sent Events body into (event, data) pairs."""
    events = []
    for block in body.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        events.append((fields["event"], json.loads(fields["data"])))
    return events


def ask(client: TestClient, turns: list[dict]) -> list[tuple[str, dict]]:
    """Post the turns to the chat endpoint and return its events."""
    response = client.post("/chat", json={"turns": turns})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    return parse_events(response.text)


def answer_text(events: list[tuple[str, dict]]) -> str:
    """Join the text events into what the Visitor sees."""
    return "".join(data["text"] for name, data in events if name == "text")
