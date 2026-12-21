from fastapi.testclient import TestClient

from .conftest import FAKE_SECRET


def test_public_settings_return_safe_fields(client: TestClient) -> None:
    response = client.get("/config")

    assert response.status_code == 200
    assert response.json() == {
        "assistant_name": "Pip",
        "owner_name": "Mara Quill",
        "suggested_questions": [
            "What does Mara work on?",
            "Which languages does Mara use most?",
            "Is Mara open to new roles?",
        ],
        "contact": {"label": "Email Mara", "url": "mailto:mara@example.com"},
        "limits": {"message_chars": 500, "turns": 6},
    }


def test_public_settings_never_contain_secrets(client: TestClient) -> None:
    response = client.get("/config")

    assert FAKE_SECRET not in response.text
