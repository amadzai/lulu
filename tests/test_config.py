import pytest
from fastapi.testclient import TestClient

from .conftest import FAKE_SECRET


def test_public_settings_return_safe_fields(client: TestClient) -> None:
    response = client.get("/config")

    assert response.status_code == 200
    assert response.json() == {
        "assistant_name": "Pip",
        "owner_name": "Test Owner",
        "suggested_questions": [
            "What does Test Owner work on?",
            "Which languages does Test Owner use most?",
            "Is Test Owner open to new roles?",
        ],
        "contact": {"label": "Email Test Owner", "url": "mailto:owner@example.com"},
        "limits": {"message_chars": 500, "turns": 6},
    }


def test_public_settings_never_contain_secrets(client: TestClient) -> None:
    response = client.get("/config")

    assert FAKE_SECRET not in response.text


@pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json"])
def test_no_automatic_api_pages(client: TestClient, path: str) -> None:
    assert client.get(path).status_code == 404
