from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from lulu.app import create_app

from .fakes import RecordingFakeChatModel

SAMPLE_OWNER = Path(__file__).parent.parent / "examples" / "sample-owner"
FAKE_SECRET = "sk-test-not-a-real-key"
SECRET_ENV = {"ANTHROPIC_API_KEY": FAKE_SECRET}


@pytest.fixture
def fake_model() -> RecordingFakeChatModel:
    return RecordingFakeChatModel(replies=["Test Owner writes mostly Go and Python."])


@pytest.fixture
def client(fake_model: RecordingFakeChatModel) -> TestClient:
    app = create_app(SAMPLE_OWNER, env=SECRET_ENV, chat_model=fake_model)
    return TestClient(app)
