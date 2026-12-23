import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient

from lulu.api.app import create_app
from lulu.storage.store import SqliteStore

from .fakes import RecordingFakeChatModel

SAMPLE_OWNER = Path(__file__).parent.parent / "examples" / "sample-owner"
FAKE_SECRET = "sk-test-not-a-real-key"
SECRET_ENV = {"ANTHROPIC_API_KEY": FAKE_SECRET}


@pytest.fixture
def fake_model() -> RecordingFakeChatModel:
    return RecordingFakeChatModel(replies=["Test Owner writes mostly Go and Python."])


@pytest.fixture
def instance(tmp_path: Path) -> Path:
    copy = tmp_path / "instance"
    shutil.copytree(SAMPLE_OWNER, copy)
    return copy


@pytest.fixture
def store_path(tmp_path: Path) -> Path:
    return tmp_path / "lulu.db"


def change_settings(instance: Path, **changes: Any) -> None:
    """Set top-level keys in a copied Instance's settings file."""
    path = instance / "settings.yaml"
    path.write_text(yaml.safe_dump({**yaml.safe_load(path.read_text()), **changes}))


def token_price(usd_in: float, usd_out: float) -> dict[str, float]:
    """Prices per million tokens for a model that does not price cached tokens apart."""
    return {
        "input_per_mtok": usd_in,
        "output_per_mtok": usd_out,
        "cache_write_per_mtok": usd_in,
        "cache_read_per_mtok": usd_in,
    }


def make_client(
    model: RecordingFakeChatModel, instance: Path = SAMPLE_OWNER, **options: Any
) -> TestClient:
    defaults = {"store": SqliteStore(":memory:"), "env": SECRET_ENV, "chat_model": model}
    return TestClient(create_app(instance, **{**defaults, **options}))


@pytest.fixture
def client(fake_model: RecordingFakeChatModel) -> TestClient:
    return make_client(fake_model)
