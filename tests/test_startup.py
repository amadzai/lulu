import shutil
from pathlib import Path

import pytest

from lulu.api.app import create_app
from lulu.settings import SettingsError
from lulu.storage.store import SqliteStore

from .conftest import SAMPLE_OWNER, SECRET_ENV, change_settings


def test_startup_fails_when_model_api_key_is_missing() -> None:
    with pytest.raises(SettingsError, match="ANTHROPIC_API_KEY"):
        create_app(SAMPLE_OWNER, SqliteStore(":memory:"), env={})


def test_startup_fails_when_a_required_setting_is_missing(instance: Path) -> None:
    settings = instance / "settings.yaml"
    settings.write_text(settings.read_text().replace("owner_name: Test Owner\n", ""))

    with pytest.raises(SettingsError, match="owner_name"):
        create_app(instance, SqliteStore(":memory:"), env=SECRET_ENV)


def test_startup_fails_on_an_unknown_setting(instance: Path) -> None:
    settings = instance / "settings.yaml"
    settings.write_text(settings.read_text() + "ownr_name: typo\n")

    with pytest.raises(SettingsError, match="ownr_name"):
        create_app(instance, SqliteStore(":memory:"), env=SECRET_ENV)


def test_a_wrong_context_mode_gets_one_line_that_lists_the_choices(instance: Path) -> None:
    change_settings(instance, context_mode="retrieval")

    with pytest.raises(SettingsError, match=r"\n  context_mode: .*'auto', 'stuff' or 'rag'$"):
        create_app(instance, SqliteStore(":memory:"), env=SECRET_ENV)


def test_startup_fails_when_settings_file_is_not_yaml(instance: Path) -> None:
    (instance / "settings.yaml").write_text("owner_name: [unclosed\n")

    with pytest.raises(SettingsError, match="not valid YAML"):
        create_app(instance, SqliteStore(":memory:"), env=SECRET_ENV)


def test_startup_fails_when_knowledge_base_folder_is_missing(instance: Path) -> None:
    shutil.rmtree(instance / "notes")

    with pytest.raises(SettingsError, match="Knowledge base folder not found"):
        create_app(instance, SqliteStore(":memory:"), env=SECRET_ENV)


def test_a_note_with_broken_frontmatter_still_loads(instance: Path) -> None:
    (instance / "notes" / "imported.md").write_text("---\ntags: [unclosed\n---\n\nImported body.\n")

    create_app(instance, SqliteStore(":memory:"), env=SECRET_ENV)
