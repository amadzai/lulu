"""Instance settings: the settings file plus secrets from the environment."""

from collections.abc import Mapping
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

SETTINGS_FILE = "settings.yaml"


class SettingsError(Exception):
    """The Instance cannot start: the message says what to fix."""


class _Strict(BaseModel):
    # Unknown keys are errors, so a typo in the settings file fails fast.
    model_config = ConfigDict(extra="forbid", frozen=True)


class Contact(_Strict):
    label: str = Field(min_length=1)
    url: str = Field(min_length=1)


class ModelSettings(_Strict):
    provider: str = "anthropic"
    name: str = "claude-haiku-5-5"


class Limits(_Strict):
    message_chars: int = Field(default=500, gt=0)
    turns: int = Field(default=6, gt=0)
    max_tokens: int = Field(default=400, gt=0)


class Settings(_Strict):
    owner_name: str = Field(min_length=1)
    assistant_name: str = Field(min_length=1)
    contact: Contact
    suggested_questions: list[str] = []
    decline_message: str = Field(min_length=1)
    decline_topics: list[str] = []
    knowledge_base: str = "notes"
    model: ModelSettings = ModelSettings()
    limits: Limits = Limits()

    def public(self) -> dict:
        """The subset a chat UI may see. Never add secrets here."""
        return {
            "assistant_name": self.assistant_name,
            "owner_name": self.owner_name,
            "suggested_questions": self.suggested_questions,
            "contact": self.contact.model_dump(),
            "limits": {"message_chars": self.limits.message_chars, "turns": self.limits.turns},
        }


class Secrets(BaseModel):
    model_config = ConfigDict(frozen=True)

    model_api_key: str = Field(repr=False)


def api_key_env_var(provider: str) -> str:
    # shortcut: assumes the <PROVIDER>_API_KEY naming; add a setting if a provider breaks it.
    return f"{provider.upper().replace('-', '_')}_API_KEY"


def load_settings(instance_dir: Path) -> Settings:
    path = instance_dir / SETTINGS_FILE
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise SettingsError(f"Settings file not found: {path}") from None
    except yaml.YAMLError as error:
        raise SettingsError(f"Settings file is not valid YAML: {path}\n{error}") from None
    if not isinstance(raw, dict):
        raise SettingsError(f"Settings file must be a mapping of keys to values: {path}")
    try:
        return Settings.model_validate(raw)
    except ValidationError as error:
        problems = "\n".join(
            f"  {'.'.join(str(part) for part in item['loc'])}: {item['msg']}"
            for item in error.errors()
        )
        raise SettingsError(f"Invalid settings in {path}:\n{problems}") from None


def load_secrets(settings: Settings, env: Mapping[str, str]) -> Secrets:
    name = api_key_env_var(settings.model.provider)
    key = env.get(name, "").strip()
    if not key:
        raise SettingsError(f"Missing secret: set the {name} environment variable.")
    return Secrets(model_api_key=key)
