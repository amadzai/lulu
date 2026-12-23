"""Instance settings: the settings file plus secrets from the environment."""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    ValidationError,
    model_validator,
)

SETTINGS_FILE = "settings.yaml"
TOKENS_PER_MTOK = 1_000_000
TURNSTILE_SECRET_ENV = "TURNSTILE_SECRET_KEY"
LANGSMITH_KEY_ENV = "LANGSMITH_API_KEY"


def _browser_origin(origin: str) -> str:
    """Accept only what a browser would send, or the check would reject the Owner's own site."""
    is_default_port = re.fullmatch(r"https://.*:443|http://.*:80", origin)
    if is_default_port or not re.fullmatch(r"https?://[a-z0-9.:\[\]-]+", origin):
        raise ValueError(
            "must look like https://example.com: lower case, no path, no trailing slash, "
            "no default port"
        )
    return origin


def _yaml_off(value: object) -> object:
    """YAML reads an unquoted off as false."""
    return "off" if value is False else value


ContextMode = Literal["stuff", "rag"]  # Stuffing or Retrieval
MessageLogging = Annotated[Literal["off", "unanswered", "all"], BeforeValidator(_yaml_off)]
Origin = Annotated[str, AfterValidator(_browser_origin)]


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
    # How much the model thinks. None: the provider's default. Not every model accepts it.
    effort: Literal["low", "medium", "high", "xhigh", "max"] | None = None


@dataclass(frozen=True)
class Tokens:
    """What one or more model calls used. The input includes both cache counts."""

    input: int
    output: int
    cache_write: int = 0
    cache_read: int = 0


class TokenPrice(_Strict):
    """Dollars per million tokens."""

    input_per_mtok: float = Field(ge=0)
    output_per_mtok: float = Field(ge=0)
    # Use the input price for a model that does not price these apart.
    cache_write_per_mtok: float = Field(ge=0)
    cache_read_per_mtok: float = Field(ge=0)


class LongPromptPrice(TokenPrice):
    above_tokens: int = Field(gt=0)


class ModelPrice(TokenPrice):
    long_prompt: LongPromptPrice | None = None  # some models cost more above a prompt length

    def cost_usd(self, call: Tokens) -> float:
        long = self.long_prompt
        price = long if long and call.input > long.above_tokens else self
        cost = (
            (call.input - call.cache_write - call.cache_read) * price.input_per_mtok
            + call.cache_write * price.cache_write_per_mtok
            + call.cache_read * price.cache_read_per_mtok
            + call.output * price.output_per_mtok
        )
        return cost / TOKENS_PER_MTOK


class Turnstile(_Strict):
    site_key: str = Field(min_length=1)


class Limits(_Strict):
    message_chars: int = Field(default=500, gt=0)
    turns: int = Field(default=6, gt=0)
    max_tokens: int = Field(default=1000, gt=0)  # per model call, thinking included
    messages_per_minute: int = Field(default=10, gt=0)
    daily_budget_usd: float = Field(default=1, gt=0)


class Settings(_Strict):
    owner_name: str = Field(min_length=1)
    assistant_name: str = Field(min_length=1)
    contact: Contact
    suggested_questions: list[str] = []
    decline_message: str = Field(min_length=1)
    resting_message: str = Field(min_length=1)
    decline_topics: list[str] = []
    allowed_origins: list[Origin] = []  # empty: no Origin check, and no cross-origin browser access
    # Set this only behind a proxy that overwrites the header, or Visitors can fake their IP.
    client_ip_header: str | None = Field(default=None, min_length=1)
    turnstile: Turnstile | None = None  # present: Turnstile is on
    knowledge_base: str = "notes"
    context_mode: Literal["auto", "stuff", "rag"] = "auto"
    # auto retrieves from here up. Compared with an estimate that is more likely high than low.
    stuffing_threshold_tokens: int = Field(default=50_000, gt=0)
    retrieval_k: int = Field(default=4, gt=0)  # chunks per question
    prompt_caching: bool = True  # for Stuffing, with providers that need it switched on
    message_logging: MessageLogging = "off"  # which Visitor messages to save, with their replies
    log_retention_days: int = Field(default=30, gt=0, le=3650)  # saved messages and metadata logs
    langsmith_tracing: bool = False  # sends whole conversations to LangSmith
    model: ModelSettings = ModelSettings()
    prices: dict[str, ModelPrice]
    limits: Limits = Limits()

    @model_validator(mode="after")
    def _model_has_a_price(self) -> "Settings":
        if self.model.name not in self.prices:
            raise ValueError(f"prices must include the model in use, {self.model.name}")
        return self

    @property
    def marks_prompt_cache(self) -> bool:
        """Whether to send Anthropic's cache marker, which other providers may reject."""
        return self.prompt_caching and self.model.provider == "anthropic"

    def public(self) -> dict:
        """The subset a chat UI may see. Never add secrets here."""
        turnstile = {"turnstile_site_key": self.turnstile.site_key} if self.turnstile else {}
        return {
            "assistant_name": self.assistant_name,
            "owner_name": self.owner_name,
            "suggested_questions": self.suggested_questions,
            "contact": self.contact.model_dump(),
            "limits": {"message_chars": self.limits.message_chars, "turns": self.limits.turns},
            **turnstile,
        }


class Secrets(BaseModel):
    model_config = ConfigDict(frozen=True)

    model_api_key: str = Field(repr=False)
    turnstile_secret_key: str | None = Field(default=None, repr=False)  # set when Turnstile is on


def api_key_env_var(provider: str) -> str:
    # shortcut: assumes the <PROVIDER>_API_KEY naming; add a setting if a provider breaks it.
    return f"{provider.upper().replace('-', '_')}_API_KEY"


def load_yaml[Model: BaseModel](path: Path, schema: type[Model], name: str) -> Model:
    """Read and check one of the Owner's files. The name is for error messages."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise SettingsError(f"{name} not found: {path}") from None
    except yaml.YAMLError as error:
        raise SettingsError(f"{name} is not valid YAML: {path}\n{error}") from None
    if not isinstance(raw, dict):
        raise SettingsError(f"{name} must be a mapping of keys to values: {path}")
    try:
        return schema.model_validate(raw)
    except ValidationError as error:
        problems = "\n".join(
            f"  {'.'.join(str(part) for part in item['loc'])}: {item['msg']}"
            for item in error.errors()
        )
        raise SettingsError(f"{name} has problems: {path}\n{problems}") from None


def load_settings(instance_dir: Path) -> Settings:
    return load_yaml(instance_dir / SETTINGS_FILE, Settings, "Settings file")


def _required_secret(name: str, env: Mapping[str, str]) -> str:
    value = env.get(name, "").strip()
    if not value:
        raise SettingsError(f"Missing secret: set the {name} environment variable.")
    return value


def load_secrets(settings: Settings, env: Mapping[str, str]) -> Secrets:
    if settings.langsmith_tracing:
        _required_secret(LANGSMITH_KEY_ENV, env)  # the LangSmith client reads it by itself
    return Secrets(
        model_api_key=_required_secret(api_key_env_var(settings.model.provider), env),
        turnstile_secret_key=(
            _required_secret(TURNSTILE_SECRET_ENV, env) if settings.turnstile else None
        ),
    )
