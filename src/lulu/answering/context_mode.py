"""Chooses the Context mode from the Knowledge base's size (ADR 0002)."""

from dataclasses import dataclass

from ..settings import ContextMode, Settings
from .usage import estimate_prompt_tokens


@dataclass(frozen=True)
class ContextChoice:
    mode: ContextMode
    reason: str
    knowledge_base_tokens: int

    def __str__(self) -> str:
        return (
            f"Knowledge base: about {self.knowledge_base_tokens} tokens. "
            f"Context mode: {self.mode} ({self.reason})."
        )


def choose_context_mode(settings: Settings, knowledge_base: str) -> ContextChoice:
    """The setting if it forces a mode, else by the size of the Knowledge base as Stuffed."""
    tokens = estimate_prompt_tokens(knowledge_base)
    if settings.context_mode != "auto":
        return ContextChoice(settings.context_mode, "forced in settings", tokens)
    threshold = settings.stuffing_threshold_tokens
    if tokens < threshold:
        return ContextChoice("stuff", f"below the threshold of {threshold}", tokens)
    return ContextChoice("rag", f"at or above the threshold of {threshold}", tokens)
