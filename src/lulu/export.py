"""Saved messages as text for the Owner to read in a terminal."""

from itertools import groupby

from .store import SavedMessage


def _printable(text: str) -> str:
    """Escape what could control a terminal, and indent new lines so no text poses as an entry."""
    safe = "".join(
        char if char == "\n" or char.isprintable() else char.encode("unicode_escape").decode()
        for char in text
    )
    return "\n".join(line and f"    {line}" for line in safe.split("\n")).strip()


def _format_message(saved: SavedMessage) -> str:
    return (
        f"{saved.time:%Y-%m-%d %H:%M} UTC, {saved.kind}\n"
        f"  Visitor: {_printable(saved.message)}\n"
        f"  Reply: {_printable(saved.reply)}\n"
    )


def format_messages(messages: list[SavedMessage]) -> str:
    """Expects the messages of one conversation next to each other, as the store returns them."""
    if not messages:
        return "No saved messages."
    parts = []
    for conversation_id, group in groupby(messages, key=lambda saved: saved.conversation_id):
        name = f"Conversation {conversation_id}" if conversation_id else "No conversation ID"
        parts += [f"=== {name} ===\n", *map(_format_message, group)]
    return "\n".join(parts)
