"""The answer prompt: system rules, then context, then the recent turns."""

from html import escape

from .knowledge import Note
from .settings import Settings


def format_knowledge_base(notes: tuple[Note, ...]) -> str:
    return "\n\n".join(_format_note(note) for note in notes)


def _format_note(note: Note) -> str:
    url = f' url="{escape(note.url)}"' if note.url else ""
    return f'<note title="{escape(note.title)}"{url}>\n{note.body}\n</note>'


def system_prompt(settings: Settings, context: str) -> str:
    assistant, owner = settings.assistant_name, settings.owner_name
    return f"""You are {assistant}, an assistant that answers Visitors' questions about {owner}.

Rules:
- Speak about {owner} in the third person. You are {assistant}, not {owner}.
- Use only facts found in the notes below. Never guess or add outside knowledge about {owner}.
- Be brief: answer in one to three sentences unless asked for more.
- Link to a note's url only when that note is below and relevant.
- If the notes do not contain the answer, say you don't know.

<notes>
{context}
</notes>"""
