"""Splits Notes into chunks along their markdown headings, for Retrieval."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace

from markdown_it import MarkdownIt

from .knowledge import Note

PATH_SEPARATOR = " > "
BREAKS = ("\n\n", "\n", ". ", " ")  # where to cut a long section, best first
MIN_CUT_CHARS = 200  # stops the cutting when a very long title or heading alone does not fit


@dataclass(frozen=True)
class Chunk:
    title: str
    url: str | None
    section: str  # the headings above the text, outermost first
    text: str

    @property
    def embedding_text(self) -> str:
        """The text to embed: a chunk like "2022 to 2024" must still say what it is about."""
        path = PATH_SEPARATOR.join(part for part in (self.title, self.section) if part)
        return f"{path}\n\n{self.text}"


@dataclass(frozen=True)
class _Heading:
    level: int  # 1 to 6
    text: str
    first_line: int
    end_line: int


def split_notes(notes: tuple[Note, ...], fits: Callable[[str], bool]) -> tuple[Chunk, ...]:
    """fits: whether the embedding model can read a text to its end."""
    return tuple(
        part
        for note in notes
        for section, text in _sections(note.body)
        for part in _cut_to_fit(Chunk(note.title, note.url, section, text), fits)
    )


def _sections(body: str) -> Iterator[tuple[str, str]]:
    """Each heading's path, with the text directly under it."""
    lines = body.split("\n")
    headings = _headings(body)
    yield from _section((), lines[: headings[0].first_line if headings else None])
    path: tuple[_Heading, ...] = ()
    # Not strict: a Note without headings has nothing to pair with the None.
    for heading, following in zip(headings, (*headings[1:], None), strict=False):
        path = (*(above for above in path if above.level < heading.level), heading)
        own_lines = lines[heading.end_line : following.first_line if following else None]
        # A heading with no text of its own is kept only if no deeper heading will carry it.
        is_leaf = following is None or following.level <= heading.level
        yield from _section(path, own_lines, keep_empty=is_leaf)


def _section(
    path: tuple[_Heading, ...], lines: list[str], keep_empty: bool = False
) -> Iterator[tuple[str, str]]:
    text = "\n".join(lines).strip("\n")
    if text.strip() or keep_empty:
        yield PATH_SEPARATOR.join(heading.text for heading in path), text


def _headings(body: str) -> tuple[_Heading, ...]:
    tokens = MarkdownIt("commonmark").parse(body)
    return tuple(
        _Heading(int(token.tag[1:]), content.content, *token.map)
        for token, content in zip(tokens, tokens[1:], strict=False)
        # Deeper nesting is a heading inside a list or a quote; "#" alone has no text.
        if token.type == "heading_open" and token.level == 0 and token.map and content.content
    )


def _cut_to_fit(chunk: Chunk, fits: Callable[[str], bool]) -> Iterator[Chunk]:
    """Cut near the middle until every part fits, so no part is tiny."""
    if len(chunk.text) < MIN_CUT_CHARS or fits(chunk.embedding_text):
        yield chunk
        return
    cut = _cut_point(chunk.text)
    for text in (chunk.text[:cut], chunk.text[cut:]):
        if text.strip():
            yield from _cut_to_fit(replace(chunk, text=text.strip("\n")), fits)


def _cut_point(text: str) -> int:
    middle = len(text) // 2
    for mark in BREAKS:
        found = text.rfind(mark, len(text) // 4, middle)
        if found == -1:
            found = text.find(mark, middle, len(text) * 3 // 4)
        if found != -1:
            return found + len(mark)
    return middle
