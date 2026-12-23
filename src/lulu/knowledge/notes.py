"""Knowledge base loader: reads every Note in the Owner's folder."""

import logging
from dataclasses import dataclass
from pathlib import Path

import yaml

from ..settings import SettingsError

logger = logging.getLogger(__name__)
FRONTMATTER_FENCE = "---"


@dataclass(frozen=True)
class Note:
    path: str
    title: str
    url: str | None
    body: str


def load_knowledge_base(folder: Path) -> tuple[Note, ...]:
    if not folder.is_dir():
        raise SettingsError(f"Knowledge base folder not found: {folder}")
    # Sorted so the Stuffed context is byte-identical between runs.
    paths = sorted(folder.rglob("*.md"))
    return tuple(_load_note(path, folder) for path in paths)


def _load_note(path: Path, folder: Path) -> Note:
    text = path.read_text(encoding="utf-8")
    meta, body = _split_frontmatter(text, path)
    title = meta.get("title")
    url = meta.get("url")
    return Note(
        path=path.relative_to(folder).as_posix(),
        title=str(title) if title else path.stem,
        url=str(url) if url else None,
        body=body.strip(),
    )


def _split_frontmatter(text: str, path: Path) -> tuple[dict, str]:
    lines = text.splitlines(keepends=True)
    if not lines or lines[0].strip() != FRONTMATTER_FENCE:
        return {}, text
    for index, line in enumerate(lines[1:], start=1):
        if line.strip() == FRONTMATTER_FENCE:
            try:
                meta = yaml.safe_load("".join(lines[1:index]))
            except yaml.YAMLError:
                # Other tools write odd frontmatter; one bad Note must not stop the Instance.
                logger.warning("Ignoring unreadable frontmatter in Note %s", path)
                meta = None
            # Other tools' frontmatter may be anything; only a mapping can hold title or url.
            return (meta if isinstance(meta, dict) else {}), "".join(lines[index + 1 :])
    return {}, text
