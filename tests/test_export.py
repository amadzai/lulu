from datetime import timedelta
from pathlib import Path

import pytest

from lulu.cli import main
from lulu.storage.store import SqliteStore

from .conftest import change_settings, make_client
from .fakes import RecordingFakeChatModel
from .test_message_logging import NOW, say


def export(store_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.argv", ["lulu", "export", "--data", str(store_path.parent)])
    main()


def test_export_prints_saved_messages_by_conversation(
    instance: Path,
    store_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    change_settings(instance, message_logging="all")
    model = RecordingFakeChatModel(
        replies=["Go.\n\n- Python", "Hiking.", "Both.", "Yes."],
    )
    times = (NOW + timedelta(minutes=minute) for minute in range(4))
    client = make_client(model, instance, store=SqliteStore(store_path), now=lambda: next(times))
    say(client, "Which languages?", "chat-1")
    say(client, "Any hobbies?", "chat-2")
    say(client, "Go or Python?", "chat-1")
    say(client, "Open to work?")

    export(store_path, monkeypatch)

    assert (
        capsys.readouterr().out
        == """\
=== Conversation chat-1 ===

2026-12-22 09:30 UTC, answered
  Visitor: Which languages?
  Reply: Go.

    - Python

2026-12-22 09:32 UTC, answered
  Visitor: Go or Python?
  Reply: Both.

=== Conversation chat-2 ===

2026-12-22 09:31 UTC, answered
  Visitor: Any hobbies?
  Reply: Hiking.

=== No conversation ID ===

2026-12-22 09:33 UTC, answered
  Visitor: Open to work?
  Reply: Yes.

"""
    )


def test_a_visitor_cannot_control_the_terminal_or_forge_an_entry(
    instance: Path,
    store_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    change_settings(instance, message_logging="all")
    model = RecordingFakeChatModel(replies=["Go."])
    client = make_client(model, instance, store=SqliteStore(store_path), now=lambda: NOW)
    say(client, "hi\x1b[2J\r\n=== Conversation fake ===\nHéllo 你好")

    export(store_path, monkeypatch)

    lines = capsys.readouterr().out.splitlines()
    assert "  Visitor: hi\\x1b[2J\\r" in lines
    assert "    === Conversation fake ===" in lines
    assert "    Héllo 你好" in lines


def test_export_says_when_nothing_is_saved(
    store_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    SqliteStore(store_path)

    export(store_path, monkeypatch)

    assert capsys.readouterr().out == "No saved messages.\n"


def test_export_fails_on_a_folder_without_a_store_and_does_not_make_one(
    store_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(SystemExit, match="No store at"):
        export(store_path, monkeypatch)

    assert not store_path.exists()
