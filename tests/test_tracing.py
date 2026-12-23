import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from langsmith import run_trees

from lulu.api.app import create_app
from lulu.settings import SettingsError
from lulu.storage.store import SqliteStore

from .conftest import SECRET_ENV, change_settings, make_client
from .fakes import RecordingFakeChatModel
from .test_eval import LISBON, RUNS, run_eval
from .test_message_logging import say

TRACING_ENV = {**SECRET_ENV, "LANGSMITH_API_KEY": "ls-test-not-a-real-key"}


def finish_sending() -> None:
    """The LangSmith client sends in the background. No client means nothing was traced."""
    if run_trees._CLIENT:
        run_trees._CLIENT.flush()


@pytest.fixture
def langsmith_calls(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """What reaches a local stand-in for LangSmith while the environment turns tracing on."""
    calls: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def _reply(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            calls.append(f"{self.command} {self.path}")
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        do_GET = do_POST = do_PATCH = _reply

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("LANGSMITH_ENDPOINT", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("LANGSMITH_API_KEY", TRACING_ENV["LANGSMITH_API_KEY"])
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setattr(run_trees, "_CLIENT", None)  # the client keeps the first endpoint it saw
    yield calls
    if run_trees._CLIENT:
        run_trees._CLIENT.close()
    server.shutdown()
    server.server_close()


def test_nothing_is_traced_by_default_even_if_the_environment_says_so(
    langsmith_calls: list[str],
) -> None:
    client = make_client(RecordingFakeChatModel(replies=["Go."]))

    say(client, "Which languages?")
    finish_sending()

    assert [call for call in langsmith_calls if not call.startswith("GET")] == []


def test_the_eval_is_not_traced_by_default_either(
    instance: Path, langsmith_calls: list[str]
) -> None:
    run_eval(instance, RecordingFakeChatModel(replies=["Lisbon."] * RUNS), LISBON)
    finish_sending()

    assert [call for call in langsmith_calls if not call.startswith("GET")] == []


def test_chats_are_traced_when_the_owner_turns_it_on(
    instance: Path, langsmith_calls: list[str]
) -> None:
    change_settings(instance, langsmith_tracing=True)
    client = make_client(RecordingFakeChatModel(replies=["Go."]), instance, env=TRACING_ENV)

    say(client, "Which languages?")
    finish_sending()

    assert any(call.startswith("POST /runs") for call in langsmith_calls)


def test_startup_fails_when_tracing_is_on_without_a_key(instance: Path) -> None:
    change_settings(instance, langsmith_tracing=True)

    with pytest.raises(SettingsError, match="LANGSMITH_API_KEY"):
        create_app(instance, SqliteStore(":memory:"), env=SECRET_ENV)
