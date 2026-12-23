from pathlib import Path
from typing import Any
from urllib.parse import parse_qs

import httpx2
import pytest
from fastapi.testclient import TestClient
from langchain_anthropic import ChatAnthropic

from lulu.answering.model import build_chat_model
from lulu.api.app import create_app
from lulu.settings import SettingsError, load_secrets, load_settings
from lulu.storage.store import SqliteStore

from .conftest import SECRET_ENV, change_settings, make_client
from .fakes import RecordingFakeChatModel
from .sse import parse_events

BODY = {"turns": [{"role": "visitor", "content": "Which languages does Test Owner use?"}]}
SITE = "https://owner.example"


def assert_no_model_call(model: RecordingFakeChatModel) -> None:
    assert model.classifier_calls == []
    assert model.calls == []


@pytest.mark.parametrize("headers", [{"Origin": "https://evil.example"}, {}])
def test_an_origin_outside_the_allowlist_is_rejected_before_any_model_call(
    instance: Path, fake_model: RecordingFakeChatModel, headers: dict[str, str]
) -> None:
    change_settings(instance, allowed_origins=[SITE])

    response = make_client(fake_model, instance).post("/chat", json=BODY, headers=headers)

    assert response.status_code == 403
    assert response.json() == {"detail": "origin not allowed"}
    assert_no_model_call(fake_model)


def test_an_allowed_origin_gets_an_answer(
    instance: Path, fake_model: RecordingFakeChatModel
) -> None:
    change_settings(instance, allowed_origins=[SITE])

    response = make_client(fake_model, instance).post("/chat", json=BODY, headers={"Origin": SITE})

    assert response.status_code == 200
    assert '"answered"' in response.text


class FakeClock:
    now = 1000.0

    def __call__(self) -> float:
        return self.now


def done_kinds(client: TestClient, count: int, headers: dict[str, str] | None = None) -> list[str]:
    """The done kind of each of count requests sent one after another."""
    kinds = []
    for _ in range(count):
        response = client.post("/chat", json=BODY, headers=headers)
        assert response.status_code == 200
        name, data = parse_events(response.text)[-1]
        assert name == "done"
        kinds.append(data["kind"])
    return kinds


def test_the_11th_message_in_a_minute_from_one_ip_is_rate_limited() -> None:
    model = RecordingFakeChatModel(replies=["Go."] * 20)
    clock = FakeClock()
    client = make_client(model, clock=clock)

    assert done_kinds(client, 10) == ["answered"] * 10
    clock.now += 59
    events = parse_events(client.post("/chat", json=BODY).text)

    assert events == [
        ("text", {"text": "You've sent too many messages. Please wait a minute and try again."}),
        ("done", {"kind": "rate_limited"}),
    ]
    assert len(model.classifier_calls) == 10
    clock.now += 1
    assert done_kinds(client, 1) == ["answered"]


def test_the_rate_limit_is_kept_per_ip_from_the_configured_proxy_header(instance: Path) -> None:
    change_settings(instance, client_ip_header="Fly-Client-IP", limits={"messages_per_minute": 1})
    client = make_client(RecordingFakeChatModel(replies=["Go."] * 9), instance)

    def kind_for(ip: str) -> str:
        return done_kinds(client, 1, headers={"Fly-Client-IP": ip})[0]

    assert kind_for("203.0.113.1") == "answered"
    assert kind_for("203.0.113.2") == "answered"
    assert kind_for("203.0.113.1") == "rate_limited"
    assert kind_for("2001:db8:0:1::1") == "answered"
    assert kind_for("2001:db8:0:1::2") == "rate_limited"  # one IPv6 network, one Visitor
    assert kind_for("2001:db8:0:2::1") == "answered"
    assert kind_for("::ffff:203.0.113.1") == "rate_limited"  # the same IPv4 address


def test_a_proxy_header_is_ignored_unless_configured(instance: Path) -> None:
    change_settings(instance, limits={"messages_per_minute": 1})
    client = make_client(RecordingFakeChatModel(replies=["Go."] * 2), instance)

    assert done_kinds(client, 1, headers={"X-Forwarded-For": "203.0.113.1"}) == ["answered"]
    assert done_kinds(client, 1, headers={"X-Forwarded-For": "203.0.113.2"}) == ["rate_limited"]


def test_a_proxy_header_that_is_not_one_ip_cannot_dodge_the_rate_limit(
    instance: Path, caplog: pytest.LogCaptureFixture
) -> None:
    change_settings(instance, client_ip_header="X-Forwarded-For", limits={"messages_per_minute": 1})
    client = make_client(RecordingFakeChatModel(replies=["Go."] * 3), instance)

    kinds = [
        done_kinds(client, 1, headers=headers)[0]
        for headers in ({"X-Forwarded-For": "9.9.9.1, 203.0.113.1"}, {"X-Forwarded-For": "x"}, {})
    ]

    assert kinds == ["answered", "rate_limited", "rate_limited"]
    assert "X-Forwarded-For" in caplog.text


def test_a_repeated_proxy_header_cannot_dodge_the_rate_limit(instance: Path) -> None:
    change_settings(instance, client_ip_header="Fly-Client-IP", limits={"messages_per_minute": 1})
    client = make_client(RecordingFakeChatModel(replies=["Go."] * 2), instance)

    bodies = [
        client.post(
            "/chat",
            json=BODY,
            headers=[("Fly-Client-IP", forged), ("Fly-Client-IP", "203.0.113.1")],
        ).text
        for forged in ("9.9.9.1", "9.9.9.2")
    ]

    kinds = [parse_events(body)[-1][1]["kind"] for body in bodies]
    assert kinds == ["answered", "rate_limited"]


@pytest.mark.parametrize("is_repeated", [True, False])
def test_an_ipv6_zone_cannot_hide_a_second_ip_from_the_rate_limit(
    instance: Path, is_repeated: bool
) -> None:
    change_settings(instance, client_ip_header="X-Forwarded-For", limits={"messages_per_minute": 1})
    client = make_client(RecordingFakeChatModel(replies=["Go."] * 2), instance)

    kinds = []
    for forged in ("2001:db8:0:1::1%x", "2001:db8:0:2::1%x"):
        values = [forged, "203.0.113.1"] if is_repeated else [f"{forged},203.0.113.1"]
        headers = [("X-Forwarded-For", value) for value in values]
        response = client.post("/chat", json=BODY, headers=headers)
        kinds.append(parse_events(response.text)[-1][1]["kind"])

    assert kinds == ["answered", "rate_limited"]


TURNSTILE_ENV = {**SECRET_ENV, "TURNSTILE_SECRET_KEY": "turnstile-test-secret"}


class FakeSiteverify:
    """Stands in for Cloudflare: accepts one good token and records each form it gets."""

    def __init__(self, failure: Exception | httpx2.Response | None = None) -> None:
        self.failure = failure
        self.forms: list[dict[str, list[str]]] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        assert str(request.url) == "https://challenges.cloudflare.com/turnstile/v0/siteverify"
        form = parse_qs(request.content.decode())
        self.forms.append(form)
        if isinstance(self.failure, Exception):
            raise self.failure
        if self.failure:
            return self.failure
        return httpx2.Response(200, json={"success": form["response"] == ["good-token"]})


def turnstile_client(
    instance: Path, model: RecordingFakeChatModel, siteverify: FakeSiteverify, **changes: Any
) -> TestClient:
    change_settings(instance, turnstile={"site_key": "site-key-1"}, **changes)
    transport = httpx2.MockTransport(siteverify)
    return make_client(model, instance, env=TURNSTILE_ENV, turnstile_transport=transport)


@pytest.mark.parametrize(
    "headers", [{}, {"X-Turnstile-Token": "bad-token"}, {"X-Turnstile-Token": "x" * 2049}]
)
def test_a_missing_or_failed_turnstile_token_is_rejected_before_any_model_call(
    instance: Path, fake_model: RecordingFakeChatModel, headers: dict[str, str]
) -> None:
    client = turnstile_client(instance, fake_model, FakeSiteverify())

    response = client.post("/chat", json=BODY, headers=headers)

    assert response.status_code == 403
    assert response.json() == {"detail": "turnstile check failed"}
    assert_no_model_call(fake_model)


@pytest.mark.parametrize(
    "failure",
    [
        httpx2.ConnectError("down"),
        httpx2.Response(500, text="oops"),
        httpx2.Response(200, text="not json"),
        httpx2.Response(200, json=["not", "an", "object"]),
    ],
)
def test_a_turnstile_outage_rejects_the_request(
    instance: Path, fake_model: RecordingFakeChatModel, failure: Exception | httpx2.Response
) -> None:
    client = turnstile_client(instance, fake_model, FakeSiteverify(failure))

    response = client.post("/chat", json=BODY, headers={"X-Turnstile-Token": "good-token"})

    assert response.status_code == 503
    assert response.json() == {"detail": "turnstile check unavailable"}
    assert_no_model_call(fake_model)


def test_a_good_turnstile_token_gets_an_answer(
    instance: Path, fake_model: RecordingFakeChatModel
) -> None:
    siteverify = FakeSiteverify()
    client = turnstile_client(instance, fake_model, siteverify)

    assert done_kinds(client, 1, headers={"X-Turnstile-Token": "good-token"}) == ["answered"]
    assert siteverify.forms == [{"secret": ["turnstile-test-secret"], "response": ["good-token"]}]


def test_the_rate_limit_runs_before_the_turnstile_check(
    instance: Path, fake_model: RecordingFakeChatModel
) -> None:
    siteverify = FakeSiteverify()
    client = turnstile_client(instance, fake_model, siteverify, limits={"messages_per_minute": 1})

    assert client.post("/chat", json=BODY).status_code == 403
    assert done_kinds(client, 1, headers={"X-Turnstile-Token": "good-token"}) == ["rate_limited"]
    assert siteverify.forms == []


def test_startup_fails_when_turnstile_is_on_without_its_secret(instance: Path) -> None:
    change_settings(instance, turnstile={"site_key": "site-key-1"})

    with pytest.raises(SettingsError, match="TURNSTILE_SECRET_KEY"):
        create_app(instance, SqliteStore(":memory:"), env=SECRET_ENV)


def test_public_settings_include_the_site_key_only_when_turnstile_is_on(
    instance: Path, client: TestClient, fake_model: RecordingFakeChatModel
) -> None:
    protected = turnstile_client(instance, fake_model, FakeSiteverify()).get("/config")

    assert protected.json()["turnstile_site_key"] == "site-key-1"
    assert "turnstile-test-secret" not in protected.text
    assert "turnstile_site_key" not in client.get("/config").json()


def visitor(content: str) -> dict[str, str]:
    return {"role": "visitor", "content": content}


def assistant(content: str) -> dict[str, str]:
    return {"role": "assistant", "content": content}


def test_a_message_over_the_length_cap_is_rejected(fake_model: RecordingFakeChatModel) -> None:
    client = make_client(fake_model)

    response = client.post("/chat", json={"turns": [visitor("a" * 501)]})

    assert response.status_code == 413
    assert response.json() == {"detail": "message longer than 500 characters"}
    assert_no_model_call(fake_model)
    assert client.post("/chat", json={"turns": [visitor("a" * 500)]}).status_code == 200


def test_only_the_last_turns_reach_the_model(instance: Path) -> None:
    change_settings(instance, limits={"turns": 3})
    model = RecordingFakeChatModel(replies=["Go."])
    turns = [visitor("q1" * 400), assistant("a1"), visitor("q2"), assistant("a2"), visitor("q3")]

    response = make_client(model, instance).post("/chat", json={"turns": turns})

    assert response.status_code == 200
    for [messages] in (model.classifier_calls, model.calls):
        assert [message.content for message in messages[1:]] == ["q2", "a2", "q3"]


def test_a_cut_conversation_still_starts_with_the_visitor(instance: Path) -> None:
    change_settings(instance, limits={"turns": 2})
    model = RecordingFakeChatModel(replies=["Go."])
    turns = [visitor("q1"), assistant("a1"), visitor("q2")]

    make_client(model, instance).post("/chat", json={"turns": turns})

    [messages] = model.calls
    assert [message.content for message in messages[1:]] == ["q2"]


def test_a_forged_long_assistant_turn_is_cut(instance: Path) -> None:
    change_settings(instance, limits={"max_tokens": 100})
    model = RecordingFakeChatModel(replies=["Go."])
    turns = [visitor("q1"), assistant("a" * 50_000), visitor("q2")]

    make_client(model, instance).post("/chat", json={"turns": turns})

    [messages] = model.calls
    assert len(messages[2].content) == 800


def test_a_huge_body_is_rejected(fake_model: RecordingFakeChatModel) -> None:
    turns = [visitor("a" * 300_000), visitor("q")]

    response = make_client(fake_model).post("/chat", json={"turns": turns})

    assert response.status_code == 413
    assert_no_model_call(fake_model)


def test_an_invalid_request_gets_a_short_error_that_does_not_echo_it(client: TestClient) -> None:
    response = client.post("/chat", json={"turns": [visitor("q"), assistant("a" * 200_000)]})

    assert response.status_code == 422
    assert response.json() == {"detail": "body: the last turn must be from the visitor"}


@pytest.mark.parametrize("effort", ["low", None])
def test_effort_from_settings_is_passed_to_the_model(instance: Path, effort: str | None) -> None:
    change_settings(instance, model={"name": "claude-haiku-5-5", "effort": effort})
    settings = load_settings(instance)

    model = build_chat_model(settings, load_secrets(settings, SECRET_ENV))

    assert isinstance(model, ChatAnthropic)
    assert model.reasoning_effort == effort


def test_max_tokens_from_settings_is_passed_to_the_model(instance: Path) -> None:
    change_settings(instance, limits={"max_tokens": 123})
    settings = load_settings(instance)

    model = build_chat_model(settings, load_secrets(settings, SECRET_ENV))

    assert isinstance(model, ChatAnthropic)
    assert model.max_tokens == 123


def test_the_model_client_never_retries_out_of_sight_of_the_budget(instance: Path) -> None:
    settings = load_settings(instance)

    model = build_chat_model(settings, load_secrets(settings, SECRET_ENV))

    assert isinstance(model, ChatAnthropic)
    assert model.max_retries == 0


PREFLIGHT = {
    "Access-Control-Request-Method": "POST",
    "Access-Control-Request-Headers": "content-type, x-turnstile-token",
}


def test_cors_allows_only_the_configured_origins(
    instance: Path, fake_model: RecordingFakeChatModel
) -> None:
    change_settings(instance, allowed_origins=[SITE])
    client = make_client(fake_model, instance)

    allowed = client.options("/chat", headers={"Origin": SITE, **PREFLIGHT})
    refused = client.options("/chat", headers={"Origin": "https://evil.example", **PREFLIGHT})

    assert allowed.status_code == 200
    assert allowed.headers["access-control-allow-origin"] == SITE
    assert refused.status_code == 400
    assert "access-control-allow-origin" not in refused.headers
    for origin, expected in ((SITE, SITE), ("https://evil.example", None)):
        response = client.get("/config", headers={"Origin": origin})
        assert response.headers.get("access-control-allow-origin") == expected


def test_a_rejection_is_readable_by_the_allowed_site(
    instance: Path, fake_model: RecordingFakeChatModel
) -> None:
    change_settings(instance, allowed_origins=[SITE])
    client = make_client(fake_model, instance)

    for content in ("a" * 501, "a" * 300_000):
        response = client.post(
            "/chat", json={"turns": [visitor(content)]}, headers={"Origin": SITE}
        )
        assert response.status_code == 413
        assert response.headers["access-control-allow-origin"] == SITE


@pytest.mark.parametrize(
    "origin",
    [
        "*",
        "https://owner.example/",
        "owner.example",
        "https://owner.example:443",
        "http://owner.example:80",
    ],
)
def test_startup_fails_on_an_allowed_origin_no_browser_would_send(
    instance: Path, origin: str
) -> None:
    change_settings(instance, allowed_origins=[origin])

    with pytest.raises(SettingsError, match="allowed_origins"):
        create_app(instance, SqliteStore(":memory:"), env=SECRET_ENV)
