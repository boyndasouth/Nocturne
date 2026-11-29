"""The client against a fake server (httpx.MockTransport): what it sends, what it returns."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import httpx
import pytest

from nocturne_client import AsyncNocturne, Nocturne, NotFound, RateLimited, Turn

RECALL = {
    "context": "Relevant memories (most relevant first):\n[M1] FACT (true since 2026-01-10) "
    "The user lives in Austin.",
    "guide": "You have long-term memory about the user.",
    "memories": [
        {"id": "n1", "ref": "M1", "tier": "fact", "status": "active",
         "content": "The user lives in Austin.", "valid_from": "2026-01-10T09:00:00Z",
         "valid_to": None, "recorded_at": "2026-01-11T03:00:00Z", "score": 0.81,
         "via": "search"},
        {"id": "n2", "ref": None, "tier": "episode", "status": "archived", "content": "x",
         "valid_from": "2026-01-01T00:00:00Z", "valid_to": None,
         "recorded_at": "2026-01-01T00:00:00Z", "score": 0.1, "via": "fallback"},
    ],
    "role": {"id": "bot", "name": "Bot", "instructions": "Be terse."},
}  # fmt: skip


class Server:
    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if path == "/recall":
            return httpx.Response(200, json=RECALL)
        if path == "/remember":
            body = json.loads(request.content)
            n = sum(1 for t in body["turns"] if t["role"] == "user")
            return httpx.Response(
                200,
                json={"episode_ids": [f"e{i}" for i in range(n)], "duplicates": 0,
                      "skipped_turns": 0, "remembered_left": 7},
            )  # fmt: skip
        if path == "/feedback":
            return httpx.Response(
                200, json={"reinforced": len(json.loads(request.content)["used"])}
            )
        if path == "/users" and request.method == "GET":
            return httpx.Response(
                200,
                json={"users": [{"id": "u1", "notes": 3, "facts": 1, "pending": 2,
                                 "created_at": "2026-01-10T09:00:00Z", "last_at": None}],
                      "limit": 50},
            )  # fmt: skip
        if path.startswith("/users/") and request.method == "DELETE":
            return httpx.Response(200, json={"id": path[7:], "deleted_notes": 4})
        if path.startswith("/roles/gone"):
            return httpx.Response(404, json={"detail": "role 'gone' not found"})
        if path == "/ingest":
            return httpx.Response(429, json={"detail": "limit reached"})
        return httpx.Response(500, text="boom")

    def body(self, i: int = -1) -> dict:
        return json.loads(self.requests[i].content)


@pytest.fixture
def server() -> Server:
    return Server()


def client(server: Server, **kw) -> Nocturne:
    return Nocturne(
        "https://mem.example/", http=httpx.Client(transport=httpx.MockTransport(server)), **kw
    )


def test_auth_and_role_headers(server):
    client(server, api_key="nk_abc", role="bot").recall("hi")
    h = server.requests[-1].headers
    assert h["authorization"] == "Bearer nk_abc" and h["x-nocturne-role"] == "bot"
    assert str(server.requests[-1].url) == "https://mem.example/recall"

    client(server, api_key="local-secret").recall("hi")  # a server with accounts off
    h = server.requests[-1].headers
    assert h["x-api-key"] == "local-secret" and "authorization" not in h
    assert "x-nocturne-role" not in h
    client(server, token="jwt").in_role("study").recall("hi")
    h = server.requests[-1].headers
    assert h["authorization"] == "Bearer jwt" and h["x-nocturne-role"] == "study"


def test_end_user_header_and_helpers(server):
    app = client(server, api_key="nk_abc", role="bot")
    app.for_user("cust-42").recall("hi")
    h = server.requests[-1].headers
    assert h["x-nocturne-user"] == "cust-42" and h["x-nocturne-role"] == "bot"
    app.for_user("cust-42").in_role("study").recall("hi")  # in_role keeps the end user
    h = server.requests[-1].headers
    assert h["x-nocturne-user"] == "cust-42" and h["x-nocturne-role"] == "study"
    app.for_user("cust-42").for_user(None).recall("hi")  # back to the shared memory
    assert "x-nocturne-user" not in server.requests[-1].headers

    [u] = app.users()
    assert (u.id, u.notes, u.facts, u.pending) == ("u1", 3, 1, 2)
    assert u.created_at == datetime(2026, 1, 10, 9, tzinfo=UTC) and u.last_at is None
    assert app.forget_user("u1") == 4
    assert server.requests[-1].method == "DELETE"
    assert str(server.requests[-1].url) == "https://mem.example/users/u1"


async def test_async_end_user_helpers(server):
    mem = AsyncNocturne(
        "https://mem.example", http=httpx.AsyncClient(transport=httpx.MockTransport(server))
    )
    await mem.for_user("u1").recall("hi")
    assert server.requests[-1].headers["x-nocturne-user"] == "u1"
    assert [u.id for u in await mem.users()] == ["u1"]
    assert await mem.forget_user("u1") == 4


def test_recall_builds_a_system_prompt_and_finds_cited_ids(server):
    when = datetime(2026, 3, 1, tzinfo=UTC)
    r = client(server).recall("Where do I live?", top_k=5, as_of=when, session_id="s")
    assert server.body() == {"query": "Where do I live?", "top_k": 5, "session_id": "s",
                             "as_of": "2026-03-01T00:00:00+00:00"}  # fmt: skip
    assert [m.id for m in r.memories] == ["n1", "n2"]
    assert r.memories[0].valid_from == datetime(2026, 1, 10, 9, tzinfo=UTC)
    prompt = r.system_prompt("You are SupportBot.")
    assert prompt.startswith("You are SupportBot.\n\nYou have long-term memory")
    assert "<role>\nBe terse.\n</role>" in prompt
    assert prompt.endswith("The user lives in Austin.\n</memories>")
    assert "<role>" not in r.system_prompt(include_role=False)
    assert r.ref_ids("You live in Austin [M1]. [M1]") == ["n1"]
    assert r.ref_ids("No idea.") == []


def test_remember_accepts_turns_pairs_and_openai_messages(server):
    at = datetime(2026, 1, 10, 9, tzinfo=UTC)
    out = client(server).remember(
        [
            Turn("user", "I live in Austin", occurred_at=at),
            ("assistant", "Noted."),
            {"role": "user", "content": "thanks"},
            {"role": "tool", "content": None},  # OpenAI tool-call messages can be empty
        ],
        session_id="chat-1",
    )
    assert server.body() == {
        "session_id": "chat-1",
        "turns": [
            {"role": "user", "content": "I live in Austin", "occurred_at": at.isoformat()},
            {"role": "assistant", "content": "Noted."},
            {"role": "user", "content": "thanks"},
            {"role": "tool", "content": ""},
        ],
    }
    assert out.episode_ids == ["e0", "e1"] and out.remembered_left == 7


def test_feedback_dedups_and_skips_empty(server):
    c = client(server)
    assert c.feedback([]) == 0 and server.requests == []
    assert c.feedback(["a", "b", "a"]) == 2
    assert server.body() == {"used": ["a", "b"]}


def test_errors_are_typed(server):
    c = client(server)
    with pytest.raises(NotFound) as e:
        c.archive_role("gone")
    assert e.value.status == 404 and "gone" in e.value.detail
    with pytest.raises(RateLimited):
        c.ingest("notes")
    with pytest.raises(Exception) as e:
        c.sleep()
    assert getattr(e.value, "status", None) == 500


async def test_async_client_matches(server):
    http = httpx.AsyncClient(transport=httpx.MockTransport(server))
    async with AsyncNocturne("https://mem.example", api_key="nk_x", role="bot", http=http) as c:
        r = await c.recall("hi")
        assert r.role_instructions == "Be terse."
        out = await c.remember([("user", "hi")], session_id="s")
        assert out.episode_ids == ["e0"]
        assert await c.feedback(["n1"]) == 1
    assert server.requests[0].headers["x-nocturne-role"] == "bot"
