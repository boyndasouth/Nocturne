"""End users (migration 010): separate memory per end user inside one role.

Each end user (X-Nocturne-User) is a memory space of its own, enforced by row-level
security. Retrieval for an end user also reads the role's shared memory (no header), read
only: their sleep cycles never change it. An account has at most MAX_END_USERS, and
DELETE /users/{id} erases one completely.
"""

from __future__ import annotations

import psycopg
import pytest

from app.auth import SupabaseVerifier
from tests.integration.conftest import FakeLLM
from tests.integration.test_accounts import ALICE, BOB, JWKS, URL, auth
from tests.integration.test_memory_layer import recall, remember, turns
from tests.integration.test_phase2 import JAN, JAN_SLEEP, db, sleep_brain

WAIT = {"params": {"wait": "true"}, "json": {"occurred_at": JAN_SLEEP.isoformat()}}


def user_h(end_user: str | None, **extra: str) -> dict[str, str]:
    return {**({"X-Nocturne-User": end_user} if end_user else {}), **extra}


def tell(client, text: str, end_user: str | None = None, **headers: str) -> dict:
    return remember(client, {"turns": turns(("user", text), at=JAN)}, user_h(end_user, **headers))


def sleep_now(client, end_user: str | None = None) -> dict:
    r = client.post("/sleep", headers=user_h(end_user), **WAIT)
    assert r.status_code == 200, r.text
    return r.json()


def notes(client, end_user: str | None = None, tier: str = "fact") -> list[str]:
    r = client.get("/memory/notes", params={"tier": tier}, headers=user_h(end_user))
    assert r.status_code == 200, r.text
    return [n["content"] for n in r.json()["items"]]


def recalled_facts(client, query: str, end_user: str | None = None) -> list[str]:
    return [
        m["content"] for m in recall(client, query, user_h(end_user))["memories"]
        if m["tier"] == "fact"
    ]  # fmt: skip


@pytest.fixture
def client(make_client):
    return make_client(sleep_llm=FakeLLM(sleep_brain), enable_auditor=False)


# --- isolation ------------------------------------------------------------------------------


def test_each_end_user_has_their_own_memory(client):
    tell(client, "I live in Austin", "ana")
    tell(client, "My exam is on Friday", "ben")

    stats = lambda u: client.get("/memory/stats", headers=user_h(u)).json()  # noqa: E731
    assert stats("ana")["pending_episodes"] == 1
    assert stats("ben")["pending_episodes"] == 1
    assert stats(None)["pending_episodes"] == 0  # the role's shared memory
    assert sleep_now(client, None)["status"] == "nothing_to_do"

    r = client.post("/sleep/all", params={"wait": "true"})
    assert r.json() == {"waiting": 2, "started": 2, "busy": 0, "failed": 0}
    assert notes(client, "ana") == ["The user lives in Austin."]
    assert notes(client, "ben") == ["The user's linear algebra exam is on Friday."]
    assert notes(client, None) == [] and notes(client, "cat") == []

    assert recalled_facts(client, "Where do I live?", "ben") == [
        "The user's linear algebra exam is on Friday."
    ]
    austin = client.get("/memory/notes", headers=user_h("ana")).json()["items"][0]["id"]
    assert client.get(f"/memory/notes/{austin}", headers=user_h("ben")).status_code == 404
    assert client.get(f"/memory/notes/{austin}").status_code == 404
    assert client.post(f"/memory/notes/{austin}/forget", headers=user_h("ben")).status_code == 404


def test_end_users_are_per_role(client):
    r = client.post("/roles", json={"id": "bot", "name": "Bot"})
    assert r.status_code == 201
    tell(client, "I live in Austin", "ana", **{"X-Nocturne-Role": "bot"})
    assert notes(client, "ana", tier="episode") == []  # the same id in the default role
    r = client.get("/memory/notes", params={"tier": "episode"},
                   headers=user_h("ana", **{"X-Nocturne-Role": "bot"}))  # fmt: skip
    assert [n["content"] for n in r.json()["items"]] == ["User: I live in Austin"]


def test_remember_dedup_is_per_end_user(client):
    body = {"session_id": "s1", "turns": turns(("user", "I live in Austin"), at=JAN)}
    assert len(remember(client, body, user_h("ana"))["episode_ids"]) == 1
    assert remember(client, body, user_h("ana"))["duplicates"] == 1
    assert len(remember(client, body, user_h("ben"))["episode_ids"]) == 1  # not a repeat


# --- shared + private -----------------------------------------------------------------------


def test_recall_reads_the_roles_shared_memory_too(client):
    tell(client, "My exam is on Friday")  # no end user: the role's shared memory
    sleep_now(client, None)
    tell(client, "I live in Austin", "ana")
    sleep_now(client, "ana")

    both = recalled_facts(client, "my exam and where I live", "ana")
    assert sorted(both) == [
        "The user lives in Austin.",
        "The user's linear algebra exam is on Friday.",
    ]
    assert recalled_facts(client, "my exam and where I live", "ben") == [
        "The user's linear algebra exam is on Friday."
    ]
    assert recalled_facts(client, "my exam and where I live") == [
        "The user's linear algebra exam is on Friday."
    ]  # the shared memory doesn't see any end user's
    # the explorer shows an end user only their own memory
    assert notes(client, "ana") == ["The user lives in Austin."]

    # /chat retrieves the same way
    r = client.post("/chat", json={"message": "When is my exam?"}, headers=user_h("ben"))
    assert r.status_code == 200, r.text
    assert any("exam" in m["preview"] for m in r.json()["retrieved"] if m["tier"] == "fact")


def test_an_end_users_sleep_never_changes_shared_memory(client, fresh_db):
    tell(client, "I live in Austin")  # shared
    sleep_now(client, None)
    tell(client, "I moved to Dallas", "ana")  # conflicts with the shared fact
    sleep_now(client, "ana")

    rows = db(
        fresh_db,
        "select end_user_id, content, status::text from memory_notes where tier = 'fact'"
        " order by end_user_id",
    )
    assert [(r["end_user_id"], r["content"], r["status"]) for r in rows] == [
        ("", "The user lives in Austin.", "active"),
        ("ana", "The user lives in Dallas.", "active"),
    ]
    # feedback can't reinforce a shared memory from an end user's space
    shared = [m for m in recall(client, "where do I live", user_h("ana"))["memories"]
              if m["content"] == "The user lives in Austin."]  # fmt: skip
    assert shared
    r = client.post("/feedback", json={"used": [shared[0]["id"]]}, headers=user_h("ana"))
    assert r.json()["reinforced"] == 0


def test_the_database_enforces_end_users(client, fresh_db):
    tell(client, "I live in Austin")  # shared
    tell(client, "My exam is on Friday", "ana")
    with psycopg.connect(fresh_db, autocommit=True) as conn:
        conn.execute("set role nocturne_app")
        conn.execute("select set_config('nocturne.owner', 'local', false)")
        conn.execute("select set_config('nocturne.end_user', 'ana', false)")
        [(content,)] = conn.execute("select content from memory_notes").fetchall()
        assert "exam" in content
        conn.execute("select set_config('nocturne.shared', 'on', false)")
        assert len(conn.execute("select content from memory_notes").fetchall()) == 2
        # shared rows are readable now, but still can't be changed or written
        n = conn.execute("update memory_notes set strength = 0.5 where end_user_id = ''").rowcount
        assert n == 0
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute(
                "insert into memory_notes (tier, content, valid_from, end_user_id)"
                " values ('episode', 'x', now(), '')"
            )
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("update memory_notes set end_user_id = 'ben'")
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("delete from memory_notes")
        conn.execute("select set_config('nocturne.end_user', 'ben', false)")
        assert [r[0] for r in conn.execute("select content from memory_notes")] == [
            "User: I live in Austin"
        ]  # ben sees only the shared row


# --- registration, the cap, listing and erasing ---------------------------------------------


def test_bad_end_user_ids_are_refused(client):
    for bad in ("a b", "x" * 129, "ana/1", "a,b"):
        r = client.post("/recall", json={"query": "x"}, headers={"X-Nocturne-User": bad})
        assert r.status_code == 400, bad


def test_the_end_user_cap(make_client):
    client = make_client(sleep_llm=FakeLLM(sleep_brain), max_end_users=2)
    tell(client, "I live in Austin", "ana")
    tell(client, "I live in Austin", "ana")  # the same end user again
    client.post("/roles", json={"id": "bot", "name": "Bot"})
    tell(client, "I live in Austin", "ana", **{"X-Nocturne-Role": "bot"})  # counts per role
    # reads, recall and feedback don't register anyone
    assert client.get("/memory/notes", headers=user_h("cat")).status_code == 200
    assert client.post("/recall", json={"query": "x"}, headers=user_h("cat")).status_code == 200
    r = client.post("/remember", json={"turns": turns(("user", "hi"))}, headers=user_h("cat"))
    assert r.status_code == 429 and "MAX_END_USERS" in r.json()["detail"]
    assert notes(client, "cat", tier="episode") == []
    tell(client, "hi")  # the shared memory is never counted


def test_list_and_forget_end_users(client, fresh_db):
    tell(client, "I live in Austin")  # shared
    sleep_now(client, None)
    tell(client, "I moved to Dallas", "ana")
    sleep_now(client, "ana")
    tell(client, "My exam is on Friday", "ana")
    tell(client, "My exam is on Friday", "ben")

    r = client.get("/users")
    assert r.status_code == 200, r.text
    users = {u["id"]: u for u in r.json()["users"]}
    assert set(users) == {"ana", "ben"} and r.json()["limit"] == 50
    assert users["ana"]["facts"] == 1 and users["ana"]["pending"] == 1
    assert users["ben"]["facts"] == 0 and users["ben"]["pending"] == 1
    assert client.get("/users/ana").json()["notes"] == users["ana"]["notes"]
    assert client.get("/users/nobody").status_code == 404

    r = client.delete("/users/ana")
    assert r.status_code == 200, r.text
    assert r.json()["deleted_notes"] > 0
    left = db(fresh_db, "select distinct end_user_id from memory_notes order by 1")
    assert [x["end_user_id"] for x in left] == ["", "ben"]
    for table in ("memory_links", "memory_versions", "sleep_cycles", "end_users"):
        col = "id" if table == "end_users" else "end_user_id"
        assert db(fresh_db, f"select 1 from {table} where {col} = 'ana'") == [], table
    assert db(fresh_db, "select 1 from sleep_cycles where end_user_id = ''")  # shared kept
    assert notes(client, None) == ["The user lives in Austin."]

    assert client.delete("/users/ana").json()["deleted_notes"] == 0  # safe to repeat
    assert [u["id"] for u in client.get("/users").json()["users"]] == ["ben"]
    # forgetting a user frees a place under the cap, and they can start over
    tell(client, "I live in Austin", "ana")
    assert notes(client, "ana", tier="episode") == ["User: I live in Austin"]


def test_forgetting_removes_leftover_sleep_checkpoints(client, fresh_db):
    tell(client, "I live in Austin", "ana")
    sleep_now(client, "ana")
    [cycle] = db(fresh_db, "select cycle_id::text as id from sleep_cycles")
    with psycopg.connect(fresh_db, autocommit=True) as conn:  # as a failed cycle leaves it
        conn.execute(
            "insert into checkpoints (thread_id, checkpoint_ns, checkpoint_id, checkpoint,"
            " metadata) values (%s, '', 'c1', '{}', '{}')",
            (cycle["id"],),
        )
    client.delete("/users/ana")
    assert db(fresh_db, "select 1 from checkpoints where thread_id = %s", cycle["id"]) == []


def test_the_browser_may_send_the_end_user_header_and_delete(make_client):
    client = make_client(cors_origins="https://app.example")
    r = client.options(
        "/users/ana",
        headers={
            "Origin": "https://app.example",
            "Access-Control-Request-Method": "DELETE",
            "Access-Control-Request-Headers": "x-nocturne-user, x-nocturne-role",
        },
    )
    assert r.status_code == 200, r.text
    assert "DELETE" in r.headers["access-control-allow-methods"]
    assert "x-nocturne-user" in r.headers["access-control-allow-headers"].lower()


# --- with accounts --------------------------------------------------------------------------


@pytest.fixture
def accounts(make_client):
    return make_client(
        sleep_llm=FakeLLM(sleep_brain),
        enable_auditor=False,
        auth_mode="supabase",
        supabase_url=URL,
        api_key="service-key",
        verifier=SupabaseVerifier(URL, jwks=JWKS),
    )


def test_an_apps_key_serves_its_end_users_and_no_other_account(accounts):
    key = accounts.post("/keys", json={"name": "app"}, headers=auth(ALICE)).json()["key"]
    app = {"Authorization": f"Bearer {key}"}
    tell(accounts, "I live in Austin", "u1", **app)
    tell(accounts, "My exam is on Friday", "u1", **auth(BOB))  # Bob's u1 is someone else

    r = accounts.get("/memory/notes", params={"tier": "episode"}, headers=user_h("u1", **app))
    assert [n["content"] for n in r.json()["items"]] == ["User: I live in Austin"]
    assert [u["id"] for u in accounts.get("/users", headers=app).json()["users"]] == ["u1"]
    assert accounts.delete("/users/u1", headers=auth(BOB)).json()["deleted_notes"] == 1
    r = accounts.get("/memory/notes", params={"tier": "episode"}, headers=user_h("u1", **app))
    assert r.json()["total"] == 1  # Alice's u1 untouched
    # the demo visitor can't erase anyone (read only)
    assert accounts.delete("/users/u1", headers={"X-Nocturne-Demo": "1"}).status_code in (401, 403)
