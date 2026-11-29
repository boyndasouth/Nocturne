"""Nocturne as another agent's memory: /remember, /recall, /feedback, and account API keys.

The agent answers with its own model, so none of these endpoints calls an LLM; the sleep
cycle consolidates remembered turns exactly as it does /chat turns.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from app.auth import SupabaseVerifier
from app.owner import owner_scope
from tests.integration.conftest import FakeLLM
from tests.integration.test_accounts import ALICE, BOB, JWKS, URL, auth
from tests.integration.test_phase2 import JAN, JAN_SLEEP, sleep_brain

WAIT = {"params": {"wait": "true"}, "json": {"occurred_at": JAN_SLEEP.isoformat()}}


def turns(*pairs: tuple[str, str], at: datetime | None = None) -> list[dict]:
    out = []
    for i, (role, content) in enumerate(pairs):
        t = {"role": role, "content": content}
        if at is not None:
            t["occurred_at"] = (at + timedelta(minutes=i)).isoformat()
        out.append(t)
    return out


@pytest.fixture
def local(make_client):
    """Accounts off: one local memory. The answer model is never used here."""
    answer = FakeLLM()
    client = make_client(llm=answer, sleep_llm=FakeLLM(sleep_brain), enable_auditor=False)
    client.answer_llm = answer  # type: ignore[attr-defined]
    return client


@pytest.fixture
def accounts(make_client):
    return make_client(
        sleep_llm=FakeLLM(sleep_brain),
        enable_auditor=False,
        auth_mode="supabase",
        supabase_url=URL,
        api_key="service-key",
        verifier=SupabaseVerifier(URL, jwks=JWKS),
        limit_turns_per_day=3,
    )


def remember(client, body: dict, headers: dict | None = None) -> dict:
    r = client.post("/remember", json=body, headers=headers or {})
    assert r.status_code == 200, r.text
    return r.json()


def recall(client, query: str, headers: dict | None = None, **kw) -> dict:
    r = client.post("/recall", json={"query": query, **kw}, headers=headers or {})
    assert r.status_code == 200, r.text
    return r.json()


# --- remember + sleep + recall: the agent loop ---------------------------------------------


def test_an_agent_loop_remembers_consolidates_and_recalls(local):
    body = remember(
        local,
        {
            "session_id": "chat-1",
            "turns": turns(
                ("system", "You are SupportBot."),
                ("user", "I live in Austin"),
                ("assistant", "Got it!"),
                ("user", "My exam is on Friday"),
                ("assistant", "Good luck."),
                at=JAN,
            ),
        },
    )
    assert len(body["episode_ids"]) == 2
    assert (body["duplicates"], body["skipped_turns"]) == (0, 1)
    assert body["remembered_left"] is None  # accounts off: no per-account limit

    assert local.post("/sleep", **WAIT).json()["cycle"]["episodes_processed"] == 2
    out = recall(local, "Where do I live?", now=(JAN + timedelta(days=2)).isoformat())
    facts = [m for m in out["memories"] if m["tier"] == "fact"]
    assert "The user lives in Austin." in [m["content"] for m in facts]
    austin = next(m for m in facts if m["content"] == "The user lives in Austin.")
    assert austin["ref"] and f"[{austin['ref']}] FACT" in out["context"]
    assert "Austin" in out["context"] and "reference like [M3]" in out["guide"]
    assert out["role"] == {"id": "default", "name": "Default", "instructions": ""}
    assert local.answer_llm.calls == []  # recall never calls an LLM

    # recall doesn't reinforce; feedback does
    before = local.get(f"/memory/notes/{austin['id']}").json()["note"]["access_count"]
    assert before == 0
    r = local.post("/feedback", json={"used": [austin["id"]]})
    assert r.status_code == 200 and r.json() == {"reinforced": 1}
    assert local.get(f"/memory/notes/{austin['id']}").json()["note"]["access_count"] == 1


def test_untimed_transcripts_keep_order_so_updates_supersede(local):
    remember(
        local,
        {"turns": turns(("user", "I live in Austin"), ("user", "ok"), ("assistant", "Sure"))},
    )
    remember(local, {"turns": turns(("user", "I moved to Dallas"))})
    clock = (datetime.now(UTC) + timedelta(minutes=1)).isoformat()
    r = local.post("/sleep", params={"wait": "true"}, json={"occurred_at": clock})
    assert r.json()["cycle"]["supersessions"] == 1
    notes = local.get("/memory/notes", params={"status": "superseded"}).json()["items"]
    assert [n["content"] for n in notes] == ["The user lives in Austin."]


def test_resending_a_transcript_skips_what_is_already_remembered(local):
    first = turns(("user", "I live in Austin"), ("assistant", "Noted."))
    a = remember(local, {"session_id": "s1", "turns": first})
    assert len(a["episode_ids"]) == 1

    # the whole transcript again, plus a new exchange
    again = [*first, *turns(("user", "My exam is on Friday"), ("assistant", "Good luck."))]
    b = remember(local, {"session_id": "s1", "turns": again})
    assert (len(b["episode_ids"]), b["duplicates"]) == (1, 1)
    # only the latest exchange, sent alone: still a repeat
    c = remember(local, {"session_id": "s1", "turns": again[2:]})
    assert (c["episode_ids"], c["duplicates"]) == ([], 1)
    # another session (or none) is new memory
    assert len(remember(local, {"session_id": "s2", "turns": first})["episode_ids"]) == 1
    assert len(remember(local, {"turns": first})["episode_ids"]) == 1
    assert local.get("/memory/notes", params={"tier": "episode"}).json()["total"] == 4


def test_recall_can_include_a_sessions_latest_turns_and_replay_the_past(local):
    remember(local, {"session_id": "a", "turns": turns(("user", "I live in Austin"), at=JAN)})
    remember(
        local,
        {"session_id": "b", "turns": turns(("user", "My exam is on Friday"), at=JAN)},
    )
    store = local.app.state.container.store

    async def latest(session: str) -> list[str]:
        with owner_scope("local"):
            return [n.content for n in await store.recent_episodes(5, session_id=session)]

    assert local.portal.call(latest, "b") == ["User: My exam is on Friday"]
    out = recall(local, "hello", recent_turns=5, session_id="b", top_k=1)
    assert "User: My exam is on Friday" in out["context"]
    early = recall(local, "Where do I live?", as_of=(JAN - timedelta(days=1)).isoformat())
    assert early["memories"] == []  # nothing was known yet


def test_remember_validates_its_input(local):
    future = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
    bad = [
        {"turns": []},
        {"turns": [{"role": "robot", "content": "x"}]},
        {"turns": [{"role": "user", "content": "x", "occurred_at": future}]},
        {"turns": [{"role": "user", "content": "x"}], "session_id": "has spaces"},
    ]
    for body in bad:
        assert local.post("/remember", json=body).status_code == 422, body
    assert local.post("/recall", json={"query": ""}).status_code == 422
    assert local.post("/feedback", json={"used": []}).status_code == 422


# --- roles and accounts ---------------------------------------------------------------------


def test_layer_endpoints_are_scoped_to_the_role(local):
    assert (
        local.post(
            "/roles", json={"id": "bot", "name": "Bot", "instructions": "Be terse."}
        ).status_code
        == 201
    )
    bot = {"X-Nocturne-Role": "bot"}
    remember(local, {"turns": turns(("user", "I live in Austin"), at=JAN)}, headers=bot)
    local.post("/sleep", headers=bot, **WAIT)
    out = recall(local, "Where do I live?", headers=bot)
    assert out["role"]["instructions"] == "Be terse."
    fact = next(m for m in out["memories"] if m["tier"] == "fact")
    assert recall(local, "Where do I live?")["memories"] == []  # default role: empty
    r = local.post("/feedback", json={"used": [fact["id"]]})  # wrong role: ignored
    assert r.json() == {"reinforced": 0}


def test_api_keys_act_for_their_account_and_role(accounts):
    r = accounts.post("/roles", json={"id": "bot", "name": "Bot"}, headers=auth(ALICE))
    assert r.status_code == 201
    r = accounts.post("/keys", json={"name": "any role"}, headers=auth(ALICE))
    assert r.status_code == 201, r.text
    key, any_role = r.json()["key"], r.json()
    assert key.startswith("nk_") and any_role["prefix"] == key[:9]
    bot_key = accounts.post(
        "/keys", json={"name": "bot only", "role_id": "bot"}, headers=auth(ALICE)
    ).json()["key"]
    nope = accounts.post("/keys", json={"name": "x", "role_id": "nope"}, headers=auth(ALICE))
    assert nope.status_code == 404

    bearer = {"Authorization": f"Bearer {key}"}
    remember(accounts, {"turns": turns(("user", "I live in Austin"), at=JAN)}, headers=bearer)
    # as X-API-Key too, and in a role
    hdr = {"X-API-Key": key, "X-Nocturne-Role": "bot"}
    remember(accounts, {"turns": turns(("user", "My exam is on Friday"), at=JAN)}, headers=hdr)
    # the role-bound key works in its role, with or without the header, and nowhere else
    only = {"Authorization": f"Bearer {bot_key}"}
    episodes = accounts.get("/memory/notes", params={"tier": "episode"}, headers=only).json()
    assert [n["content"] for n in episodes["items"]] == ["User: My exam is on Friday"]
    other = accounts.get("/memory/notes", headers={**only, "X-Nocturne-Role": "default"})
    assert other.status_code == 403
    # it's Alice's memory, not Bob's
    alice = accounts.get("/memory/notes", params={"tier": "episode"}, headers=auth(ALICE))
    assert [n["content"] for n in alice.json()["items"]] == ["User: I live in Austin"]
    bob = accounts.get("/memory/notes", params={"tier": "episode"}, headers=auth(BOB))
    assert bob.json()["total"] == 0

    # keys can't manage keys; listing shows no secrets
    assert accounts.get("/keys", headers=bearer).status_code == 403
    assert accounts.post("/keys", json={"name": "x"}, headers=bearer).status_code == 403
    listed = accounts.get("/keys", headers=auth(ALICE)).json()
    assert [k["name"] for k in listed] == ["any role", "bot only"]
    assert all("key" not in k and k["last_used_at"] for k in listed)
    assert accounts.get("/keys", headers=auth(BOB)).json() == []
    assert accounts.post(f"/keys/{any_role['id']}/revoke", headers=auth(BOB)).status_code == 404

    r = accounts.post(f"/keys/{any_role['id']}/revoke", headers=auth(ALICE))
    assert r.status_code == 200 and r.json()["revoked"]
    assert accounts.post("/recall", json={"query": "x"}, headers=bearer).status_code == 401
    bogus = {"Authorization": "Bearer nk_not-a-real-key"}
    assert accounts.post("/recall", json={"query": "x"}, headers=bogus).status_code == 401


def test_remembered_exchanges_have_a_daily_limit_per_account(accounts):
    three = turns(("user", "a"), ("user", "b"), ("assistant", "ok"), ("user", "c"), ("user", "d"))
    body = remember(accounts, {"session_id": "s", "turns": three}, headers=auth(ALICE))
    assert (len(body["episode_ids"]), body["remembered_left"]) == (2, 1)
    again = remember(accounts, {"session_id": "s", "turns": three}, headers=auth(ALICE))
    assert again["remembered_left"] == 1  # repeats don't count
    two = turns(("user", "e"), ("assistant", "ok"), ("user", "f"))
    r = accounts.post("/remember", json={"turns": two}, headers=auth(ALICE))
    assert r.status_code == 429 and "2 new exchanges" in r.json()["detail"]  # all or nothing
    remember(accounts, {"turns": turns(("user", "e"))}, headers=auth(ALICE))
    r = accounts.post("/remember", json={"turns": turns(("user", "f"))}, headers=auth(ALICE))
    assert r.status_code == 429
    episodes = accounts.get("/memory/notes", params={"tier": "episode"}, headers=auth(ALICE))
    assert episodes.json()["total"] == 3
    assert remember(accounts, {"turns": turns(("user", "f"))}, headers=auth(BOB))["episode_ids"]


def test_keys_need_accounts(local):
    r = local.post("/keys", json={"name": "x"})
    assert r.status_code == 403  # accounts off: no signed-in session to manage keys with
