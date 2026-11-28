"""Roles (migration 008): each role is its own memory space, enforced by row-level security.
The role's text reaches only the Responder and the Extractor; its decay multiplier scales
new notes' τ; pinned documents and the facts drawn from them are never archived."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import psycopg
import pytest

from app.agents.sleep.trigger import IdleTrigger, TriggerPolicy
from tests.integration.conftest import FakeLLM
from tests.integration.test_phase2 import JAN, JAN_SLEEP, db, sleep_brain

FOCUS_MARK = "\n\nExtraction focus"


def role_h(role: str | None) -> dict[str, str]:
    return {"X-Nocturne-Role": role} if role else {}


def say(client, message: str, role: str | None = None, when: datetime = JAN):
    r = client.post(
        "/chat",
        json={"message": message, "occurred_at": when.isoformat()},
        headers=role_h(role),
    )
    assert r.status_code == 200, r.text
    return r.json()


def sleep_now(client, role: str | None = None, when: datetime = JAN_SLEEP):
    r = client.post(
        "/sleep",
        params={"wait": "true"},
        json={"occurred_at": when.isoformat()},
        headers=role_h(role),
    )
    assert r.status_code == 200, r.text
    return r.json()


def facts(client, role: str | None = None) -> list[str]:
    r = client.get("/memory/notes", headers=role_h(role))
    assert r.status_code == 200, r.text
    return [n["content"] for n in r.json()["items"]]


def new_role(client, name: str, **kw) -> str:
    r = client.post("/roles", json={"name": name, **kw})
    assert r.status_code == 201, r.text
    return r.json()["id"]


class FocusBrain:
    """sleep_brain, recording the extraction focus each extractor call carried."""

    def __init__(self) -> None:
        self.focuses: list[str | None] = []

    def __call__(self, messages) -> str:
        system = messages[0]["content"]
        if FOCUS_MARK in system:
            base, block = system.split(FOCUS_MARK, 1)
            self.focuses.append(block.split("<focus>\n", 1)[1].split("\n</focus>", 1)[0])
            messages = [{**messages[0], "content": base}, *messages[1:]]
        elif "Episodes (oldest first)" in messages[-1]["content"]:
            self.focuses.append(None)
        return sleep_brain(messages)


@pytest.fixture
def client(make_client):
    return make_client(sleep_llm=FakeLLM(sleep_brain), enable_auditor=False)


# --- the API --------------------------------------------------------------------------------


def test_roles_api(client):
    [default] = client.get("/roles").json()
    assert default["id"] == "default" and default["name"] == "Default"

    r = client.post("/roles", json={"name": "Support agent", "decay_multiplier": 2})
    assert r.status_code == 201, r.text
    assert r.json()["id"] == "support-agent" and r.json()["decay_multiplier"] == 2.0
    assert new_role(client, "Support agent") == "support-agent-2"  # same name: numbered
    assert [x["id"] for x in client.get("/roles").json()] == [
        "default", "support-agent", "support-agent-2",
    ]  # fmt: skip

    r = client.patch("/roles/support-agent", json={"instructions": "Be brief."})
    assert r.status_code == 200 and r.json()["instructions"] == "Be brief."
    assert r.json()["name"] == "Support agent"  # untouched fields stay
    r = client.patch("/roles/default", json={"name": "Study companion"})
    assert r.status_code == 200 and r.json()["id"] == "default"  # default gets its row
    assert client.get("/roles").json()[0]["name"] == "Study companion"

    assert client.post("/roles", json={"name": "x", "decay_multiplier": 9}).status_code == 422
    assert client.post("/roles", json={"name": "x", "instructions": "y" * 2001}).status_code == 422
    assert client.patch("/roles/nope", json={"name": "x"}).status_code == 404
    assert client.post("/roles/default/archive").status_code == 400

    r = client.post("/roles/support-agent-2/archive")
    assert r.status_code == 200 and r.json()["archived"]
    assert "support-agent-2" not in [x["id"] for x in client.get("/roles").json()]
    archived = client.get("/roles", params={"include_archived": "true"}).json()
    assert "support-agent-2" in [x["id"] for x in archived]
    assert client.patch("/roles/support-agent-2", json={"name": "x"}).status_code == 404
    # its id stays taken, and its memory can't be used any more
    assert new_role(client, "Support agent") == "support-agent-3"
    assert client.get("/memory/notes", headers=role_h("support-agent-2")).status_code == 410
    assert client.get("/memory/notes", headers=role_h("nope")).status_code == 404
    assert client.get("/memory/notes", headers=role_h("Bad Id")).status_code == 400


def test_role_cap(make_client):
    client = make_client(max_roles=3)
    new_role(client, "A")
    new_role(client, "B")
    r = client.post("/roles", json={"name": "C"})
    assert r.status_code == 409 and "up to 3 roles" in r.json()["detail"]
    client.post("/roles/a/archive")
    new_role(client, "C")  # archiving makes room


# --- isolation (design §5) ------------------------------------------------------------------


def test_a_fact_told_to_one_role_stays_in_that_role(client):
    study = new_role(client, "Study")
    support = new_role(client, "Support")

    say(client, "I live in Austin", role=study)
    stats = client.get("/memory/stats", headers=role_h(study)).json()
    assert stats["pending_episodes"] == 1
    # not counted in another role's pending sleep work...
    for other in (support, None):
        assert client.get("/memory/stats", headers=role_h(other)).json()["pending_episodes"] == 0
    assert sleep_now(client, support)["status"] == "nothing_to_do"

    assert sleep_now(client, study)["cycle"]["episodes_processed"] == 1
    assert facts(client, study) == ["The user lives in Austin."]
    # ...not visible in its explorer, graph, cycles or turns...
    assert facts(client, support) == [] and facts(client) == []
    h = role_h(support)
    assert client.get("/memory/notes", params={"tier": "episode"}, headers=h).json()["total"] == 0
    assert client.get("/memory/graph", headers=h).json()["nodes"] == []
    assert client.get("/sleep/cycles", headers=h).json() == []
    austin = client.get("/memory/notes", headers=role_h(study)).json()["items"][0]["id"]
    assert client.get(f"/memory/notes/{austin}", headers=h).status_code == 404
    assert client.post(f"/memory/notes/{austin}/forget", headers=h).status_code == 404
    # ...and not retrievable there
    answer = say(client, "Where do I live? Austin?", role=support)
    assert all("Austin" not in m["preview"] for m in answer["retrieved"] if m["tier"] == "fact")


def test_sleep_all_and_the_idle_trigger_run_each_role_separately(make_client):
    client = make_client(sleep_llm=FakeLLM(sleep_brain), enable_auditor=False)
    support = new_role(client, "Support")
    say(client, "I live in Austin")
    say(client, "My exam is on Friday", role=support)

    r = client.post("/sleep/all", params={"wait": "true"})
    assert r.status_code == 200, r.text
    assert r.json() == {"waiting": 2, "started": 2, "busy": 0, "failed": 0}
    assert facts(client) == ["The user lives in Austin."]
    assert facts(client, support) == ["The user's linear algebra exam is on Friday."]


def test_idle_trigger_is_keyed_by_space(make_client):
    client = make_client(sleep_llm=FakeLLM(sleep_brain), enable_auditor=False)
    support = new_role(client, "Support")
    say(client, "I live in Austin")
    say(client, "My exam is on Friday", role=support)
    c = client.app.state.container
    policy = TriggerPolicy(idle_seconds=0, idle_min_episodes=1, backlog_episodes=99)
    trigger = IdleTrigger(c.sleep_runner, c.store, c.activity, policy)
    assert client.portal.call(trigger.tick)  # on the app's event loop, where its pool lives
    assert facts(client) == ["The user lives in Austin."]
    assert facts(client, support) == ["The user's linear algebra exam is on Friday."]


def test_the_database_enforces_roles(client, fresh_db):
    support = new_role(client, "Support")
    say(client, "I live in Austin")
    say(client, "My exam is on Friday", role=support)
    with psycopg.connect(fresh_db, autocommit=True) as conn:
        conn.execute("set role nocturne_app")
        conn.execute("select set_config('nocturne.owner', 'local', false)")
        # no role set: the default role
        [(content,)] = conn.execute("select content from memory_notes").fetchall()
        assert "Austin" in content
        conn.execute("select set_config('nocturne.role', %s, false)", (support,))
        [(content,)] = conn.execute("select content from memory_notes").fetchall()
        assert "exam" in content
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("update memory_notes set role_id = 'default'")
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute(
                "insert into memory_notes (tier, content, valid_from, role_id)"
                " values ('episode', 'x', now(), 'default')"
            )


# --- what a role changes --------------------------------------------------------------------


def test_role_instructions_reach_the_responder_only(make_client):
    chat_llm = FakeLLM()
    brain = FocusBrain()
    sleep_llm = FakeLLM(brain)
    client = make_client(chat_llm, sleep_llm=sleep_llm, enable_auditor=False)
    support = new_role(
        client,
        "Support",
        instructions="You are a support agent for Acme routers.",
        extraction_focus="The customer's router model and issues.",
    )
    say(client, "I live in Austin", role=support)
    system = chat_llm.calls[-1][0]["content"]
    assert "<role>\nYou are a support agent for Acme routers.\n</role>" in system
    assert "study and research companion" not in system

    say(client, "My exam is on Friday")  # the default role: the built-in prompt
    assert "<role>" not in chat_llm.calls[-1][0]["content"]
    assert "study and research companion" in chat_llm.calls[-1][0]["content"]

    sleep_now(client, support)
    sleep_now(client)
    assert brain.focuses == ["The customer's router model and issues.", None]
    # dedup / contradiction / the rest never see role text
    sleep_systems = [m[0]["content"] for m in sleep_llm.calls]
    assert sum("<focus>" in s for s in sleep_systems) == 1
    assert not any("<role>" in s for s in sleep_systems)


def test_decay_multiplier_scales_new_notes(client, fresh_db):
    slow = new_role(client, "Slow", decay_multiplier=2)
    fast = new_role(client, "Fast", decay_multiplier=0.5)
    say(client, "I live in Austin", role=slow)
    say(client, "I moved to Dallas", role=fast)
    say(client, "My exam is on Friday")
    rows = db(fresh_db, "select role_id, decay_tau_days from memory_notes order by role_id")
    assert {r["role_id"]: r["decay_tau_days"] for r in rows} == {
        "default": 30.0, fast: 15.0, slow: 60.0,
    }  # fmt: skip
    sleep_now(client, slow)
    [fact] = db(fresh_db, "select decay_tau_days from memory_notes where tier = 'fact'")
    assert fact["decay_tau_days"] == 60.0


def test_pinned_documents_and_their_facts_are_never_forgotten(make_client, fresh_db):
    client = make_client(
        sleep_llm=FakeLLM(sleep_brain), enable_auditor=False, enable_abstractor=False
    )
    t0 = datetime.now(UTC).replace(microsecond=0)
    r = client.post("/ingest", json={"text": "User: I live in Austin", "pinned": True})
    assert r.status_code == 200, r.text
    say(client, "My exam is on Friday", when=t0)
    sleep_now(client, when=t0 + timedelta(hours=1))
    pinned = {
        r["content"]: r["pinned"]
        for r in db(fresh_db, "select content, pinned from memory_notes where tier = 'fact'")
    }
    assert pinned == {
        "The user lives in Austin.": True,  # drawn from a pinned document
        "The user's linear algebra exam is on Friday.": False,
    }
    notes = client.get("/memory/notes").json()["items"]
    assert {n["content"]: n["pinned"] for n in notes} == pinned

    later = t0 + timedelta(days=730)  # far past both archive thresholds
    say(client, "hello", when=later)
    sleep_now(client, when=later + timedelta(hours=1))
    rows = db(fresh_db, "select content, status::text from memory_notes")

    def status(prefix: str) -> str:
        [s] = [r["status"] for r in rows if r["content"].startswith(prefix)]
        return s

    assert status("User: I live in Austin") == "active"  # the pinned document
    assert status("The user lives in Austin.") == "active"
    assert status("The user's linear algebra exam") == "archived"
    assert status("User: My exam is on Friday") == "archived"
