"""The Python SDK (sdk/python) against the real API: an agent loop end to end.

Skipped unless the SDK is installed (CI installs it: pip install -e sdk/python)."""

from __future__ import annotations

from datetime import timedelta

import pytest

from tests.integration.conftest import FakeLLM
from tests.integration.test_phase2 import JAN, JAN_SLEEP, sleep_brain

nocturne_client = pytest.importorskip("nocturne_client")

FOCUS_MARK = "\n\nExtraction focus, set by the user"


class RoleBrain:
    """The scripted sleep LLM, recording each extraction call's focus block (if any)."""

    def __init__(self) -> None:
        self.focus: list[str] = []

    def __call__(self, messages) -> str:
        system = messages[0]["content"]
        if FOCUS_MARK in system:
            system, block = system.split(FOCUS_MARK, 1)
            self.focus.append(block)
            messages = [{**messages[0], "content": system}, *messages[1:]]
        return sleep_brain(messages)


def test_agent_loop_through_the_sdk(make_client):
    brain = RoleBrain()
    server = make_client(sleep_llm=FakeLLM(brain), enable_auditor=False)
    mem = nocturne_client.Nocturne(http=server)  # a TestClient is an httpx.Client
    role = mem.create_role(
        "Support bot", instructions="Be terse.", extraction_focus="Customer setup."
    )
    assert role.id == "support-bot"
    bot = mem.in_role(role.id)

    # turn 1: nothing known yet
    first = bot.recall("Hi, I live in Austin", now=JAN)
    assert first.memories == [] and "(no memories yet)" in first.system_prompt()
    out = bot.remember(
        [
            nocturne_client.Turn("user", "I live in Austin", occurred_at=JAN),
            ("assistant", "Thanks, noted."),
        ],
        session_id="ticket-9",
    )
    assert len(out.episode_ids) == 1
    again = bot.remember(
        [
            nocturne_client.Turn("user", "I live in Austin", occurred_at=JAN),
            ("assistant", "Thanks, noted."),
        ],
        session_id="ticket-9",
    )
    assert (again.episode_ids, again.duplicates) == ([], 1)

    # overnight
    assert (
        server.post(
            "/sleep",
            params={"wait": "true"},
            json={"occurred_at": JAN_SLEEP.isoformat()},
            headers={"X-Nocturne-Role": role.id},
        ).json()["status"]
        == "succeeded"
    )

    # turn 2: the agent's own model answers from the recalled memory
    r = bot.recall("Where do I live?", now=JAN + timedelta(days=1))
    fact = next(m for m in r.memories if m.tier == "fact")
    assert fact.content == "The user lives in Austin."
    prompt = r.system_prompt("You are SupportBot.")
    assert "Be terse." in prompt and f"[{fact.ref}]" in prompt
    answer = f"You live in Austin [{fact.ref}]."  # what the agent's LLM would say
    assert bot.feedback(r.ref_ids(answer)) == 1
    # the default role knows nothing of it
    assert mem.recall("Where do I live?").memories == []


def test_an_app_with_many_users_through_the_sdk(make_client):
    server = make_client(sleep_llm=FakeLLM(sleep_brain), enable_auditor=False)
    app = nocturne_client.Nocturne(http=server)
    app.remember([nocturne_client.Turn("user", "My exam is on Friday", occurred_at=JAN)])
    app.sleep(wait=True)  # the role's shared memory

    ana, ben = app.for_user("ana"), app.for_user("ben")
    ana.remember([nocturne_client.Turn("user", "I live in Austin", occurred_at=JAN)])
    ben.remember([nocturne_client.Turn("user", "I moved to Dallas", occurred_at=JAN)])
    ana.sleep(wait=True)
    ben.sleep(wait=True)

    def facts(mem) -> list[str]:
        r = mem.recall("exam? where do I live?", now=JAN_SLEEP + timedelta(days=1))
        return sorted(m.content for m in r.memories if m.tier == "fact")

    assert facts(ana) == [
        "The user lives in Austin.",
        "The user's linear algebra exam is on Friday.",
    ]
    assert facts(ben) == [
        "The user lives in Dallas.",
        "The user's linear algebra exam is on Friday.",
    ]
    assert sorted(u.id for u in app.users()) == ["ana", "ben"]

    assert app.forget_user("ana") > 0
    assert facts(ana) == ["The user's linear algebra exam is on Friday."]
    assert [u.id for u in app.users()] == ["ben"]
