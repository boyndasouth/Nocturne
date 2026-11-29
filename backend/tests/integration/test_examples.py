"""The SDK demo agents (sdk/python/examples) against the real API.

Each demo's flow runs through a TestClient with the scripted sleep model and a fake chat
model, so the demos can't silently drift from the API. Skipped unless the SDK is installed.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

from tests.integration.conftest import FakeLLM
from tests.integration.test_sdk import RoleBrain

nocturne_client = pytest.importorskip("nocturne_client")
EXAMPLES = Path(__file__).resolve().parents[3] / "sdk" / "python" / "examples"
sys.path.insert(0, str(EXAMPLES))

import import_transcripts  # noqa: E402
import knowledge_update  # noqa: E402
import memory_tool_agent  # noqa: E402
import study_buddy  # noqa: E402
import support_bot  # noqa: E402
from _common import ensure_role  # noqa: E402


@pytest.fixture
def mem(make_client):
    server = make_client(sleep_llm=FakeLLM(RoleBrain()), enable_auditor=False)
    return nocturne_client.Nocturne(http=server)


class FakeChat:
    """A chat model that cites the first memory it was given, and records its calls."""

    def __init__(self, script: list[dict] | None = None) -> None:
        self.calls: list[list[dict]] = []
        self.script = list(script or [])

    def __call__(self, messages, tools=None) -> dict:
        self.calls.append(messages)
        if self.script:
            return self.script.pop(0)
        # the memories: in a tool result, or the system prompt's <memories> block
        text = str(messages[-1].get("content") or "") if messages[-1]["role"] == "tool" else ""
        text += str(messages[0].get("content") or "").split("<memories>")[-1]
        ref = re.search(r"\[(M\d+)\]", text)
        return {"role": "assistant", "content": f"From memory [{ref.group(1)}]." if ref else "?"}


def test_ensure_role_creates_once_and_updates_changes(mem):
    a = ensure_role(mem, "Demo: x", instructions="one")
    b = ensure_role(mem, "Demo: x", instructions="one")
    c = ensure_role(mem, "Demo: x", instructions="two")
    assert a.id == b.id == c.id == "demo-x"
    assert c.instructions == "two"


def test_knowledge_update_supersedes_and_replays_the_past(mem, capsys):
    current, then = knowledge_update.run(mem)
    now = {m.content: m.status for m in current.memories if m.tier == "fact"}
    assert now["The user lives in Dallas."] == "active"
    assert now.get("The user lives in Austin.", "superseded") == "superseded"
    assert "previously" in current.context.lower() or "Austin" in current.context
    past = {m.content: m.status for m in then.memories if m.tier == "fact"}
    assert past["The user lives in Austin."] == "superseded"  # true five days ago
    out = capsys.readouterr().out
    assert "1 superseded" in out
    # running it again the same day adds nothing
    again, _ = knowledge_update.run(mem)
    assert "nothing_to_do" in capsys.readouterr().out
    assert [m.content for m in again.memories if m.tier == "episode"].count(
        "User: I live in Austin\nAssistant: Noted!"
    ) <= 1


def test_study_buddy_pins_notes_and_runs_the_loop(mem, tmp_path):
    role = ensure_role(
        mem,
        study_buddy.ROLE,
        instructions=study_buddy.INSTRUCTIONS,
        extraction_focus=study_buddy.FOCUS,
    )
    buddy = mem.in_role(role.id)
    (tmp_path / "week1.md").write_text("Eigenvalues: Av = λv for a nonzero v.")
    (tmp_path / "slides.pdf").write_bytes(b"%PDF")  # not a notes file: skipped
    (tmp_path / "empty.txt").write_text("  ")
    assert study_buddy.ingest_notes(buddy, tmp_path) == 1

    llm = FakeChat()
    history: list[dict] = []
    answer = study_buddy.turn(buddy, llm, history, "What is an eigenvalue?", "study-1")
    assert answer.startswith("From memory [M")
    system = llm.calls[0][0]["content"]
    assert "Socratic study partner" in system and "Eigenvalues" in system
    episodes = buddy.recall("eigenvalue", top_k=10).memories
    pinned_ok = mem._http.get(  # noqa: SLF001
        "/memory/notes",
        params={"tier": "episode"},
        headers={"X-Nocturne-Role": role.id},
    ).json()["items"]
    pins = {("Eigenvalues" in n["content"], n["pinned"]) for n in pinned_ok}
    assert pins == {(True, True), (False, False)}  # the notes are pinned, the chat turn isn't
    assert episodes  # the turn and the notes are searchable straight away


def test_support_bot_resends_the_ticket_and_remembers_across_tickets(mem):
    role = ensure_role(mem, support_bot.ROLE, extraction_focus=support_bot.FOCUS)
    bot = mem.in_role(role.id)
    llm = FakeChat()
    first = support_bot.Ticket(1)
    _, note = support_bot.reply(bot, llm, first, "I live in Austin")
    assert note == "remembered 1 new, 0 already known"
    _, note = support_bot.reply(bot, llm, first, "Thanks")
    assert note == "remembered 1 new, 1 already known"  # the whole ticket was sent again

    bot.sleep(wait=True)
    second = support_bot.Ticket(2)
    answer, _ = support_bot.reply(bot, llm, second, "Where am I based?")
    assert "Austin" in llm.calls[-1][0]["content"] and answer.startswith("From memory")


def test_tool_agent_searches_memory_when_the_model_asks(mem):
    role = ensure_role(mem, memory_tool_agent.ROLE)
    agent = mem.in_role(role.id)
    agent.remember([("user", "I live in Austin")], session_id="t")
    agent.sleep(wait=True)

    call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "search_memory", "arguments": json.dumps({"query": "home city"})},
    }
    llm = FakeChat(script=[{"role": "assistant", "content": None, "tool_calls": [call]}])
    guide = agent.recall("hello", top_k=1).guide
    text, searches, used = memory_tool_agent.answer(agent, llm, guide, [], "Where do I live?")
    assert searches == ["home city"]
    tool_result = llm.calls[1][-1]
    assert tool_result["role"] == "tool" and "Austin" in tool_result["content"]
    assert text.startswith("From memory [M") and len(used) == 1
    assert agent.feedback(used) == 1

    # out of tool rounds: it answers with what it has
    looping = FakeChat(script=[{"role": "assistant", "content": "", "tool_calls": [call]}] * 4)
    text, searches, _ = memory_tool_agent.answer(agent, looping, guide, [], "Where do I live?")
    assert len(searches) == memory_tool_agent.MAX_TOOL_ROUNDS and text


CHATGPT_EXPORT = [
    {
        "id": "conv-1",
        "current_node": "c",
        "mapping": {
            "root": {"message": None, "parent": None},
            "s": {
                "parent": "root",
                "message": {
                    "author": {"role": "system"},
                    "content": {"parts": [""]},
                    "create_time": None,
                },
            },
            "a": {
                "parent": "s",
                "message": {
                    "author": {"role": "user"},
                    "content": {"parts": ["I live in Austin"]},
                    "create_time": 1767225600,
                },
            },
            "b": {
                "parent": "a",
                "message": {
                    "author": {"role": "assistant"},
                    "content": {"parts": ["Nice!"]},
                    "create_time": 1767225660,
                },
            },
            "x": {  # an abandoned branch: not on the path to current_node
                "parent": "a",
                "message": {
                    "author": {"role": "assistant"},
                    "content": {"parts": ["Old draft"]},
                    "create_time": 1767225650,
                },
            },
            "c": {
                "parent": "b",
                "message": {
                    "author": {"role": "user"},
                    "content": {"parts": ["My exam is on Friday"]},
                    "create_time": 1767225720,
                },
            },
        },
    }
]


def test_import_reads_formats_and_is_safe_to_rerun(mem, tmp_path):
    export = tmp_path / "conversations.json"
    export.write_text(json.dumps(CHATGPT_EXPORT))
    [conv] = list(import_transcripts.read_conversations(export))
    assert conv.id == "conv-1"
    assert [(t.role, t.content) for t in conv.turns] == [
        ("user", "I live in Austin"),
        ("assistant", "Nice!"),
        ("user", "My exam is on Friday"),
    ]
    jsonl = tmp_path / "chats.jsonl"
    jsonl.write_text(
        json.dumps({"id": "j1", "messages": [{"role": "user", "content": "I moved to Dallas"}]})
        + "\n\n"
        + json.dumps({"messages": [{"role": "robot", "content": "x"}]})
        + "\n"
    )
    plain = tmp_path / "one.json"
    plain.write_text(json.dumps([{"role": "user", "content": "hi", "timestamp": "2026-01-02"}]))
    assert [c.id for c in import_transcripts.read_conversations(jsonl)] == ["j1", "chats-2"]
    [one] = import_transcripts.read_conversations(plain)
    assert one.id == "one" and one.turns[0].occurred_at.year == 2026

    role = ensure_role(mem, import_transcripts.ROLE)
    target = mem.in_role(role.id)
    stats = import_transcripts.import_all(target, import_transcripts.read_conversations(export))
    assert (stats["conversations"], stats["new"], stats["already"]) == (1, 2, 0)
    again = import_transcripts.import_all(target, import_transcripts.read_conversations(export))
    assert (again["new"], again["already"]) == (0, 2)
    target.sleep(wait=True)
    facts = [m.content for m in target.recall("Austin exam", top_k=10).memories if m.tier == "fact"]
    assert set(facts) == {
        "The user lives in Austin.",
        "The user's linear algebra exam is on Friday.",
    }


def test_import_stops_cleanly_at_the_daily_limit(mem, capsys):
    class Limited:
        def remember(self, *_a, **_k):
            raise nocturne_client.RateLimited(429, "limit reached")

    convs = iter([import_transcripts.Conversation("c", [nocturne_client.Turn("user", "hi")])])
    stats = import_transcripts.import_all(Limited(), convs)  # type: ignore[arg-type]
    assert stats["conversations"] == 0
    assert "carries on" in capsys.readouterr().out
