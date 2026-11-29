"""Demo 1: a fact changes, and the memory keeps up. No chat model needed.

    python sdk/python/examples/knowledge_update.py

What it shows, in its own role ("Demo: knowledge update"):
  1. remember "I live in Austin" (said ten days ago), then sleep: it becomes a fact
  2. remember "I moved to Dallas", then sleep: the Austin fact is superseded, not deleted
  3. recall now: Dallas is current, and Austin appears as what it used to be
  4. ask about the past ("five days ago"): the superseded Austin fact comes back, because it
     was true then

This is the core thing naive RAG gets wrong: both sentences would come back for "Where do I
live?" with nothing to say which is current. Runs two manual sleep cycles.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from _common import connect, ensure_role, sleep_now

from nocturne_client import Nocturne, Recall, Turn

ROLE = "Demo: knowledge update"
QUESTION = "Where do I live?"
PAST_QUESTION = "Where did I live 5 days ago?"


def show(title: str, r: Recall) -> None:
    print(f"\n{title}")
    facts = [m for m in r.memories if m.tier == "fact"]
    if not facts:
        print("  (no facts)")
    for m in facts:
        until = f" until {m.valid_to:%Y-%m-%d}" if m.valid_to else ""
        print(f"  [{m.status}] {m.content} (since {m.valid_from:%Y-%m-%d}{until})")


def run(mem: Nocturne) -> tuple[Recall, Recall]:
    role = ensure_role(mem, ROLE)
    mem = mem.in_role(role.id)
    # Whole-day timestamps: running the demo again the same day stores nothing new.
    today = datetime.now(UTC).replace(hour=9, minute=0, second=0, microsecond=0)
    if today > datetime.now(UTC):
        today -= timedelta(days=1)

    print("Remembering: 'I live in Austin' (ten days ago)")
    mem.remember(
        [
            Turn("user", "I live in Austin", occurred_at=today - timedelta(days=10)),
            Turn("assistant", "Noted!", occurred_at=today - timedelta(days=10)),
        ],
        session_id="knowledge-update-1",
    )
    sleep_now(mem)

    print("\nRemembering: 'I moved to Dallas' (just now)")
    mem.remember(
        [
            Turn("user", "I moved to Dallas", occurred_at=today),
            Turn("assistant", "Congrats on the move!", occurred_at=today),
        ],
        session_id="knowledge-update-2",
    )
    sleep_now(mem)

    current = mem.recall(QUESTION)
    show(f"Recall now: {QUESTION!r}", current)
    # A time phrase in the query brings back facts that were true then, superseded or not.
    then = mem.recall(PAST_QUESTION)
    show(f"Recall: {PAST_QUESTION!r}", then)
    print("\nThe context block your agent would put in its prompt:\n")
    print(current.context)
    return current, then


if __name__ == "__main__":
    with connect() as client:
        run(client)
