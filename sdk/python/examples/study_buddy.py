"""Demo 2: a study buddy with its own role and a pinned knowledge base.

    python sdk/python/examples/study_buddy.py --notes path/to/notes      # a file or a folder
    python sdk/python/examples/study_buddy.py                            # just chat

What it shows:
  - a role ("Demo: study buddy") whose instructions make the answering model a Socratic
    tutor and whose extraction focus tells the sleep agent what's worth keeping
  - lecture notes (.md / .txt) ingested as pinned material: never forgotten, and neither
    are the facts drawn from them, however long they go unused
  - the agent loop: recall -> answer with your own model -> remember -> feedback

Chat commands: /sleep consolidates now, /quit leaves.
"""

from __future__ import annotations

import argparse
import uuid
from pathlib import Path

from _common import ChatModel, Message, chat_model, connect, ensure_role, sleep_now

from nocturne_client import Nocturne

ROLE = "Demo: study buddy"
INSTRUCTIONS = (
    "You are a Socratic study partner. Answer from the student's notes and past sessions. "
    "When the student is trying to learn something, ask one guiding question before giving "
    "the full answer. Point out when two sources disagree."
)
FOCUS = (
    "Definitions, theorems and worked results from lecture notes, which course and lecture "
    "they come from, where sources disagree, and what the student says they find confusing."
)
BASE_PROMPT = "You help a student study. Cite the memories you use with their [M#] reference."
NOTE_SUFFIXES = {".md", ".txt"}


def ingest_notes(mem: Nocturne, path: Path) -> int:
    """Every .md / .txt file under `path` as pinned material, one source per file."""
    files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
    count = 0
    for f in files:
        if f.suffix.lower() not in NOTE_SUFFIXES:
            continue
        text = f.read_text(encoding="utf-8", errors="replace").strip()
        if text:
            ids = mem.ingest(text, source=f.name, pinned=True)
            print(f"  ingested {f.name} ({len(ids)} chunks, pinned)")
            count += 1
    return count


def turn(mem: Nocturne, llm: ChatModel, history: list[Message], message: str, session: str) -> str:
    """One exchange of the agent loop."""
    recalled = mem.recall(message)
    history.append({"role": "user", "content": message})
    reply = llm(
        [{"role": "system", "content": recalled.system_prompt(BASE_PROMPT)}, *history[-12:]]
    )
    answer = str(reply.get("content") or "")
    history.append({"role": "assistant", "content": answer})
    mem.remember(history[-2:], session_id=session)
    mem.feedback(recalled.ref_ids(answer))
    return answer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--notes", type=Path, help="A notes file or folder to ingest (pinned)")
    args = parser.parse_args()

    llm = chat_model()
    with connect() as client:
        role = ensure_role(client, ROLE, instructions=INSTRUCTIONS, extraction_focus=FOCUS)
        mem = client.in_role(role.id)
        if args.notes:
            print(f"Ingesting notes from {args.notes}")
            if ingest_notes(mem, args.notes):
                sleep_now(mem)  # turn the notes into facts before the first question

        session = f"study-{uuid.uuid4().hex[:8]}"
        history: list[Message] = []
        print(f"\n{ROLE} (session {session}). /sleep to consolidate, /quit to leave.")
        while True:
            try:
                message = input("\nyou> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if message in {"/quit", "/exit"}:
                break
            if message == "/sleep":
                sleep_now(mem)
            elif message:
                print(f"\nbuddy> {turn(mem, llm, history, message, session)}")


if __name__ == "__main__":
    main()
