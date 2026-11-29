"""Demo 5: import existing conversations into a memory. No chat model needed.

    python sdk/python/examples/import_transcripts.py conversations.json        # ChatGPT export
    python sdk/python/examples/import_transcripts.py chats.jsonl --sleep        # generic format

Formats:
  - a ChatGPT data export's conversations.json (Settings > Data controls > Export)
  - .jsonl, one conversation per line: {"id": "...", "messages": [{"role", "content",
    "occurred_at"?}, ...]}
  - .json holding one such conversation, or a plain list of messages

Each conversation is sent to /remember as its own session, with its original timestamps,
so the sleep agent knows when things were said. Re-running is safe: exchanges already
imported are skipped. With accounts on, new exchanges count against the daily limit
(LIMIT_TURNS_PER_DAY); if it's reached, the import stops, and running it again tomorrow
carries on where it stopped.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from _common import connect, ensure_role, sleep_now

from nocturne_client import Nocturne, RateLimited, Turn

ROLE = "Demo: imported chats"
BATCH = 400  # turns per /remember call (the API takes up to 500)


@dataclass
class Conversation:
    id: str
    turns: list[Turn]


def _when(value: Any) -> datetime | None:
    if value in (None, ""):
        return None
    if isinstance(value, int | float):
        return datetime.fromtimestamp(value, UTC)
    d = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return d if d.tzinfo else d.replace(tzinfo=UTC)


def _turn(m: dict[str, Any]) -> Turn | None:
    role = m.get("role")
    content = m.get("content")
    if role not in {"user", "assistant", "system", "tool"} or not isinstance(content, str):
        return None
    return Turn(role, content, occurred_at=_when(m.get("occurred_at") or m.get("timestamp")))


def _chatgpt(conv: dict[str, Any]) -> Conversation:
    """The branch the user ended on: walk back from current_node through the parents."""
    mapping: dict[str, Any] = conv.get("mapping") or {}
    node_id = conv.get("current_node")
    chain: list[dict[str, Any]] = []
    while node_id and node_id in mapping:
        node = mapping[node_id]
        if node.get("message"):
            chain.append(node["message"])
        node_id = node.get("parent")
    turns: list[Turn] = []
    for msg in reversed(chain):
        role = (msg.get("author") or {}).get("role")
        parts = (msg.get("content") or {}).get("parts") or []
        text = "\n".join(p for p in parts if isinstance(p, str)).strip()
        if role in {"user", "assistant"} and text:
            turns.append(Turn(role, text, occurred_at=_when(msg.get("create_time"))))
    return Conversation(id=str(conv.get("id") or conv.get("conversation_id") or ""), turns=turns)


def _generic(obj: Any, fallback_id: str) -> Conversation:
    messages = obj if isinstance(obj, list) else obj.get("messages", [])
    turns = [t for t in (_turn(m) for m in messages if isinstance(m, dict)) if t]
    cid = fallback_id if isinstance(obj, list) else str(obj.get("id") or fallback_id)
    return Conversation(id=cid, turns=turns)


def read_conversations(path: Path) -> Iterator[Conversation]:
    if path.suffix == ".jsonl":
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            if line.strip():
                yield _generic(json.loads(line), f"{path.stem}-{i}")
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list) and data and isinstance(data[0], dict) and "mapping" in data[0]:
        for conv in data:
            yield _chatgpt(conv)
    else:
        yield _generic(data, path.stem)


def import_all(mem: Nocturne, conversations: Iterator[Conversation]) -> dict[str, int]:
    stats = {"conversations": 0, "new": 0, "already": 0, "skipped_turns": 0}
    for conv in conversations:
        if not conv.turns:
            continue
        session = f"import:{conv.id}"[:200]
        for start in range(0, len(conv.turns), BATCH):
            try:
                out = mem.remember(conv.turns[start : start + BATCH], session_id=session)
            except RateLimited as exc:
                print(f"  stopped: {exc.detail}")
                print("  Run the import again after the limit resets; it carries on from here.")
                return stats
            stats["new"] += len(out.episode_ids)
            stats["already"] += out.duplicates
            stats["skipped_turns"] += out.skipped_turns
        stats["conversations"] += 1
        print(f"  {session}: {len(conv.turns)} turns")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Import conversations into Nocturne")
    parser.add_argument("file", type=Path)
    parser.add_argument("--role", default=ROLE, help=f"Role name (default {ROLE!r})")
    parser.add_argument("--sleep", action="store_true", help="Consolidate right after")
    args = parser.parse_args()

    with connect() as client:
        role = ensure_role(client, args.role)
        mem = client.in_role(role.id)
        print(f"Importing {args.file} into role {role.name!r}")
        stats = import_all(mem, read_conversations(args.file))
        print(
            f"Done: {stats['conversations']} conversations, {stats['new']} new exchanges, "
            f"{stats['already']} already imported, {stats['skipped_turns']} system/tool turns "
            "skipped."
        )
        if args.sleep and stats["new"]:
            sleep_now(mem)


if __name__ == "__main__":
    main()
