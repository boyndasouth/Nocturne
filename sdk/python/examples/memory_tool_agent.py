"""Demo 4: memory as a tool the model decides to call.

    python sdk/python/examples/memory_tool_agent.py

The other demos recall before every answer. This one gives the model a `search_memory` tool
instead, the usual pattern for tool-using agents: it searches only when a question needs it,
can search more than once with different queries, and can ask about the past by putting
the time in the query ("where did the user live in March").
Every exchange is still remembered, so the sleep agent keeps building the memory.

Needs a chat model with tool calls (the default, openai/gpt-oss-20b on Groq, has them).
Commands: /sleep consolidates, /quit leaves.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

from _common import ChatModel, Message, chat_model, connect, ensure_role, sleep_now

from nocturne_client import Nocturne

ROLE = "Demo: tool agent"
MAX_TOOL_ROUNDS = 4

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_memory",
            "description": (
                "Search long-term memory about the user: facts they told you in earlier "
                "conversations, their preferences, plans and history. Use it whenever the "
                "answer may depend on something about the user. To ask about the past, put "
                "the time in the query, e.g. 'where the user lived in March' or 'the user's "
                "plan 2 weeks ago': facts that have changed since come back for that time."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "What to look for"},
                },
                "required": ["query"],
            },
        },
    }
]


def system_prompt(guide: str) -> str:
    return (
        "You are a helpful personal assistant with long-term memory. Call search_memory "
        "before answering anything that depends on the user (their life, preferences, "
        "plans, what they told you before). Don't search for general knowledge. Cite the "
        "memories you use with their [M#] reference.\n\n"
        f"How to read search results:\n{guide}"
    )


def search_memory(mem: Nocturne, args: dict[str, Any], cited: dict[str, str]) -> str:
    r = mem.recall(str(args.get("query", "")), top_k=8)
    for m in r.memories:
        if m.ref:
            cited[m.ref] = m.id
    return r.context


def answer(
    mem: Nocturne, llm: ChatModel, guide: str, history: list[Message], message: str
) -> tuple[str, list[str], list[str]]:
    """Run the tool loop for one message. Returns the answer, the searches made, and the
    ids of the memories it cited."""
    cited: dict[str, str] = {}
    searches: list[str] = []
    messages: list[Message] = [
        {"role": "system", "content": system_prompt(guide)},
        *history[-10:],
        {"role": "user", "content": message},
    ]
    reply: Message = {}
    for _ in range(MAX_TOOL_ROUNDS):
        reply = llm(messages, tools=TOOLS)
        calls = reply.get("tool_calls") or []
        if not calls:
            break
        messages.append(
            {"role": "assistant", "content": reply.get("content") or "", "tool_calls": calls}
        )
        for call in calls:
            args = json.loads(call["function"].get("arguments") or "{}")
            searches.append(str(args.get("query", "")))
            result = search_memory(mem, args, cited)
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
    else:
        reply = llm(messages)  # out of tool rounds: answer with what it has
    text = str(reply.get("content") or "")
    used = [note_id for ref, note_id in cited.items() if f"[{ref}]" in text]
    return text, searches, used


def main() -> None:
    llm = chat_model()
    with connect() as client:
        role = ensure_role(client, ROLE)
        mem = client.in_role(role.id)
        guide = mem.recall("hello", top_k=1).guide  # how to read memories, from the server
        session = f"tools-{uuid.uuid4().hex[:8]}"
        history: list[Message] = []
        print(f"{ROLE} (session {session}). /sleep, /quit.")
        while True:
            try:
                message = input("\nyou> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if message in {"/quit", "/exit"}:
                break
            if message == "/sleep":
                sleep_now(mem)
                continue
            if not message:
                continue
            text, searches, used = answer(mem, llm, guide, history, message)
            for q in searches:
                print(f"  [search_memory] {q}")
            print(f"\nbot> {text}")
            history += [
                {"role": "user", "content": message},
                {"role": "assistant", "content": text},
            ]
            mem.remember(history[-2:], session_id=session)
            mem.feedback(used)


if __name__ == "__main__":
    main()
