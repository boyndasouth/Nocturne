"""A chat agent that uses its own model and Nocturne for memory.

    pip install -e sdk/python
    export NOCTURNE_URL=https://your-backend.onrender.com   # or http://localhost:8000
    export NOCTURNE_KEY=nk_...        # an account API key (accounts on), or the server's
                                      # API_KEY (accounts off); omit locally if none is set
    export GROQ_API_KEY=gsk_...       # any OpenAI-compatible chat API works
    python sdk/python/examples/agent_loop.py --role support-bot

Each turn: recall memories for the message, answer with your model, remember the exchange,
and reinforce the memories the answer cited. Nocturne consolidates the conversation into
facts when you've been idle for a while (or run its /sleep yourself).
"""

from __future__ import annotations

import argparse
import os
import uuid

import httpx

from nocturne_client import Nocturne

SYSTEM = "You are a helpful assistant. Cite memories you use with their [M#] reference."


def ask_llm(system: str, history: list[dict[str, str]]) -> str:
    resp = httpx.post(
        os.environ.get("LLM_BASE_URL", "https://api.groq.com/openai/v1") + "/chat/completions",
        headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"},
        json={
            "model": os.environ.get("LLM_MODEL", "openai/gpt-oss-20b"),
            "messages": [{"role": "system", "content": system}, *history],
        },
        timeout=60,
    )
    resp.raise_for_status()
    return str(resp.json()["choices"][0]["message"]["content"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--role", default=None, help="Nocturne role (memory space) to use")
    args = parser.parse_args()

    session = f"cli-{uuid.uuid4().hex[:8]}"
    history: list[dict[str, str]] = []
    with Nocturne(
        os.environ.get("NOCTURNE_URL", "http://localhost:8000"),
        api_key=os.environ.get("NOCTURNE_KEY"),
        role=args.role,
    ) as mem:
        print(f"session {session}. Ctrl-C to quit.")
        while True:
            try:
                message = input("you> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not message:
                continue
            recalled = mem.recall(message)
            history.append({"role": "user", "content": message})
            answer = ask_llm(recalled.system_prompt(SYSTEM), history[-10:])
            history.append({"role": "assistant", "content": answer})
            print(f"bot> {answer}")
            mem.remember(history[-2:], session_id=session)
            mem.feedback(recalled.ref_ids(answer))


if __name__ == "__main__":
    main()
