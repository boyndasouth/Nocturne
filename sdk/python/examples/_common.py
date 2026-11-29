"""Shared bits for the demo agents: connecting to Nocturne and to a chat model.

Environment:
    NOCTURNE_URL    the backend, e.g. https://your-backend.onrender.com (default localhost:8000)
    NOCTURNE_KEY    an account API key (nk_..., accounts on) or the server's API_KEY (accounts
                    off); leave unset for a local server without one
    LLM_API_KEY     key for any OpenAI-compatible chat API (GROQ_API_KEY works too)
    LLM_BASE_URL    default https://api.groq.com/openai/v1
    LLM_MODEL       default openai/gpt-oss-20b (it supports tool calls)
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import httpx

from nocturne_client import Nocturne, Role

Message = dict[str, Any]
# A chat model: messages (and optional tools) in, the assistant message out.
ChatModel = Callable[..., Message]


def connect(role: str | None = None) -> Nocturne:
    return Nocturne(
        os.environ.get("NOCTURNE_URL", "http://localhost:8000"),
        api_key=os.environ.get("NOCTURNE_KEY") or None,
        role=role,
        timeout=120,  # a sleep cycle with wait=True can take a while
    )


def chat_model() -> ChatModel:
    """An OpenAI-compatible chat completion call (Groq by default)."""
    key = os.environ.get("LLM_API_KEY") or os.environ.get("GROQ_API_KEY")
    if not key:
        raise SystemExit("Set LLM_API_KEY (or GROQ_API_KEY) for the chat model.")
    base = os.environ.get("LLM_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
    model = os.environ.get("LLM_MODEL", "openai/gpt-oss-20b")

    def chat(messages: list[Message], tools: list[dict[str, Any]] | None = None) -> Message:
        body: dict[str, Any] = {"model": model, "messages": messages}
        if tools:
            body["tools"] = tools
        resp = httpx.post(
            f"{base}/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json=body,
            timeout=120,
        )
        resp.raise_for_status()
        message: Message = resp.json()["choices"][0]["message"]
        return message

    return chat


def ensure_role(mem: Nocturne, name: str, **fields: Any) -> Role:
    """The role called `name`, created (or brought up to date) with `fields`. Demos use
    their own role so they never touch your default memory."""
    for role in mem.roles():
        if role.name == name:
            changed = {k: v for k, v in fields.items() if getattr(role, k) != v}
            return mem.update_role(role.id, **changed) if changed else role
    return mem.create_role(name, **fields)


def sleep_now(mem: Nocturne) -> dict[str, Any]:
    """Run a sleep cycle and wait for it. Normally the server does this by itself when you've
    been idle; demos do it explicitly to show the result straight away. With accounts on,
    manual sleeps are limited per day (LIMIT_SLEEPS_PER_DAY, 3 by default)."""
    out = mem.sleep(wait=True)
    cycle = out.get("cycle") or {}
    print(
        f"  [sleep] {out.get('status')}: {cycle.get('episodes_processed', 0)} turns -> "
        f"{cycle.get('facts_created', 0)} facts, {cycle.get('supersessions', 0)} superseded, "
        f"{cycle.get('merges', 0)} merged"
    )
    return out
