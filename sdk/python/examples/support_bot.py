"""Demo 3: a support bot that remembers a customer across tickets.

    python sdk/python/examples/support_bot.py

What it shows:
  - one session per ticket (`session_id`), and the bot sending the *whole* ticket transcript
    to /remember after every reply, the simplest way to integrate. Exchanges Nocturne
    already has are skipped, so nothing is stored twice.
  - memory across tickets: open a new ticket after a sleep cycle and the bot already knows
    the customer's setup, without you pasting old tickets into the prompt
  - knowledge updates: say you upgraded your plan in a later ticket; after sleep, the old
    plan is superseded and the bot can still tell you what you had before

Commands: /ticket opens a new ticket, /sleep consolidates, /quit leaves.

Nocturne keeps one memory per role, so this demo is one customer's memory. Separate memory
per end user inside one role isn't built yet.
"""

from __future__ import annotations

import itertools

from _common import ChatModel, Message, chat_model, connect, ensure_role, sleep_now

from nocturne_client import Nocturne

ROLE = "Demo: support bot"
INSTRUCTIONS = (
    "You are a support agent for a web hosting company. Be concise and practical. Use what "
    "you remember about the customer's setup instead of asking again, and say what you're "
    "assuming. If their setup changed, go by the latest."
)
FOCUS = (
    "The customer's setup: plan, domains, stack, region, integrations, and every change to "
    "them; problems they reported and how each was resolved or left open."
)
BASE_PROMPT = "Cite the memories you use with their [M#] reference."


class Ticket:
    def __init__(self, number: int) -> None:
        self.session = f"ticket-{number}"
        self.transcript: list[Message] = []


def reply(mem: Nocturne, llm: ChatModel, ticket: Ticket, message: str) -> tuple[str, str]:
    """Answer one message; returns the answer and a note on what was remembered."""
    recalled = mem.recall(message)
    ticket.transcript.append({"role": "user", "content": message})
    answer = str(
        llm(
            [
                {"role": "system", "content": recalled.system_prompt(BASE_PROMPT)},
                *ticket.transcript,
            ]
        ).get("content")
        or ""
    )
    ticket.transcript.append({"role": "assistant", "content": answer})
    # The whole ticket, every time: repeats are skipped by session.
    saved = mem.remember(ticket.transcript, session_id=ticket.session)
    mem.feedback(recalled.ref_ids(answer))
    note = f"remembered {len(saved.episode_ids)} new, {saved.duplicates} already known"
    return answer, note


def main() -> None:
    llm = chat_model()
    numbers = itertools.count(1)
    with connect() as client:
        role = ensure_role(client, ROLE, instructions=INSTRUCTIONS, extraction_focus=FOCUS)
        mem = client.in_role(role.id)
        ticket = Ticket(next(numbers))
        print(f"{ROLE}. Opened {ticket.session}. /ticket, /sleep, /quit.")
        print("Try: 'I'm on the Basic plan with example.com on WordPress', then /sleep,")
        print("then /ticket and 'My site is slow, what can I do?'")
        while True:
            try:
                message = input(f"\n[{ticket.session}] you> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if message in {"/quit", "/exit"}:
                break
            if message == "/ticket":
                ticket = Ticket(next(numbers))
                print(f"Opened {ticket.session} (a fresh conversation, same memory).")
            elif message == "/sleep":
                sleep_now(mem)
            elif message:
                answer, note = reply(mem, llm, ticket, message)
                print(f"\nbot> {answer}\n  ({note})")


if __name__ == "__main__":
    main()
