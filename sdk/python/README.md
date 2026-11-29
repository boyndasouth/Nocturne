# nocturne-client

Python client for [Nocturne](../../README.md): use it as your agent's long-term memory while
your agent keeps its own model, prompts and tools.

```bash
pip install -e sdk/python        # from the repo root
```

## The agent loop

```python
from nocturne_client import Nocturne

mem = Nocturne("https://your-backend.onrender.com", api_key="nk_...", role="support-bot")

recalled = mem.recall(user_message)  # retrieval only, no LLM call
reply = my_llm(system=recalled.system_prompt("You are SupportBot."), user=user_message)
mem.remember([("user", user_message), ("assistant", reply)], session_id=ticket_id)
mem.feedback(recalled.ref_ids(reply))  # reinforce what the answer cited
```

While the user is idle, Nocturne's sleep cycle turns the remembered turns into facts:
duplicates merged, outdated facts superseded (their history kept), related ideas linked,
themes built. Your agent adds no LLM calls to its answer path; `recall` is one HTTP call.

- **`recall(query, top_k=, session_id=, recent_turns=, now=, as_of=)`**: ranked memories
  (`.memories`), a context block (`.context`), how to read it (`.guide`) and the role's
  instructions. `.system_prompt(base)` puts them together for your model.
  To ask about the past, put the time in the query ("where did I live in March?", "5 days
  ago"): facts superseded since come back for that time. `as_of` is for replaying recorded
  conversations; it hides newer records but doesn't restore superseded facts.
- **`remember(turns, session_id=)`**: `Turn` objects, `(role, content)` pairs or
  OpenAI-style messages. One episode per exchange (a user turn and the replies after it);
  system and tool turns are skipped. With a `session_id`, exchanges already remembered for
  that session are skipped, so you can send the whole transcript every time.
- **`feedback(ids)`**: reinforce the memories an answer used.
- **`ingest(text, source=, pinned=)`**: documents; pinned ones are never forgotten.
- **Roles**: `roles()`, `create_role(name, instructions=, extraction_focus=,
  decay_multiplier=)` (the id comes from the name), `update_role(id, **fields)`,
  `archive_role(id)`, and `in_role(id)` for a client acting in another memory space. Each
  role's memory is separate.

`AsyncNocturne` has the same memory-layer methods, awaitable.

## Credentials

- **Accounts on** (`AUTH_MODE=supabase`): create an account API key while signed in
  (`POST /keys`, shown once) and pass it as `api_key="nk_..."`. A key can be limited to one
  role. Or pass a Supabase access token as `token=`.
- **Accounts off**: pass the server's `API_KEY` as `api_key=`, or nothing if it isn't set.

Errors raise `NocturneError` (`.status`, `.detail`); `RateLimited` for 429 (a daily
per-account limit) and `NotFound` for 404 (e.g. a role that doesn't exist; an archived one
answers 410).

See [examples/](examples/README.md) for demo agents: a knowledge-update walkthrough, a study
buddy with pinned notes, a support bot, a tool-calling agent and a transcript importer.
