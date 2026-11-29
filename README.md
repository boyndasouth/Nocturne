# Nocturne

A long-term memory agent. A fast online agent answers questions; an offline "sleep" agent
consolidates, links, corrects, and prunes memories between sessions.

**Status: Phase 3 complete (structure and forgetting).** A checkpointed LangGraph sleep
cycle extracts facts, merges duplicates, supersedes contradicted facts with bitemporal
history, links related facts, summarises clusters into themes, forgets what has decayed,
and has an LLM auditor spot-check its own decisions. Retrieval walks that structure:
themes, their facts, one hop of links, and what was true at the time a question asks
about. A benchmark harness compares it against baselines. Next: Phase 4 (full evaluation,
UI, deploy).

## Architecture

```mermaid
flowchart LR
    User(["User"])

    subgraph Web["Web app · React + Vite · Vercel"]
        UI["Chat · Memory explorer · Nights"]
    end

    Auth["Supabase Auth"]

    subgraph API["FastAPI backend · Render"]
        direction TB
        Endpoints["/chat · /ingest · /memory · /sleep"]

        subgraph Online["Online path · per message"]
            direction TB
            Writer["Episode Writer<br/>raw turn → episode, no LLM"]
            Retriever["Retriever<br/>hybrid search → themes → facts → 1 link hop<br/>time-window aware"]
            Responder["Responder<br/>current facts + what they replaced"]
        end

        Trigger["Sleep trigger<br/>idle / backlog"]

        subgraph Sleep["Offline path · sleep cycle (LangGraph, checkpointed)"]
            direction TB
            Extractor["Extractor"] --> Dedup["Deduplicator"] --> Contra["Contradiction Resolver"]
            Contra --> Linker["Linker"] --> Abstractor["Abstractor"]
            Abstractor --> Apply["Apply + Forgetter<br/>one transaction"] --> Auditor["Auditor"]
        end

        Embed["bge-small embeddings<br/>ONNX, in-process"]
    end

    subgraph DB["Postgres + pgvector · Supabase"]
        Notes[("episodes · facts · themes<br/>links · versions")]
        Cycles[("sleep_cycles<br/>LangGraph checkpoints")]
    end

    subgraph LLMs["LLM providers"]
        Groq["Groq<br/>answers"]
        Gemini["Gemini<br/>sleep + fallback answers"]
    end

    Cron["GitHub Actions<br/>sleep cron"]
    Langfuse["Langfuse<br/>traces (optional)"]

    User --> UI
    UI -- "sign in" --> Auth
    UI -- "JWT" --> Endpoints
    Endpoints --> Writer
    Endpoints --> Retriever
    Retriever --> Responder
    Writer --> Notes
    Retriever --> Notes
    Responder --> Groq
    Responder -. "quota spent" .-> Gemini
    Writer --> Embed
    Retriever --> Embed

    Endpoints --> Trigger
    Cron -- "POST /sleep" --> Endpoints
    Trigger --> Extractor
    Notes -- "new episodes" --> Extractor
    Apply -- "facts, merges, supersessions,<br/>links, themes, archives" --> Notes
    Sleep --> Gemini
    Sleep --> Cycles

    Groq -.-> Langfuse
    Gemini -.-> Langfuse
```

Each message is stored as an episode, answered from retrieved memory, and left for the sleep
cycle. Between sessions, the sleep cycle turns episodes into facts, merges duplicates,
supersedes contradicted facts while keeping their history, links related facts and groups
them into themes, forgets what has decayed, and audits its own decisions.

## What works now

| Piece | Where |
|---|---|
| Schema: notes, links, versions, sleep_cycles (bitemporal; hard deletes blocked in the DB) | `backend/migrations/001_init.sql` |
| Groq / Gemini / OpenRouter client: rate limiting, Retry-After-aware backoff, Langfuse generations | `backend/app/llm/client.py` |
| bge-small embeddings + hybrid search (pgvector cosine ∪ Postgres full-text) | `backend/app/llm/embeddings.py`, `backend/app/memory/store.py` |
| §5 scoring: `α·sim + β·keyword + γ·strength + δ·recency` | `backend/app/memory/scoring.py` |
| Hierarchical retrieval: themes → member facts → one link hop, archived-episode fallback, score inheritance | `backend/app/memory/retriever.py` |
| Time phrases ("in March", "last week", "2 months ago", "before May") → a window that brings back superseded facts true then | `backend/app/memory/temporal.py` |
| `POST /chat`, `POST /ingest`, `GET /health` | `backend/app/api/` |
| Sleep graph: Extractor → Deduplicator → Contradiction Resolver → Linker → Abstractor → Apply (+ Forgetter) → Auditor (LangGraph, Postgres checkpoints) | `backend/app/agents/sleep/` |
| Forgetter: §5 forgetting curve with per-note τ that grows on access; archives consolidated turns and unused facts, versioned and recoverable | `backend/app/agents/sleep/forgetter.py`, `migrations/004_forgetter_auditor.sql` |
| Auditor: LLM judge on a stratified sample of each cycle's merges, supersessions, links and themes | `backend/app/agents/sleep/auditor.py` |
| Linker: typed fact-to-fact links (`related`, `elaborates`, `example_of`, `caused_by`), batched LLM labelling | `backend/app/agents/sleep/linker.py` |
| Abstractor: average-linkage clustering (numpy) → `theme` notes that track their members across cycles | `backend/app/agents/sleep/abstractor.py`, `cluster.py`, `migrations/003_links_themes.sql` |
| Versioned edits: full-row JSON snapshot before every change; `supersedes` links; valid time vs. transaction time | `backend/app/memory/store.py`, `migrations/002_sleep_cycle.sql` |
| `POST /sleep`, `GET /sleep/cycles[/{id}]`, idle/backlog trigger, GitHub Actions cron | `backend/app/api/sleep.py`, `backend/app/agents/sleep/trigger.py`, `.github/workflows/sleep-cron.yml` |
| Responder sees current facts, plus the older facts they replaced, with dates | `backend/app/agents/responder.py` |
| Roles: named configurations, each with its own memory (`X-Nocturne-Role` header, RLS on owner and role), instructions for the Responder, an extraction focus for the Extractor, a decay multiplier, and pinned seed documents (`POST /ingest` with `pinned: true`) the Forgetter never archives | `backend/app/api/roles.py`, `backend/app/memory/roles.py`, `migrations/008_roles.sql` |
| Eval harness: LongMemEval + LoCoMo loaders, 4 systems, official LongMemEval judge rubrics, resumable runs, LLM response cache, CSV reports | `eval/` |
| Memory layer for other agents: `POST /recall` (no LLM call), `/remember` (whole transcripts, repeats skipped), `/feedback`; account API keys | `backend/app/api/layer.py`, `backend/app/api/keys.py`, `migrations/009_memory_layer.sql` |
| End users: memory per end user inside a role (`X-Nocturne-User`, RLS on owner, role and end user), recall that also reads the role's shared memory (read only), a per-account cap, and `DELETE /users/{id}` to erase one | `backend/app/api/users.py`, `backend/app/memory/end_users.py`, `migrations/010_end_users.sql` |
| Python SDK (sync + async) with a runnable agent example | `sdk/python/` |

## Roles and the memory layer

**Roles** work like Claude Projects for memory. Each role is a separate memory space with:

- **instructions** for the assistant (persona, tone, scope), added to the Responder's prompt;
- an **extraction focus** for the sleep agent ("stated preferences as standalone facts",
  "customer setup and resolutions"), added to the Extractor's prompt;
- a **decay multiplier**: how long its new memories last unused before the Forgetter
  archives them.

Pick one with the `X-Nocturne-Role` header (or the switcher in the UI); without it, requests
use `default`, the account's memory as it always was. Role text never reaches dedup,
contradiction resolution or the Auditor, so a role changes what gets noticed and how answers
sound, not how memory is merged or superseded. Documents ingested with `"pinned": true` (a
role's knowledge base), and facts drawn from them, are never archived.

**The memory layer** lets another agent keep its own model and use Nocturne only to remember.
None of these calls an LLM; the sleep cycle consolidates remembered turns like `/chat` turns.

```python
from nocturne_client import Nocturne  # pip install -e sdk/python

mem = Nocturne("https://your-backend.onrender.com", api_key="nk_...", role="support-bot")
recalled = mem.recall(user_message)  # ranked memories + context block
reply = my_llm(system=recalled.system_prompt("You are SupportBot."), user=user_message)
mem.remember([("user", user_message), ("assistant", reply)], session_id=ticket_id)
mem.feedback(recalled.ref_ids(reply))  # reinforce what the answer cited
```

`/remember` takes whole transcripts: one episode per exchange, system and tool turns skipped,
and with a `session_id` exchanges already remembered are skipped, so a client can re-send the
full history every time. Account API keys (`/keys`, or Settings in the UI) act for one account,
optionally in one role. See [sdk/python/README.md](sdk/python/README.md).

**End users.** An app with many users keeps one account API key and names the person in
`X-Nocturne-User` (`mem.for_user(customer_id)` in the SDK). Each end user gets their own
memory inside the role, kept apart by row-level security. Without the header, a request acts
on the role's **shared memory**: ingest product docs or a knowledge base there once, and every
end user's recall reads it next to their own memory. Shared memory is read only from an end
user's space: their sleep cycles never merge, supersede or archive it. An account may have
`MAX_END_USERS` (default 50) across its roles. `GET /users` lists a role's end users and
`DELETE /users/{id}` permanently erases one (the only hard delete in Nocturne, for an app's
user deleting their account). The UI's end-user picker opens any of them in the explorer.
The header is trusted from whoever holds the key, so keep account keys on your server.

## Setup (Windows, PowerShell)

> **OneDrive tip:** create the virtualenv *outside* your OneDrive folder (or exclude it from
> sync). Syncing thousands of `site-packages` files is slow and can lock files mid-install.

```powershell
cd nocturne\backend
python -m venv $HOME\.venvs\nocturne
& $HOME\.venvs\nocturne\Scripts\Activate.ps1
pip install -e ".[dev,embeddings]"     # all prebuilt wheels (ONNX Runtime, no torch)
copy .env.example .env                 # fill in DATABASE_URL, GROQ_API_KEY, GEMINI_API_KEY
python -m scripts.migrate              # pgvector, tables, and LangGraph checkpoint tables
uvicorn app.main:create_app --factory --reload --loop app.eventloop:loop_factory
```

Keep the `--loop` flag: on Windows, psycopg can't run on Python's default event loop.
Without the flag the server stops at startup and prints this command.

**Database:** a Supabase or Neon free project. Running the migration enables pgvector, so you
don't need to touch the dashboard. On Supabase, use the **Session pooler** connection string.
Prefer local? `docker compose up -d` gives you the same setup in Docker.

The first start downloads bge-small (~70 MB, quantized ONNX) into fastembed's cache.

**Upgrading from Phase 1:** run `python -m scripts.migrate`, then `python -m scripts.reembed`
once. Embeddings moved from sentence-transformers to fastembed, whose bge-small vectors differ
slightly. Your existing episodes are consolidated by the first sleep cycle.

## Try it

```powershell
$h = @{ "Content-Type" = "application/json" }   # add "X-API-Key" if you set API_KEY
irm localhost:8000/chat -Method Post -Headers $h -Body '{"message":"My linear algebra exam is on Friday"}'
# stop and restart uvicorn, then:
irm localhost:8000/chat -Method Post -Headers $h -Body '{"message":"When is my exam?"}'
```

The second answer cites the first turn (`citations[].note_id`), even after a restart. With
Langfuse keys set, each request shows up as a `chat` trace containing `retrieve` and
`responder` spans. Interactive docs: http://localhost:8000/docs

### Sleep (Phase 2 exit check)

```powershell
irm localhost:8000/chat -Method Post -Headers $h -Body '{"message":"I live in Austin"}'
irm "localhost:8000/sleep?wait=true" -Method Post -Headers $h
irm localhost:8000/chat -Method Post -Headers $h -Body '{"message":"Actually I moved to Dallas last week"}'
irm "localhost:8000/sleep?wait=true" -Method Post -Headers $h
irm localhost:8000/chat -Method Post -Headers $h -Body '{"message":"Where do I live, and where did I live before?"}'
irm localhost:8000/sleep/cycles -Headers $h      # what each cycle did, tokens spent
```

Without `?wait=true`, `/sleep` returns 202 and runs in the background. You rarely need to call
it: the server sleeps on its own after `SLEEP_IDLE_MINUTES` idle (with at least
`SLEEP_IDLE_MIN_EPISODES` pending) or once `SLEEP_BACKLOG_EPISODES` pile up. After deploy, the
`Sleep cron` workflow covers the hours when the free host is asleep. Deploying (Supabase,
Render, Vercel, GitHub Actions, all free) is step by step in [DEPLOY.md](DEPLOY.md).

For benchmark replay, pass `{"occurred_at": "..."}` to `/sleep` as well as `/chat`: facts are
recorded at that time, so replayed questions can't see facts from the future.

## Evaluation

The harness replays a benchmark's history, builds each system's memory, asks the questions,
and has an LLM judge grade the answers (spec §9). Every system answers with the same model
and the same Responder prompt, so the only difference between rows is the memory.

| System | Memory |
|---|---|
| `full-context` | Raw history in the prompt, newest first until `EVAL_FULL_CONTEXT_TOKENS` |
| `naive-rag` | One chunk per turn, top-k cosine, nothing else |
| `nocturne-no-sleep` | The real retriever (hybrid + §5 scoring + recent turns) over episodes |
| `nocturne` | The same, after a sleep cycle at the end of every session (or every N-th: `EVAL_SLEEP_EVERY_SESSIONS`) |

Judge: gpt-oss-20b with the official LongMemEval prompts; it agreed with hand labels on 20/20 sampled verdicts (two lenient calls on preference questions).

```powershell
docker compose up -d                 # creates the nocturne_eval database (see docker-compose.yml)
$env:EVAL_DATABASE_URL = "postgresql://nocturne:nocturne@localhost:5432/nocturne_eval"
python eval/run_eval.py --limit 30 --plan          # what it will cost, spends nothing
python eval/run_eval.py --limit 30 --fake          # offline dry run: no keys, no quota
python eval/run_eval.py --limit 30                 # the real thing (LongMemEval oracle)
python eval/run_eval.py --limit 30 --report-only --sample 20   # CSVs + 20 verdicts to hand-check
```

Results land in `eval/results/<run>/`: `summary.csv` (accuracy per system × category),
`totals.csv` (overall and task-averaged accuracy, retrieval p50/p95, tokens online vs.
offline, memory items per episode), `results.csv` (every answer with its verdict), and
`conversations.csv` (memory size, sleep work, archived notes and the Auditor's score per
conversation). `totals.csv` reports `memory_ratio` (active memory items per raw turn; below
1 means the store is smaller than the log) and the mean `audit_score`.

- **Resumable.** Rows are appended as they finish. Rerun the same command after a rate limit
  or Ctrl-C and it picks up where it stopped; every LLM call is cached in `eval/.cache/`, so
  finished work (including sleep cycles) is free the second time.
- **Fair splits.** Each question is assigned to `dev` (20%) or `test` by a hash of its id.
  Tune on `--split dev`, report on `--split test` (spec §11).
- **Guarded.** A run refuses to continue with a different model or setting (`config.json`
  holds the fingerprint), and the eval database must have "eval" in its name because it's
  wiped before every conversation. Never point it at your real memory.
- **Three quota buckets.** Answers use the online model (Groq), sleep uses Gemini, and the
  judge defaults to Groq `openai/gpt-oss-20b`, which has its own limits separate from the
  answer model. Override with `EVAL_JUDGE_PROVIDER` / `EVAL_JUDGE_MODEL`.
- **Stops on a daily quota.** A 429 for a per-day limit (Gemini, Groq or OpenRouter) stops
  the run at once instead of retrying; rerun after the reset.
- **Datasets** download on first use into `eval/datasets/data/` (`--data-path` uses a local
  copy). Start with `longmemeval-oracle` (evidence sessions only); `longmemeval-s` has ~50
  sessions per question and `locomo` ~27 per conversation, so sleep costs grow fast. Set
  `EVAL_SLEEP_EVERY_SESSIONS=5` (or 10) for those, and check with `--plan`.

Known limits: the full-context budget defaults to 5,000 tokens because Groq's free tier caps
a single request at its 8K tokens-per-minute limit, so on long histories it's a "recent
history" baseline rather than an upper bound (`truncated_episodes` says how much it dropped).
On LoCoMo, a two-person dialogue, the extractor still assumes a user/assistant chat.

## Results (Phase 3)

Small-sample results from the Phase 3 exit check. They show the system working end to end
under a fair comparison; they are **not** large enough to rank the systems. With 10
questions one answer moves accuracy by 10 points, and an 80% score is consistent with
anything from about 50% to 95%.

**Setup.** Every system answers with the same model and prompt: Groq `openai/gpt-oss-120b`.
Sleep runs on Gemini 3.5 Flash-Lite, and the judge is Groq `openai/gpt-oss-20b` using
LongMemEval's official prompts. Embeddings are local `bge-small-en-v1.5`. Naive RAG and both
Nocturne systems read the same 12,000-character context budget, with query-aware excerpts.
Full context is capped at 5,000 tokens (Groq free tier), so on long histories it only sees
recent turns: a floor, not an upper bound.

### LongMemEval oracle: 30 questions (evidence sessions only, sleep after every session)

| Category | full-context | naive-rag | nocturne-no-sleep | nocturne |
|---|---|---|---|---|
| abstention | 5/5 | 5/5 | 5/5 | 5/5 |
| knowledge-update | 5/5 | 5/5 | 5/5 | 5/5 |
| multi-session | 1/4 | 4/4 | 4/4 | 4/4 |
| single-session-assistant | 4/4 | 4/4 | 4/4 | 4/4 |
| single-session-preference | 0/4 | 2/4 | 2/4 | 2/4 |
| single-session-user | 4/4 | 4/4 | 4/4 | 4/4 |
| temporal-reasoning | 2/4 | 2/4 | 2/4 | 2/4 |
| **overall** | **70%** | **87%** | **87%** | **87%** |

Histories of 1–3 short sessions give sleep nothing to consolidate, so the memory systems
tie. The run confirms nothing breaks; it can't show what sleep adds.

### LongMemEval-S: 10 questions (~50 sessions, ~250 turns each; sleep every 10 sessions)

| Category | full-context | naive-rag | nocturne-no-sleep | nocturne |
|---|---|---|---|---|
| abstention | 2/2 | 2/2 | 2/2 | 2/2 |
| knowledge-update | 0/2 | 2/2 | 2/2 | 2/2 |
| multi-session | 0/2 | 1/2 | 1/2 | 1/2 |
| single-session-assistant | 0/1 | 1/1 | 1/1 | 1/1 |
| single-session-preference | 0/1 | 1/1 | 1/1 | 0/1 |
| single-session-user | 0/1 | 1/1 | 1/1 | 1/1 |
| temporal-reasoning | 0/1 | 0/1 | 0/1 | 0/1 |
| **overall** | **20%** | **80%** | **80%** | **70%** |

| | naive-rag | nocturne-no-sleep | nocturne |
|---|---|---|---|
| Online answer tokens (10 q) | 30.4K | 32.2K | 32.0K |
| Offline sleep tokens (10 q) | – | – | 2.04M |
| Retrieval p50 / p95 | 65 / 136 ms | 30 / 173 ms | 56 / 109 ms |
| Memory items per raw turn | 1.00 | 1.00 | 1.55 |
| Auditor score (self-graded) | – | – | 0.90 |

**What this shows**
- Sleep builds real structure: about 150 facts, 17 themes and 100+ typed links per
  ~250-turn history. The themes have specific subjects ("Tokyo apartment relocation",
  "Friend's baby shower planning") and 3–10 facts each.
- With equal context, Nocturne is within one question of both baselines. Its one extra
  miss is a preference question: it recalled more about the user (a 40-minute bike commute,
  podcasts they already listen to), but its answer suggested a genre the user wanted to
  move away from. The retrieval worked; the answer misused one detail.
- Excerpting matters. Before the context budget was equalised, Nocturne cut every memory
  at 600 characters and lost answers buried in long replies (a chess move); the fix
  recovered them.

**What it doesn't show (yet)**
- Whether sleep improves accuracy. That needs a few hundred questions, which needs sleep to
  be cheaper first: it costs ~200K tokens (~80 Gemini calls) per LongMemEval-S question,
  against a free tier of ~500 calls a day.
- That memory grows sub-linearly. The Forgetter only archives turns untouched for ~30
  days, and these histories are mostly shorter than that, so memory is 1.55× the raw log.
- An unbiased audit: the Auditor is the same model that made the decisions.

**Judge reliability.** On a 20-answer random sample, hand labels agreed with the judge on
20/20. The two preference answers in the sample were borderline: generic advice with one
personal detail, which the official rubric accepts.

Reproduce (the runs resume after quota limits, and cached calls are free):

```powershell
python eval/run_eval.py --limit 30 --run-name oracle-phase3
$env:EVAL_SLEEP_EVERY_SESSIONS = "10"
python eval/run_eval.py --dataset longmemeval-s --limit 10 --run-name s-phase3-fair
```

## Tests

Works from the repo root or `backend\`; from the root it also runs the eval harness tests.

```powershell
pytest -q                                   # unit tests; integration tests skip
$env:TEST_DATABASE_URL = "postgresql://nocturne:nocturne@localhost:5432/nocturne_test"
pytest -q                                   # + integration tests (WIPES that database)
```

CI (`.github/workflows/ci.yml`) runs everything against a pgvector service container.

## Design notes

- **Short citation refs.** The prompt labels memories `[M1]`, `[M2]`, … and the server maps
  them back to UUIDs, because LLMs mangle UUIDs. Refs the model invents are dropped.
- **No lost input.** If the LLM call fails, the user's message is still saved as an episode
  and `/chat` returns 502.
- **Replay-safe.** `occurred_at` on `/chat` sets simulated time. Retrieval then hides anything
  recorded after that time, so benchmark replays can't see future sessions.
- **OR-semantics full-text.** `plainto_tsquery` ANDs every word, which makes natural-language
  questions match almost nothing. The query ORs the lexemes instead.
- **Pooler-safe.** Prepared statements are off, so transaction-mode poolers work.

### Retrieval

- **One search per tier.** Themes, facts and episodes each get their own candidate pool, so
  hundreds of raw turns can't push the few themes and facts out.
- **Expansion inherits relevance.** A fact summarised by a top theme gets the theme's score
  × 0.85; a fact one link away from a top fact gets × 0.7. Its final score is the higher of
  that and its own, so expansion can surface a fact that shares no words with the question
  (multi-hop) without pushing down a direct match. Results carry `via` (`search`, `theme`,
  `link`, `fallback`), which the eval logs as `retrieved_via`.
- **Time phrases are a soft signal.** "Where did I live in March?" admits superseded facts
  that were true in March and boosts notes whose valid time overlaps it, but never filters
  anything out, so a misread phrase costs ranking, not the answer. Rule-based: no LLM call
  on the online path.
- **Episode fallback.** Already-consolidated (archived) turns are searched only when the best
  match is weak or the question is about the conversation itself ("what did you
  recommend?"). Facts hold what the user said, so those questions need the raw turns.
- **Degrades to Phase 2.** With no themes or links yet, it's the same ranking over facts and
  episodes as before.

### Sleep cycle

- **The LLM decides *whether* facts conflict; valid time decides *which wins*.** The fact
  that became true later supersedes the other, so notes ingested today about January become
  history instead of overriding March. Ordering by time also makes supersession cycles
  impossible.
- **Narrow auto-merge band.** Only cosine ≥ 0.97 merges without asking. "Lives in Austin" vs.
  "lives in Dallas" can score ~0.9 with bge-small, so anything looser would silently merge
  contradictions. 0.82–0.97 goes to an LLM judge that is told to answer "not a duplicate"
  when unsure. Thresholds are settings; tune them on a dev split in Phase 4.
- **One batch per checkpointed step.** A free-tier rate limit on batch 7 of 9 resumes at batch
  7; batches 1–6 aren't paid for again. Failed cycles are resumed (up to
  `SLEEP_MAX_ATTEMPTS`) before new work is picked up.
- **All-or-nothing writes.** Every step before Apply only reads memory. Apply writes facts,
  merges, supersessions, links, themes, version snapshots, the episodes' `consolidated_in`,
  and the cycle's `succeeded` status in one transaction, so a resumed cycle can't
  double-apply. The Linker and Abstractor plan against memory as it *will* be after the
  cycle (new facts in, superseded ones out), which is what lets them join that transaction.
- **Links read `src <type> dst`.** The LLM labels each pair as "NEW <type> EXISTING" and may
  use the passive forms (`elaborated_by`, `has_example`, `causes`); those are stored with the
  ends swapped. Pairs that are only on the same broad topic get no link.
- **Themes are stable.** Facts are re-clustered every cycle (average linkage, so A~B and B~C
  doesn't drag unrelated A and C together), and each cluster is matched to an existing theme
  by member overlap. Only new clusters, and themes whose members changed or were superseded,
  cost an LLM call; updates are versioned like any other edit. A theme is archived only once
  fewer than `THEME_MIN_FACTS` of its facts are still active. Themes link to members with
  `summarizes`.
- **Forgetting is conservative.** Strength decays as `strength₀·e^(−days/τ)` from the last
  access (or from when it was recorded), and every access grows τ by κ = 1.5. A turn that's
  been consolidated into facts is archived after about one τ untouched (~30 days); a fact
  after about five (~150 days), and only if it was used at most once and isn't part of an
  active theme. Themes, superseded facts and unconsolidated turns are never forgotten.
  Archiving is a versioned status change, and retrieval's fallback still searches archived
  turns and facts, so forgetting removes clutter without making anything unrecoverable.
  It runs inside the apply transaction, after this cycle's themes are written.
- **The Auditor observes, never edits.** After the commit, up to `AUDIT_SAMPLE` decisions
  (round-robin across kinds, seeded by the cycle id) are rated good / questionable / wrong
  in one call. The mean and every verdict land on the cycle row (`audit_score`, `audit`) and
  in the trace. An audit that fails (a quota, bad JSON) is recorded and can't fail the cycle.
- **Daily quotas fail fast.** A per-day 429 raises `QuotaExhaustedError` instead of retrying,
  so a cycle fails and backs off rather than hammering an exhausted quota.
- **One cycle at a time, across processes.** A partial unique index allows a single `running`
  row in `sleep_cycles`; a cycle whose heartbeat stops (crashed process) is taken over after
  `SLEEP_STALE_MINUTES`.
- **Facts come from the user, not the assistant.** The extractor uses assistant replies only
  as context, so a hallucinated answer can't become a "memory".
- **Checkpoints are deleted after success** to keep free-tier storage flat. Each cycle's
  episode ids, token count, and LLM calls stay in `sleep_cycles`.
