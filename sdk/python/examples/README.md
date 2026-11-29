# Demo agents

Each demo is a small, complete agent using Nocturne for memory. Each one works in its own
role (memory space), so none of them touches your default memory or the other demos'.

| Demo | Shows | Chat model? |
|---|---|---|
| [`knowledge_update.py`](knowledge_update.py) | A fact changes ("I moved to Dallas"): after sleep the old one is superseded, not deleted, and comes back for questions about the past | No |
| [`study_buddy.py`](study_buddy.py) | A role with instructions (Socratic tutor) and an extraction focus, and lecture notes ingested as **pinned** knowledge that's never forgotten | Yes |
| [`support_bot.py`](support_bot.py) | One session per ticket, the whole ticket re-sent after every reply (repeats skipped), and memory carried across tickets | Yes |
| [`memory_tool_agent.py`](memory_tool_agent.py) | Memory as a **tool** the model calls when it needs it (OpenAI-style tool calls), instead of recalling every turn | Yes, with tool calls |
| [`import_transcripts.py`](import_transcripts.py) | Importing existing conversations (a ChatGPT export, or JSON/JSONL) with their timestamps; safe to re-run | No |
| [`agent_loop.py`](agent_loop.py) | The minimal loop: recall, answer, remember, feedback | Yes |

## Setup (PowerShell)

```powershell
& $HOME\.venvs\nocturne\Scripts\Activate.ps1
pip install -e .\sdk\python

$env:NOCTURNE_URL = "https://<your-backend>.onrender.com"   # or http://localhost:8000
$env:NOCTURNE_KEY = "nk_..."    # Settings > API keys (accounts on); the server's API_KEY or
                                # nothing for a local server with accounts off
$env:GROQ_API_KEY = "gsk_..."   # for the demos with a chat model; any OpenAI-compatible
                                # API works via LLM_BASE_URL / LLM_API_KEY / LLM_MODEL
```

Then, from the repo root:

```powershell
python sdk\python\examples\knowledge_update.py
python sdk\python\examples\study_buddy.py --notes path\to\lecture-notes
python sdk\python\examples\support_bot.py
python sdk\python\examples\memory_tool_agent.py
python sdk\python\examples\import_transcripts.py conversations.json --sleep
```

In the chat demos, `/sleep` consolidates right away and `/quit` leaves.

## Things to try

- **Support bot:** say "I'm on the Basic plan with example.com on WordPress", `/sleep`,
  `/ticket`, then "My site is slow, what can I do?". The new ticket already knows your setup.
  Then "I upgraded to the Pro plan", `/sleep`, and "What plan was I on before?"
- **Study buddy:** ingest a folder of notes, ask about a definition, and watch it answer with
  a guiding question first (that's the role's instructions).
- **Tool agent:** mix general questions ("what's a VPS?") with personal ones ("where do I
  work?"). It searches memory only for the personal ones, and prints each search.
- **In the UI:** switch the role picker to a demo's role to see its facts, links and the
  sleep log.

## Good to know

- **Sleep limits.** Manual sleeps are limited per account per day on a server with accounts
  (`LIMIT_SLEEPS_PER_DAY`, 3 by default). `knowledge_update.py` uses two. Without `/sleep`, the
  server consolidates by itself once you've been idle for a while.
- **Asking about the past.** Put the time in the question ("where did I live in March?",
  "5 days ago"). `recall(as_of=...)` is for replaying recorded conversations: it hides newer
  records but doesn't bring back facts that were superseded since.
- **One memory per role.** A demo's role is one person's memory. Separate memory for each end
  user inside one role isn't built yet.
- **Roles count against `MAX_ROLES`** (5 by default, Default included). Archive the demo roles
  in the UI when you're done.
