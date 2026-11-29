"""Nocturne as a memory layer for other agents.

An agent keeps its own model and prompts and uses Nocturne only to remember:

    POST /recall    before answering: the memories relevant to a message, ranked, plus a
                    ready-made context block for the agent's prompt. No LLM call.
    POST /remember  after answering: the conversation turns (or a whole transcript). No LLM
                    call; the sleep cycle consolidates them later, as it does /chat turns.
    POST /feedback  optionally: which recalled memories the answer actually used, so they
                    are reinforced (in /chat, the Responder's citations do this).

Everything is scoped like the rest of the API: to the account (a sign-in token or an
account API key) and to the role named in X-Nocturne-Role.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import AwareDatetime, BaseModel, Field, field_validator

from app.agents.episode_writer import TooManyNew, Turn, TurnRole
from app.agents.responder import build_memory_context
from app.api.deps import ContainerDep, RoleDep, register_end_user, require_user
from app.llm.prompts import MEMORY_CONTEXT_GUIDE
from app.memory.models import Status, Tier

router = APIRouter(tags=["memory layer"], dependencies=[Depends(require_user)])

SESSION_RE = re.compile(r"^[A-Za-z0-9._:@/-]{1,200}$")
FUTURE_SKEW = timedelta(minutes=5)


def _check_session(v: str | None) -> str | None:
    if v is not None and not SESSION_RE.match(v):
        raise ValueError("session_id: 1-200 letters, digits or . _ : @ / -")
    return v


# --- recall ---------------------------------------------------------------------------------


class RecallRequest(BaseModel):
    query: str = Field(min_length=1, max_length=8000, description="Usually the user's message")
    top_k: int | None = Field(None, ge=1, le=30, description="Default: the server's setting")
    recent_turns: int = Field(
        0,
        ge=0,
        le=20,
        description="Also include the latest turns (of `session_id`, if given). Most agents "
        "already have the conversation and leave this at 0.",
    )
    session_id: str | None = None
    now: AwareDatetime | None = Field(
        None, description="The time to answer for (relative dates, recency). Default: now."
    )
    as_of: AwareDatetime | None = Field(
        None,
        description="For replaying recorded conversations (benchmarks): hide what was "
        "recorded after this time. It doesn't restore facts superseded since; to ask about "
        "the past, put the time in the query ('where did I live in March?').",
    )
    budget_chars: int = Field(
        12_000, ge=500, le=40_000, description="Size limit of the `context` block"
    )

    _session = field_validator("session_id")(_check_session)


class RecalledMemory(BaseModel):
    id: UUID
    ref: str | None = Field(description="Its [M#] reference in `context`; None if left out")
    tier: Tier
    status: Status
    content: str
    valid_from: datetime
    valid_to: datetime | None
    recorded_at: datetime
    score: float
    via: str = Field(description="search | theme | link | fallback")


class RoleInfo(BaseModel):
    id: str
    name: str
    instructions: str


class RecallResponse(BaseModel):
    context: str = Field(description="Memory block to put in your prompt (as /chat does)")
    guide: str = Field(description="How to read `context`: for your system prompt")
    memories: list[RecalledMemory]
    role: RoleInfo


@router.post("/recall", response_model=RecallResponse)
async def recall(req: RecallRequest, c: ContainerDep, role: RoleDep) -> RecallResponse:
    """The memories relevant to `query`, without an answer. Nothing is reinforced (see
    /feedback) and nothing is written."""
    now = req.now or datetime.now(UTC)
    retrieved = await c.retriever.retrieve(req.query, top_k=req.top_k, now=now, as_of=req.as_of)
    recent = await c.store.recent_episodes(
        req.recent_turns, before=req.as_of, session_id=req.session_id
    )
    history = await c.store.superseded_history(
        [s.note.id for s in retrieved if s.note.tier is Tier.FACT and s.note.valid_to is None]
    )
    context, refmap = build_memory_context(
        retrieved,
        recent,
        history,
        query=req.query,
        budget_chars=req.budget_chars,
        item_max_chars=c.settings.context_item_max_chars,
    )
    refs = {note_id: f"M{ref}" for ref, note_id in refmap.items()}
    return RecallResponse(
        context=context,
        guide=MEMORY_CONTEXT_GUIDE,
        memories=[
            RecalledMemory(
                id=s.note.id,
                ref=refs.get(s.note.id),
                tier=s.note.tier,
                status=s.note.status,
                content=s.note.content,
                valid_from=s.note.valid_from,
                valid_to=s.note.valid_to,
                recorded_at=s.note.recorded_at,
                score=round(s.score, 4),
                via=s.via,
            )
            for s in retrieved
        ],
        role=RoleInfo(id=role.id, name=role.name, instructions=role.instructions),
    )


# --- remember -------------------------------------------------------------------------------


class TurnIn(BaseModel):
    role: TurnRole
    content: str = Field(max_length=20_000)
    occurred_at: AwareDatetime | None = None


class RememberRequest(BaseModel):
    turns: list[TurnIn] = Field(min_length=1, max_length=500)
    session_id: str | None = Field(
        None,
        description="The conversation's id in your app. With it, turns already remembered "
        "for this session are skipped, so you can send the whole transcript every time.",
    )

    _session = field_validator("session_id")(_check_session)


class RememberResponse(BaseModel):
    episode_ids: list[UUID] = Field(description="Episodes written now (one per exchange)")
    duplicates: int = Field(description="Exchanges this session already had")
    skipped_turns: int = Field(description="System/tool turns, and replies before any user turn")
    remembered_left: int | None = Field(
        None, description="Exchanges this account may still remember today"
    )


@router.post(
    "/remember", response_model=RememberResponse, dependencies=[Depends(register_end_user)]
)
async def remember(req: RememberRequest, c: ContainerDep) -> RememberResponse:
    """Keep conversation turns. Each user turn and the assistant replies after it become
    one episode, like a /chat turn; the next sleep cycle turns them into facts. Only what
    the user said becomes a fact; replies are context."""
    now = datetime.now(UTC)
    for t in req.turns:
        if t.occurred_at is not None and t.occurred_at > now + FUTURE_SKEW:
            raise HTTPException(422, "occurred_at is in the future")
    allowed = await c.guard.turns_left() if c.guard is not None else None
    c.activity.touch()
    try:
        result = await c.writer.write_transcript(
            [Turn(role=t.role, content=t.content, occurred_at=t.occurred_at) for t in req.turns],
            session_id=req.session_id,
            now=now,
            max_new=allowed,
        )
    except TooManyNew as exc:
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            f"this request has {exc.new} new exchanges but the account can remember "
            f"{exc.allowed} more today (the limit resets at midnight UTC). Nothing was kept",
        ) from exc
    left: int | None = None
    if c.usage is not None and result.written:
        await c.usage.add_account(turns=len(result.written))  # only new exchanges count
    if c.guard is not None:
        left = await c.guard.turns_left()
    return RememberResponse(
        episode_ids=[n.id for n in result.written],
        duplicates=result.duplicates,
        skipped_turns=result.skipped,
        remembered_left=left,
    )


# --- feedback -------------------------------------------------------------------------------


class FeedbackRequest(BaseModel):
    used: list[UUID] = Field(
        min_length=1, max_length=100, description="Ids of recalled memories the answer used"
    )
    now: AwareDatetime | None = None


class FeedbackResponse(BaseModel):
    reinforced: int = Field(description="Memories found in this space and reinforced")


@router.post("/feedback", response_model=FeedbackResponse)
async def feedback(req: FeedbackRequest, c: ContainerDep) -> FeedbackResponse:
    """Reinforce memories an answer used: they get stronger and fade more slowly (the
    spacing effect), as cited memories do in /chat."""
    n = await c.store.reinforce(
        req.used,
        now=req.now or datetime.now(UTC),
        eta=c.settings.reinforce_eta,
        kappa=c.settings.reinforce_kappa,
    )
    return FeedbackResponse(reinforced=n)
