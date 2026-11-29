"""End users: the people using an app built on Nocturne, each with their own memory inside a
role. Name one with the `X-Nocturne-User` header on the memory endpoints (/recall,
/remember, /feedback, /chat, /ingest, the explorer's /memory/... and /sleep); these
endpoints list them and erase one.

Erasing is the one hard delete in Nocturne (everything else is archived and versioned):
for an app whose user deletes their account, it removes all of that end user's memory in
the current role. The role's shared memory is never touched.
"""

from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from app.api.deps import ContainerDep, require_user
from app.memory.end_users import END_USER_RE, EndUser
from app.owner import current_owner, current_role, space_scope

router = APIRouter(tags=["end users"], dependencies=[Depends(require_user)])


class EndUserOut(BaseModel):
    id: str
    created_at: datetime | None = Field(description="When a request first wrote for them")
    notes: int = Field(description="Active notes (episodes, facts and themes)")
    facts: int
    pending: int = Field(description="Turns waiting for the next sleep cycle")
    last_at: datetime | None = Field(description="When their latest note was recorded")

    @classmethod
    def of(cls, u: EndUser) -> EndUserOut:
        return cls(**u.model_dump())


class EndUserList(BaseModel):
    users: list[EndUserOut]
    limit: int | None = Field(description="End users this account may have across its roles")


class ForgetOut(BaseModel):
    id: str
    deleted_notes: int = Field(description="0 if there was nothing to delete")


def _check(end_user: str) -> str:
    if not END_USER_RE.match(end_user):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "invalid end user id")
    return end_user


@router.get("/users", response_model=EndUserList)
async def list_users(c: ContainerDep) -> EndUserList:
    """This role's end users, most recently active first."""
    users = await c.end_users.list()
    return EndUserList(
        users=[EndUserOut.of(u) for u in users], limit=c.end_users.max_end_users or None
    )


@router.get("/users/{end_user}", response_model=EndUserOut)
async def get_user(end_user: str, c: ContainerDep) -> EndUserOut:
    found = await c.end_users.get(_check(end_user))
    if found is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"no end user {end_user!r} in this role")
    return EndUserOut.of(found)


@router.delete("/users/{end_user}", response_model=ForgetOut)
async def forget_user(end_user: str, c: ContainerDep) -> ForgetOut:
    """Permanently delete this end user's memory in the current role: notes, links,
    version history, sleep cycles and leftover sleep checkpoints. It can't be undone.
    Safe to repeat. Traces already sent to Langfuse (if configured) aren't affected."""
    _check(end_user)
    with space_scope(current_owner(), current_role(), end_user):
        if c.sleep_runner.busy:
            raise HTTPException(
                status.HTTP_409_CONFLICT,
                "this end user's memory is in a sleep cycle right now; try again shortly",
            )
    deleted = await c.end_users.forget(end_user)
    return ForgetOut(id=end_user, deleted_notes=deleted)
