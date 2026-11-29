"""Account API keys, for agents that call Nocturne from a server (accounts on).

Send a key as `Authorization: Bearer nk_...` (or `X-API-Key: nk_...`). It acts for the
account that made it; a key made for one role works only in that role. Managing keys needs
a signed-in session: a key can't create or revoke keys.
"""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from app.api.deps import Container, ContainerDep, require_session
from app.memory.apikeys import ApiKey, ApiKeyStore, KeyLimitError

router = APIRouter(tags=["api keys"], dependencies=[Depends(require_session)])


class KeyOut(BaseModel):
    id: UUID
    name: str
    role_id: str | None = Field(description="The only role it works in; None = any role")
    prefix: str
    created_at: datetime
    last_used_at: datetime | None
    revoked: bool

    @classmethod
    def of(cls, k: ApiKey) -> KeyOut:
        return cls(
            id=k.id,
            name=k.name,
            role_id=k.role_id,
            prefix=k.prefix,
            created_at=k.created_at,
            last_used_at=k.last_used_at,
            revoked=k.revoked_at is not None,
        )


class KeyCreate(BaseModel):
    name: str = Field(min_length=1, max_length=60, description="e.g. 'support bot (prod)'")
    role_id: str | None = Field(None, description="Limit the key to one role")


class KeyCreated(KeyOut):
    key: str = Field(description="The key itself. Shown only now: store it safely.")


def _store(c: Container) -> ApiKeyStore:
    if c.keys is None:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND,
            "API keys need accounts (AUTH_MODE=supabase); with accounts off, use API_KEY",
        )
    return c.keys


@router.get("/keys", response_model=list[KeyOut])
async def list_keys(c: ContainerDep) -> list[KeyOut]:
    return [KeyOut.of(k) for k in await _store(c).list_all()]


@router.post("/keys", response_model=KeyCreated, status_code=status.HTTP_201_CREATED)
async def create_key(req: KeyCreate, c: ContainerDep) -> KeyCreated:
    store = _store(c)
    if req.role_id is not None:
        role = await c.roles.get(req.role_id) if c.roles is not None else None
        if role is None or role.archived:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"role {req.role_id!r} not found")
    try:
        record, key = await store.create(req.name, req.role_id)
    except KeyLimitError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    return KeyCreated(**KeyOut.of(record).model_dump(), key=key)


@router.post("/keys/{key_id}/revoke", response_model=KeyOut)
async def revoke_key(key_id: UUID, c: ContainerDep) -> KeyOut:
    revoked = await _store(c).revoke(key_id)
    if revoked is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "key not found")
    return KeyOut.of(revoked)
