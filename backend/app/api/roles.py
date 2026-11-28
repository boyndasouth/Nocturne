"""Roles: list, create, edit and archive the named configurations a person keeps, each with
its own memory. Pick one for other endpoints with the `X-Nocturne-Role` header."""

from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from app.api.deps import ContainerDep, require_account
from app.memory.roles import MAX_NAME_CHARS, MAX_TEXT_CHARS, Role, RoleExists

router = APIRouter(tags=["roles"], dependencies=[Depends(require_account)])


class RoleOut(BaseModel):
    id: str
    name: str
    instructions: str
    extraction_focus: str
    decay_multiplier: float
    archived: bool
    created_at: datetime | None

    @classmethod
    def of(cls, r: Role) -> RoleOut:
        return cls(
            id=r.id,
            name=r.name,
            instructions=r.instructions,
            extraction_focus=r.extraction_focus,
            decay_multiplier=r.decay_multiplier,
            archived=r.archived,
            created_at=r.created_at,
        )


class RoleCreate(BaseModel):
    name: str = Field(min_length=1, max_length=MAX_NAME_CHARS)
    instructions: str = Field("", max_length=MAX_TEXT_CHARS, description="Persona, tone, scope")
    extraction_focus: str = Field(
        "", max_length=MAX_TEXT_CHARS, description="What sleep should pull out as facts"
    )
    decay_multiplier: float = Field(
        1.0, ge=0.25, le=4.0, description="How long this role's memories last (× default τ)"
    )


class RolePatch(BaseModel):
    name: str | None = Field(None, min_length=1, max_length=MAX_NAME_CHARS)
    instructions: str | None = Field(None, max_length=MAX_TEXT_CHARS)
    extraction_focus: str | None = Field(None, max_length=MAX_TEXT_CHARS)
    decay_multiplier: float | None = Field(None, ge=0.25, le=4.0)


@router.get("/roles", response_model=list[RoleOut])
async def list_roles(c: ContainerDep, include_archived: bool = False) -> list[RoleOut]:
    """The default role first, then the others in the order they were made."""
    return [RoleOut.of(r) for r in await c.roles.list(include_archived=include_archived)]


@router.post("/roles", response_model=RoleOut, status_code=status.HTTP_201_CREATED)
async def create_role(req: RoleCreate, c: ContainerDep) -> RoleOut:
    cap = c.settings.max_roles
    if cap and await c.roles.count_active() >= cap:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            f"you can have up to {cap} roles (including Default). Archive one to make room",
        )
    try:
        role = await c.roles.create(
            name=req.name.strip(),
            instructions=req.instructions.strip(),
            extraction_focus=req.extraction_focus.strip(),
            decay_multiplier=req.decay_multiplier,
        )
    except RoleExists as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    return RoleOut.of(role)


@router.get("/roles/{role_id}", response_model=RoleOut)
async def get_role(role_id: str, c: ContainerDep) -> RoleOut:
    role = await c.roles.get(role_id)
    if role is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "role not found")
    return RoleOut.of(role)


@router.patch("/roles/{role_id}", response_model=RoleOut)
async def update_role(role_id: str, req: RolePatch, c: ContainerDep) -> RoleOut:
    changes = {k: v.strip() if isinstance(v, str) else v for k, v in req.model_dump().items()}
    role = await c.roles.update(role_id, **changes)
    if role is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "role not found or archived")
    return RoleOut.of(role)


@router.post("/roles/{role_id}/archive", response_model=RoleOut)
async def archive_role(role_id: str, c: ContainerDep) -> RoleOut:
    """Hide a role. Its memory is kept (roles are archived, never deleted)."""
    try:
        role = await c.roles.archive(role_id)
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
    if role is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "role not found or already archived")
    return RoleOut.of(role)
