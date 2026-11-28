"""Roles (migration 008): named configurations a person creates, each with its own memory.

A role's text reaches only two prompts: the Responder's (persona, tone, scope) and the
Extractor's (what is worth remembering). Dedup, contradiction, apply, the Forgetter and the
Auditor never see it, so a role can change what gets noticed but not how memory is merged,
superseded or archived. Its `decay_multiplier` scales every new note's τ in SQL (the
memory_notes default calls nocturne_role_tau), so the sleep agent needs no role logic for it.

The 'default' role always exists: until someone edits it there is no row, and get() returns
the built-in one.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

import psycopg
from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel

from app.owner import DEFAULT_ROLE

MAX_NAME_CHARS = 60
MAX_TEXT_CHARS = 2000  # instructions and extraction focus: bounds every chat and sleep call
DEFAULT_NAME = "Default"
_SLUG_RE = re.compile(r"[^a-z0-9]+")
ROLE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,39}$")

_COLS = (
    "id, name, instructions, extraction_focus, decay_multiplier, archived_at, created_at,"
    " updated_at"
)


class RoleExists(RuntimeError):
    """The id is taken (by a live or an archived role)."""


class Role(BaseModel):
    id: str
    name: str
    instructions: str = ""
    extraction_focus: str = ""
    decay_multiplier: float = 1.0
    archived_at: datetime | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None

    @property
    def archived(self) -> bool:
        return self.archived_at is not None

    @classmethod
    def builtin_default(cls) -> Role:
        return cls(id=DEFAULT_ROLE, name=DEFAULT_NAME)


def slugify(name: str) -> str:
    slug = _SLUG_RE.sub("-", name.lower()).strip("-")[:32].strip("-")
    return slug or "role"


def _role(row: dict[str, Any]) -> Role:
    return Role.model_validate(row)


class RoleStore:
    """All queries run on scoped connections, so row-level security limits them to the
    current owner's roles."""

    def __init__(self, pool: AsyncConnectionPool) -> None:
        self._pool = pool

    async def get(self, role_id: str) -> Role | None:
        async with self._pool.connection() as conn:
            cur = await conn.execute(f"select {_COLS} from roles where id = %s", (role_id,))
            row = await cur.fetchone()
        if row is not None:
            return _role(row)
        return Role.builtin_default() if role_id == DEFAULT_ROLE else None

    async def list(self, *, include_archived: bool = False) -> list[Role]:
        """The default role first, then the others oldest first."""
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                f"select {_COLS} from roles"
                " where %s or archived_at is null order by created_at, id",
                (include_archived,),
            )
            rows = [_role(r) for r in await cur.fetchall()]
        default = next((r for r in rows if r.id == DEFAULT_ROLE), Role.builtin_default())
        return [default, *(r for r in rows if r.id != DEFAULT_ROLE)]

    async def count_active(self) -> int:
        """Live roles, counting the default one (which always exists)."""
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "select count(*) as n from roles where archived_at is null and id <> %s",
                (DEFAULT_ROLE,),
            )
            row = await cur.fetchone()
        return 1 + (int(row["n"]) if row else 0)

    async def _taken(self) -> set[str]:
        async with self._pool.connection() as conn:
            cur = await conn.execute("select id from roles")
            return {r["id"] for r in await cur.fetchall()} | {DEFAULT_ROLE}

    async def create(
        self,
        *,
        name: str,
        instructions: str = "",
        extraction_focus: str = "",
        decay_multiplier: float = 1.0,
        role_id: str | None = None,
    ) -> Role:
        """`role_id` defaults to a slug of the name, numbered if that's taken."""
        if role_id is None:
            base = slugify(name)
            taken = await self._taken()
            role_id, n = base, 2
            while role_id in taken:
                role_id, n = f"{base}-{n}", n + 1
        elif role_id == DEFAULT_ROLE:
            raise RoleExists("the default role always exists")
        try:
            async with self._pool.connection() as conn:
                cur = await conn.execute(
                    f"""
                    insert into roles (id, name, instructions, extraction_focus, decay_multiplier)
                    values (%s, %s, %s, %s, %s)
                    returning {_COLS}
                    """,
                    (role_id, name, instructions, extraction_focus, decay_multiplier),
                )
                row = await cur.fetchone()
        except psycopg.errors.UniqueViolation as exc:
            raise RoleExists(f"role {role_id!r} already exists") from exc
        assert row is not None
        return _role(row)

    async def update(self, role_id: str, **changes: Any) -> Role | None:
        """Change name / instructions / extraction_focus / decay_multiplier. The default role
        gets its row on its first edit. Archived roles can't be edited (None)."""
        allowed = {"name", "instructions", "extraction_focus", "decay_multiplier"}
        changes = {k: v for k, v in changes.items() if k in allowed and v is not None}
        current = await self.get(role_id)
        if current is None or current.archived:
            return None
        if not changes:
            return current
        merged = current.model_copy(update=changes)
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                f"""
                insert into roles (id, name, instructions, extraction_focus, decay_multiplier)
                values (%(id)s, %(name)s, %(instructions)s, %(focus)s, %(mult)s)
                on conflict (owner_id, id) do update set
                    name = excluded.name, instructions = excluded.instructions,
                    extraction_focus = excluded.extraction_focus,
                    decay_multiplier = excluded.decay_multiplier, updated_at = now()
                returning {_COLS}
                """,
                {
                    "id": role_id,
                    "name": merged.name,
                    "instructions": merged.instructions,
                    "focus": merged.extraction_focus,
                    "mult": merged.decay_multiplier,
                },
            )
            row = await cur.fetchone()
        assert row is not None
        return _role(row)

    async def archive(self, role_id: str) -> Role | None:
        """Hide a role. Its memory is kept, never deleted. The default role can't be
        archived (ValueError). None if there's no such live role."""
        if role_id == DEFAULT_ROLE:
            raise ValueError("the default role can't be archived")
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                f"update roles set archived_at = now(), updated_at = now()"
                f" where id = %s and archived_at is null returning {_COLS}",
                (role_id,),
            )
            row = await cur.fetchone()
        return _role(row) if row else None
