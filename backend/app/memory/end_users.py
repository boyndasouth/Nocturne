"""End users (migration 010): separate memory per end user inside one role.

An app with many users calls Nocturne with one account API key and names the end user in
X-Nocturne-User. Each end user's memory is a space of its own, (owner, role, end user),
isolated by row-level security like roles are. With no header, a request acts on the role's
shared memory, which retrieval for any of the role's end users also reads (see
owner.shared_reads).

An end user is registered by the first request that adds memory for them (/remember,
/chat or /ingest), and
an account may have at most MAX_END_USERS across its roles. Forgetting an end user is the
one hard delete in Nocturne: their notes, links, versions, sleep cycles and leftover sleep
checkpoints are removed, in SQL (nocturne_forget_end_user), scoped to the connection's
account and role.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime

from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel

from app.owner import current_owner, current_role, space_scope

END_USER_RE = re.compile(r"^[A-Za-z0-9._:@-]{1,128}$")


class TooManyEndUsers(RuntimeError):
    def __init__(self, limit: int) -> None:
        super().__init__(f"this account already has {limit} end users")
        self.limit = limit


class EndUser(BaseModel):
    id: str
    created_at: datetime | None = None
    notes: int = 0  # active notes of any tier
    facts: int = 0
    pending: int = 0  # turns waiting for sleep
    last_at: datetime | None = None  # latest recorded note


class EndUserStore:
    """Queries run on scoped connections: row-level security limits them to the current
    account (and the functions in migration 010 to its current role)."""

    def __init__(self, pool: AsyncConnectionPool, *, max_end_users: int = 0) -> None:
        self._pool = pool
        self.max_end_users = max_end_users  # 0 = no limit

    async def register(self, end_user: str) -> bool:
        """Make sure `end_user` exists in the current role; True if it was new. Raises
        TooManyEndUsers when the account is at its limit."""
        role = current_role()
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "select 1 from end_users where role_id = %s and id = %s", (role, end_user)
            )
            if await cur.fetchone():
                return False
            if self.max_end_users:
                cur = await conn.execute("select count(*) as n from end_users")
                row = await cur.fetchone()
                if row and int(row["n"]) >= self.max_end_users:
                    raise TooManyEndUsers(self.max_end_users)
            cur = await conn.execute(
                "insert into end_users (role_id, id) values (%s, %s)"
                " on conflict do nothing returning id",
                (role, end_user),
            )
            return await cur.fetchone() is not None

    async def list(self) -> list[EndUser]:
        """The current role's end users, with their memory's size; newest activity first.
        Includes end users with memory but no row (written before they were registered)."""
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "select id, created_at from end_users where role_id = %s", (current_role(),)
            )
            users = {r["id"]: EndUser(id=r["id"], created_at=r["created_at"])
                     for r in await cur.fetchall()}  # fmt: skip
            cur = await conn.execute("select * from nocturne_end_user_stats()")
            for r in await cur.fetchall():
                u = users.setdefault(r["end_user_id"], EndUser(id=r["end_user_id"]))
                u.notes, u.facts, u.pending = int(r["notes"]), int(r["facts"]), int(r["pending"])
                u.last_at = r["last_at"]
        oldest = datetime.min.replace(tzinfo=UTC)
        return sorted(
            users.values(), key=lambda u: (u.last_at or u.created_at or oldest, u.id), reverse=True
        )

    async def get(self, end_user: str) -> EndUser | None:
        return next((u for u in await self.list() if u.id == end_user), None)

    async def forget(self, end_user: str) -> int:
        """Hard-delete the end user's memory in the current account and role. Returns the
        number of notes deleted (0 if there was nothing)."""
        with space_scope(current_owner(), current_role()):
            async with self._pool.connection() as conn:
                cur = await conn.execute("select nocturne_forget_end_user(%s) as n", (end_user,))
                row = await cur.fetchone()
        return int(row["n"]) if row else 0
