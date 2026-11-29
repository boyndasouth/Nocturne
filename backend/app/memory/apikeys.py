"""Account API keys, for agents that use Nocturne as their memory from a server.

Supabase sign-in tokens expire after an hour, which suits a browser but not a backend
job. A key acts for the account that created it (and only in one role, if it was made for
one). Keys can't create other keys; that needs a signed-in session.

Only a SHA-256 hash is stored. Keys are long random strings, so a fast hash is enough: a
key can't be guessed, and the database never holds anything that would work as one.
"""

from __future__ import annotations

import hashlib
import secrets
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel

PREFIX = "nk_"
TOUCH_EVERY = timedelta(minutes=5)  # last_used_at is a hint, not an audit log


def is_api_key(value: str | None) -> bool:
    return bool(value) and value.startswith(PREFIX)  # type: ignore[union-attr]


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def new_key() -> str:
    return PREFIX + secrets.token_urlsafe(32)


class ApiKey(BaseModel):
    id: UUID
    owner_id: str
    role_id: str | None
    name: str
    prefix: str
    created_at: datetime
    last_used_at: datetime | None
    revoked_at: datetime | None


class KeyLimitError(Exception):
    pass


_COLS = "id, owner_id, role_id, name, prefix, created_at, last_used_at, revoked_at"


def _key(row: dict[str, Any]) -> ApiKey:
    return ApiKey.model_validate(row)


class ApiKeyStore:
    def __init__(self, pool: AsyncConnectionPool, *, max_keys: int = 10) -> None:
        self._pool = pool
        self.max_keys = max_keys

    async def create(self, name: str, role_id: str | None) -> tuple[ApiKey, str]:
        """A new key for the current owner. Returns the record and the key itself, which
        is never available again."""
        key = new_key()
        async with self._pool.connection() as conn, conn.transaction():
            await conn.execute(
                "select pg_advisory_xact_lock(hashtext('keys:' || current_setting("
                "'nocturne.owner', true)))"
            )
            cur = await conn.execute("select count(*) as n from api_keys where revoked_at is null")
            row = await cur.fetchone()
            if self.max_keys and row is not None and int(row["n"]) >= self.max_keys:
                raise KeyLimitError(f"an account can have up to {self.max_keys} active keys")
            cur = await conn.execute(
                f"""
                insert into api_keys (role_id, name, prefix, key_hash)
                values (%s, %s, %s, %s)
                returning {_COLS}
                """,
                (role_id, name.strip(), key[: len(PREFIX) + 6], hash_key(key)),
            )
            created = await cur.fetchone()
        assert created is not None
        return _key(created), key

    async def list_all(self) -> list[ApiKey]:
        async with self._pool.connection() as conn:
            cur = await conn.execute(f"select {_COLS} from api_keys order by created_at, id")
            return [_key(r) for r in await cur.fetchall()]

    async def revoke(self, key_id: UUID) -> ApiKey | None:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                f"update api_keys set revoked_at = coalesce(revoked_at, now())"
                f" where id = %s returning {_COLS}",
                (key_id,),
            )
            row = await cur.fetchone()
        return _key(row) if row else None

    async def lookup(self, key: str) -> ApiKey | None:
        """The active key matching `key`, from any account (the caller isn't known yet, so
        this uses an unscoped connection)."""
        if not is_api_key(key):
            return None
        admin = getattr(self._pool, "admin_connection", self._pool.connection)
        async with admin() as conn:
            cur = await conn.execute(
                f"select {_COLS} from api_keys where key_hash = %s and revoked_at is null",
                (hash_key(key),),
            )
            row = await cur.fetchone()
            if row is None:
                return None
            found = _key(row)
            now = datetime.now(UTC)
            if found.last_used_at is None or now - found.last_used_at > TOUCH_EVERY:
                await conn.execute(
                    "update api_keys set last_used_at = now() where id = %s", (found.id,)
                )
                await conn.commit()
        return found
