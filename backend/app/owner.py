"""Whose memory a request (or a background sleep cycle) is acting on.

The owner lives in a context variable, set once per request by the auth dependency and
inherited by any task the request starts. With accounts on, every connection taken from
the pool is switched to the restricted role `nocturne_app` and tagged with that owner, and
Postgres row-level security (migration 006) does the rest: no query in the codebase needs
an owner filter, and a connection with no owner sees nothing.

With accounts off, the same happens for the single account 'local'. Only the eval harness
uses unscoped connections (MEMORY_ISOLATION=false).

Each owner's memory is further split by role (migration 008): a second context variable,
set from the X-Nocturne-Role header, tags every connection with `nocturne.role`, and each
role's memory by end user (migration 010): a third, set from X-Nocturne-User, tags it with
`nocturne.end_user`. A memory "space" is the triple (owner, role, end user); with no role
set it is the owner's 'default' role, and with no end user ('') the role's shared memory.

Retrieval for an end user also reads the role's shared memory: inside `shared_reads()`,
connections set `nocturne.shared`, which the read-only policy `shared_read` checks. Only
the retriever uses it, so nothing that writes (the sleep agent above all) sees shared rows.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar

import psycopg
from psycopg_pool import AsyncConnectionPool

LOCAL_OWNER = "local"
DEFAULT_ROLE = "default"
SHARED = ""  # the end user of a role's shared memory (no X-Nocturne-User)
APP_ROLE = "nocturne_app"  # the Postgres role, not a Nocturne role

_owner: ContextVar[str | None] = ContextVar("nocturne_owner", default=None)
_role: ContextVar[str | None] = ContextVar("nocturne_role", default=None)
_end_user: ContextVar[str] = ContextVar("nocturne_end_user", default=SHARED)
_shared: ContextVar[bool] = ContextVar("nocturne_shared", default=False)

Space = tuple[str, str, str]  # (owner, role, end user): one isolated memory


class OwnerMissing(RuntimeError):
    """A scoped connection was requested outside any owner's context (a bug: fail closed)."""


def current_owner() -> str:
    """The owner this code is acting for; 'local' when accounts are off."""
    return _owner.get() or LOCAL_OWNER


@contextmanager
def owner_scope(owner: str) -> Iterator[None]:
    token = _owner.set(owner)
    try:
        yield
    finally:
        _owner.reset(token)


def set_owner(owner: str) -> None:
    """For the request dependency: the request's context is discarded afterwards."""
    _owner.set(owner)


def current_role() -> str:
    """The role this code is acting for; 'default' when none was chosen."""
    return _role.get() or DEFAULT_ROLE


def set_role(role: str) -> None:
    """For the request dependency, like set_owner."""
    _role.set(role)


def current_end_user() -> str:
    """The end user this code is acting for; '' (SHARED) for the role's shared memory."""
    return _end_user.get()


def set_end_user(end_user: str) -> None:
    """For the request dependency, like set_owner."""
    _end_user.set(end_user)


def current_space() -> Space:
    return (current_owner(), current_role(), current_end_user())


@contextmanager
def space_scope(owner: str, role: str, end_user: str = SHARED) -> Iterator[None]:
    """Act for one memory space (background jobs: the sleep trigger and the cron)."""
    owner_token = _owner.set(owner)
    role_token = _role.set(role)
    user_token = _end_user.set(end_user)
    try:
        yield
    finally:
        _end_user.reset(user_token)
        _role.reset(role_token)
        _owner.reset(owner_token)


@contextmanager
def shared_reads() -> Iterator[None]:
    """Connections taken inside also see the role's shared memory (read only) when acting
    for an end user. For retrieval only: never wrap code that writes or consolidates."""
    token = _shared.set(True)
    try:
        yield
    finally:
        _shared.reset(token)


class ScopedPool(AsyncConnectionPool):
    """A pool whose connections act for the current owner when `scoped` is true."""

    def __init__(
        self,
        *args: object,
        scoped: bool = False,
        default_owner: str | None = None,
        **kwargs: object,
    ) -> None:
        """`default_owner`: who a connection acts for outside any request (accounts off:
        'local'). None means no default: such a connection is refused (accounts on)."""
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        self.scoped = scoped
        self.default_owner = default_owner

    @asynccontextmanager
    async def connection(  # type: ignore[override]
        self,
        timeout: float | None = None,  # noqa: ASYNC109 (psycopg_pool's signature)
    ) -> AsyncIterator[psycopg.AsyncConnection]:
        async with super().connection(timeout) as conn:
            if self.scoped:
                owner = _owner.get() or self.default_owner
                if not owner:
                    raise OwnerMissing("no owner in context for a scoped connection")
                await conn.execute(
                    "select set_config('role', %s, false), set_config('nocturne.owner', %s, false),"
                    " set_config('nocturne.role', %s, false),"
                    " set_config('nocturne.end_user', %s, false),"
                    " set_config('nocturne.shared', %s, false)",
                    (APP_ROLE, owner, current_role(), current_end_user(),
                     "on" if _shared.get() else "off"),
                )  # fmt: skip
            yield conn

    @asynccontextmanager
    async def admin_connection(
        self,
        timeout: float | None = None,  # noqa: ASYNC109 (psycopg_pool's signature)
    ) -> AsyncIterator[psycopg.AsyncConnection]:
        """An unscoped connection (the login role, all owners' rows) for the few
        cross-account jobs: finding who has conversations waiting for sleep."""
        async with super().connection(timeout) as conn:
            if self.scoped:
                await conn.execute(
                    "select set_config('role', 'none', false),"
                    " set_config('nocturne.owner', '', false),"
                    " set_config('nocturne.role', '', false),"
                    " set_config('nocturne.end_user', '', false),"
                    " set_config('nocturne.shared', 'off', false)"
                )
            yield conn
