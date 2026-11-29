from __future__ import annotations

import hmac
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, Header, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from psycopg_pool import AsyncConnectionPool

from app.agents.episode_writer import EpisodeWriter
from app.agents.responder import Responder
from app.agents.sleep.runner import SleepRunner
from app.agents.sleep.trigger import ActivityClock
from app.auth import AuthError, Principal, SupabaseVerifier
from app.config import Settings
from app.llm.client import LLMClient
from app.llm.embeddings import Embedder
from app.llm.tracing import Tracer
from app.memory.apikeys import ApiKeyStore, is_api_key
from app.memory.cycles import CycleStore
from app.memory.end_users import END_USER_RE, EndUserStore, TooManyEndUsers
from app.memory.retriever import HierarchicalRetriever
from app.memory.roles import ROLE_ID_RE, Role, RoleStore
from app.memory.store import MemoryStore
from app.owner import DEFAULT_ROLE, LOCAL_OWNER, set_end_user, set_owner, set_role
from app.usage import Guard, UsageStore


@dataclass
class Container:
    settings: Settings
    pool: AsyncConnectionPool
    store: MemoryStore
    embedder: Embedder
    tracer: Tracer
    online_llm: LLMClient
    retriever: HierarchicalRetriever
    writer: EpisodeWriter
    responder: Responder
    cycles: CycleStore
    sleep_runner: SleepRunner
    activity: ActivityClock
    roles: RoleStore
    end_users: EndUserStore
    verifier: SupabaseVerifier | None = None  # set when AUTH_MODE=supabase
    usage: UsageStore | None = None
    guard: Guard | None = None
    keys: ApiKeyStore | None = None  # set when AUTH_MODE=supabase


def get_container(request: Request) -> Container:
    return request.app.state.container


ContainerDep = Annotated[Container, Depends(get_container)]


_bearer = HTTPBearer(auto_error=False)


def _key_matches(given: str | None, expected: str) -> bool:
    return given is not None and hmac.compare_digest(given.encode(), expected.encode())


async def authenticate(
    request: Request,
    container: ContainerDep,
    x_api_key: Annotated[str | None, Header()] = None,
    x_nocturne_demo: Annotated[str | None, Header()] = None,
    bearer: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)] = None,
) -> Principal:
    """Who is calling, and whose memory every query in this request touches.

    AUTH_MODE=none: one memory ('local'); X-API-Key is required only if API_KEY is set.
    AUTH_MODE=supabase: a Supabase access token (Authorization: Bearer) selects the user's
    own memory. The service key (X-API-Key = API_KEY) is accepted only where an endpoint
    asks for it (the cron's POST /sleep/all). With DEMO_OWNER set, `X-Nocturne-Demo: 1` and
    no token reads that memory, read-only. An account API key (`nk_...`, as Bearer or
    X-API-Key) acts for the account that made it.
    """
    s = container.settings
    if s.auth_mode == "none":
        expected = s.api_key
        if expected is not None and not _key_matches(x_api_key, expected.get_secret_value()):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid or missing X-API-Key")
        principal = Principal(owner=LOCAL_OWNER, via="local")
    elif bearer is not None and is_api_key(bearer.credentials):
        principal = await _key_principal(container, bearer.credentials)
    elif bearer is not None and container.verifier is not None:
        try:
            principal = await container.verifier.verify(bearer.credentials)
        except AuthError as exc:
            raise HTTPException(
                status.HTTP_401_UNAUTHORIZED, str(exc), headers={"WWW-Authenticate": "Bearer"}
            ) from exc
    elif s.api_key is not None and _key_matches(x_api_key, s.api_key.get_secret_value()):
        principal = Principal(owner="", service=True, via="service")
    elif is_api_key(x_api_key):
        principal = await _key_principal(container, x_api_key or "")
    elif x_nocturne_demo == "1" and s.demo_owner:
        principal = Principal(owner=s.demo_owner, read_only=True)
    else:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED, "sign in first", headers={"WWW-Authenticate": "Bearer"}
        )
    if principal.read_only and request.method not in ("GET", "HEAD", "OPTIONS"):
        raise HTTPException(
            status.HTTP_403_FORBIDDEN,
            "this demo memory is read-only. Sign in to chat with a memory of your own",
        )
    if not principal.service:
        set_owner(principal.owner)  # scopes every connection this request (and its tasks) use
    request.state.principal = principal
    return principal


async def _key_principal(container: Container, key: str) -> Principal:
    found = await container.keys.lookup(key) if container.keys is not None else None
    if found is None:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "invalid or revoked API key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return Principal(owner=found.owner_id, via="key", key_role=found.role_id)


async def require_account(principal: Annotated[Principal, Depends(authenticate)]) -> Principal:
    """A person, whatever role they have selected (managing roles, the account menu). The
    service key can't use these endpoints (it has no owner)."""
    if principal.service:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "the service key can't act as a user")
    return principal


async def require_user(
    request: Request,
    container: ContainerDep,
    principal: Annotated[Principal, Depends(require_account)],
    x_nocturne_role: Annotated[str | None, Header()] = None,
    x_nocturne_user: Annotated[str | None, Header()] = None,
) -> Principal:
    """A person's memory in one role: `X-Nocturne-Role` picks it (default 'default'). The
    role must exist and not be archived; every connection this request uses then sees only
    that role's memory. An API key made for one role works only there, and picks it
    without the header.

    `X-Nocturne-User` narrows it to one end user of the app calling (their own memory,
    plus the role's shared memory when retrieving). Without it, the request acts on the
    role's shared memory. Endpoints that add memory register a new end user (see
    register_end_user)."""
    role_id = (x_nocturne_role or "").strip() or principal.key_role or DEFAULT_ROLE
    if principal.key_role is not None and role_id != principal.key_role:
        raise HTTPException(
            status.HTTP_403_FORBIDDEN, f"this API key only works in role {principal.key_role!r}"
        )
    if not ROLE_ID_RE.match(role_id):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "invalid X-Nocturne-Role")
    set_role(role_id)  # set first: the lookup itself runs on a scoped connection
    role = await container.roles.get(role_id)
    if role is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"no role {role_id!r}")
    if role.archived:
        raise HTTPException(status.HTTP_410_GONE, f"role {role_id!r} is archived")
    request.state.role = role
    end_user = (x_nocturne_user or "").strip()
    if end_user:
        if not END_USER_RE.match(end_user):
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST,
                "invalid X-Nocturne-User: 1-128 letters, digits or . _ : @ -",
            )
        if not getattr(container.pool, "scoped", False):
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST,
                "X-Nocturne-User needs MEMORY_ISOLATION=true (end users are kept apart by "
                "row-level security)",
            )
        set_end_user(end_user)
    request.state.end_user = end_user
    return principal


async def register_end_user(
    request: Request,
    container: ContainerDep,
    principal: Annotated[Principal, Depends(require_user)],
) -> Principal:
    """For the endpoints that add memory (/remember, /chat, /ingest): a new end user is
    registered, up to the account's MAX_END_USERS, before anything is written for them.
    Reads, recall and feedback never register anyone."""
    end_user = request.state.end_user
    if end_user:
        try:
            await container.end_users.register(end_user)
        except TooManyEndUsers as exc:
            raise HTTPException(
                status.HTTP_429_TOO_MANY_REQUESTS,
                f"this account has reached its limit of {exc.limit} end users "
                "(MAX_END_USERS). Forget one (DELETE /users/{id}) or raise the limit",
            ) from exc
    return principal


def get_role(request: Request, _: Annotated[Principal, Depends(require_user)]) -> Role:
    """The active role of a request that passed require_user."""
    return request.state.role


async def require_service(principal: Annotated[Principal, Depends(authenticate)]) -> Principal:
    """Jobs across accounts. With accounts off, the local caller is the only account."""
    if not principal.service and principal.owner != LOCAL_OWNER:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "needs the service key")
    return principal


async def require_session(principal: Annotated[Principal, Depends(require_account)]) -> Principal:
    """Signed in as a person: managing API keys can't be done with an API key."""
    if principal.via != "session" or principal.read_only:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "sign in to manage API keys")
    return principal


UserDep = Annotated[Principal, Depends(require_user)]
AccountDep = Annotated[Principal, Depends(require_account)]
RoleDep = Annotated[Role, Depends(get_role)]
