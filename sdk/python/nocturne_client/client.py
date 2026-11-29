"""Sync and async clients. Both share the request building in `_Base`, so they can't drift.

from nocturne_client import Nocturne

mem = Nocturne("https://your-nocturne.onrender.com", api_key="nk_...", role="support-bot")
mem = mem.for_user(customer_id)  # an app with many users: each one's own memory
r = mem.recall(user_message)
reply = my_llm(system=r.system_prompt("You are SupportBot."), user=user_message)
mem.remember([("user", user_message), ("assistant", reply)], session_id=conversation_id)
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime
from typing import Any

import httpx

from nocturne_client.types import EndUser, Recall, Remembered, Role, TurnLike, to_turn_json

DEFAULT_TIMEOUT = 30.0


class NocturneError(Exception):
    """The API answered with an error. `status` is the HTTP status, `detail` its message."""

    def __init__(self, status: int, detail: str) -> None:
        super().__init__(f"{status}: {detail}")
        self.status = status
        self.detail = detail


class RateLimited(NocturneError):
    """429: a daily per-account limit is reached (it resets at midnight UTC)."""


class NotFound(NocturneError):
    """404: e.g. a role that doesn't exist or was archived."""


def _iso(v: datetime | None) -> str | None:
    return None if v is None else v.isoformat()


def _drop_none(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if v is not None}


def _raise_for(resp: httpx.Response) -> None:
    if resp.is_success:
        return
    try:
        detail = resp.json().get("detail", resp.text)
    except ValueError:
        detail = resp.text
    if not isinstance(detail, str):
        detail = str(detail)
    cls = {429: RateLimited, 404: NotFound}.get(resp.status_code, NocturneError)
    raise cls(resp.status_code, detail)


class _Base:
    def __init__(
        self,
        base_url: str = "",
        *,
        api_key: str | None = None,
        token: str | None = None,
        role: str | None = None,
        user: str | None = None,
    ) -> None:
        """`api_key`: an account key (nk_...) or, for a server with accounts off, its
        API_KEY. `token`: a Supabase access token instead. `role`: the memory space to use
        (X-Nocturne-Role); None is the account's default role. `user`: an end user of your
        app (X-Nocturne-User), whose own memory to use inside the role; recall also reads
        the role's shared memory. None is the role's shared memory itself."""
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._token = token
        self.role = role
        self.user = user

    def _headers(self) -> dict[str, str]:
        h: dict[str, str] = {}
        if self._token:
            h["Authorization"] = f"Bearer {self._token}"
        elif self._api_key and self._api_key.startswith("nk_"):
            h["Authorization"] = f"Bearer {self._api_key}"
        elif self._api_key:
            h["X-API-Key"] = self._api_key
        if self.role:
            h["X-Nocturne-Role"] = self.role
        if self.user:
            h["X-Nocturne-User"] = self.user
        return h

    @staticmethod
    def _recall_body(
        query: str,
        *,
        top_k: int | None,
        recent_turns: int,
        session_id: str | None,
        now: datetime | None,
        as_of: datetime | None,
        budget_chars: int | None,
    ) -> dict[str, Any]:
        return _drop_none(
            {
                "query": query,
                "top_k": top_k,
                "recent_turns": recent_turns or None,
                "session_id": session_id,
                "now": _iso(now),
                "as_of": _iso(as_of),
                "budget_chars": budget_chars,
            }
        )

    @staticmethod
    def _remember_body(turns: Iterable[TurnLike], session_id: str | None) -> dict[str, Any]:
        return _drop_none({"turns": [to_turn_json(t) for t in turns], "session_id": session_id})


class Nocturne(_Base):
    """Synchronous client. Pass `http` to use your own httpx.Client (proxies, retries, tests:
    a FastAPI TestClient works too)."""

    def __init__(
        self,
        base_url: str = "",
        *,
        api_key: str | None = None,
        token: str | None = None,
        role: str | None = None,
        user: str | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        http: httpx.Client | None = None,
    ) -> None:
        super().__init__(base_url, api_key=api_key, token=token, role=role, user=user)
        self._http = http or httpx.Client(timeout=timeout)
        self._owns_http = http is None

    def close(self) -> None:
        if self._owns_http:
            self._http.close()

    def __enter__(self) -> Nocturne:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def in_role(self, role: str | None) -> Nocturne:
        """The same connection, acting in another role (for the same end user, if any)."""
        return self._copy(role=role, user=self.user)

    def for_user(self, user: str | None) -> Nocturne:
        """The same connection, acting for one end user of your app (None: the role's
        shared memory). Cheap: make one per request."""
        return self._copy(role=self.role, user=user)

    def _copy(self, *, role: str | None, user: str | None) -> Nocturne:
        return Nocturne(
            self.base_url, api_key=self._api_key, token=self._token, role=role, user=user,
            http=self._http,
        )  # fmt: skip

    def _request(self, method: str, path: str, **kw: Any) -> Any:
        resp = self._http.request(method, self.base_url + path, headers=self._headers(), **kw)
        _raise_for(resp)
        return resp.json() if resp.content else None

    # --- the memory layer -------------------------------------------------------------------

    def recall(
        self,
        query: str,
        *,
        top_k: int | None = None,
        recent_turns: int = 0,
        session_id: str | None = None,
        now: datetime | None = None,
        as_of: datetime | None = None,
        budget_chars: int | None = None,
    ) -> Recall:
        """Memories relevant to `query`, and a context block for your prompt. No LLM call."""
        body = self._recall_body(
            query,
            top_k=top_k,
            recent_turns=recent_turns,
            session_id=session_id,
            now=now,
            as_of=as_of,
            budget_chars=budget_chars,
        )
        return Recall.from_json(self._request("POST", "/recall", json=body))

    def remember(self, turns: Iterable[TurnLike], *, session_id: str | None = None) -> Remembered:
        """Keep conversation turns: Turn objects, (role, content) pairs, or OpenAI-style
        messages. With `session_id`, turns already remembered for it are skipped, so
        sending the whole transcript every time is fine."""
        body = self._remember_body(turns, session_id)
        return Remembered.from_json(self._request("POST", "/remember", json=body))

    def feedback(self, used: Iterable[str]) -> int:
        """Reinforce the memories an answer used (see Recall.ref_ids). Returns how many."""
        ids = list(dict.fromkeys(used))
        if not ids:
            return 0
        return int(self._request("POST", "/feedback", json={"used": ids})["reinforced"])

    # --- the rest ---------------------------------------------------------------------------

    def ingest(
        self,
        text: str,
        *,
        source: str | None = None,
        occurred_at: datetime | None = None,
        pinned: bool = False,
    ) -> list[str]:
        """Add documents (notes, a knowledge base). `pinned` ones are never forgotten."""
        body = _drop_none(
            {"text": text, "source": source, "occurred_at": _iso(occurred_at), "pinned": pinned}
        )
        return list(self._request("POST", "/ingest", json=body)["episode_ids"])

    def sleep(self, *, wait: bool = False) -> dict[str, Any]:
        """Start a sleep cycle now (normally the server does this when you're idle)."""
        return self._request("POST", "/sleep", params={"wait": str(wait).lower()})  # type: ignore[no-any-return]

    def roles(self, *, include_archived: bool = False) -> list[Role]:
        data = self._request(
            "GET", "/roles", params={"include_archived": str(include_archived).lower()}
        )
        return [Role.from_json(r) for r in data]

    def create_role(
        self,
        name: str,
        *,
        instructions: str = "",
        extraction_focus: str = "",
        decay_multiplier: float = 1.0,
    ) -> Role:
        """The server picks the id from the name ("Support bot" -> "support-bot"); use
        `role.id` with `in_role`."""
        body = {
            "name": name,
            "instructions": instructions,
            "extraction_focus": extraction_focus,
            "decay_multiplier": decay_multiplier,
        }
        return Role.from_json(self._request("POST", "/roles", json=body))

    def update_role(self, role_id: str, **fields: Any) -> Role:
        """Change only the fields given: name, instructions, extraction_focus,
        decay_multiplier."""
        return Role.from_json(self._request("PATCH", f"/roles/{role_id}", json=fields))

    def archive_role(self, role_id: str) -> Role:
        return Role.from_json(self._request("POST", f"/roles/{role_id}/archive"))

    # --- end users --------------------------------------------------------------------------

    def users(self) -> list[EndUser]:
        """The role's end users, most recently active first."""
        return [EndUser.from_json(u) for u in self._request("GET", "/users")["users"]]

    def forget_user(self, user: str) -> int:
        """Permanently delete an end user's memory in this role (e.g. when they delete
        their account in your app). Returns the number of notes deleted; can't be undone."""
        return int(self._request("DELETE", f"/users/{user}")["deleted_notes"])


class AsyncNocturne(_Base):
    """Asynchronous client, same methods as Nocturne (the memory layer ones)."""

    def __init__(
        self,
        base_url: str = "",
        *,
        api_key: str | None = None,
        token: str | None = None,
        role: str | None = None,
        user: str | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        http: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(base_url, api_key=api_key, token=token, role=role, user=user)
        self._http = http or httpx.AsyncClient(timeout=timeout)
        self._owns_http = http is None

    async def aclose(self) -> None:
        if self._owns_http:
            await self._http.aclose()

    async def __aenter__(self) -> AsyncNocturne:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    def in_role(self, role: str | None) -> AsyncNocturne:
        return self._copy(role=role, user=self.user)

    def for_user(self, user: str | None) -> AsyncNocturne:
        return self._copy(role=self.role, user=user)

    def _copy(self, *, role: str | None, user: str | None) -> AsyncNocturne:
        return AsyncNocturne(
            self.base_url, api_key=self._api_key, token=self._token, role=role, user=user,
            http=self._http,
        )  # fmt: skip

    async def _request(self, method: str, path: str, **kw: Any) -> Any:
        resp = await self._http.request(method, self.base_url + path, headers=self._headers(), **kw)
        _raise_for(resp)
        return resp.json() if resp.content else None

    async def recall(
        self,
        query: str,
        *,
        top_k: int | None = None,
        recent_turns: int = 0,
        session_id: str | None = None,
        now: datetime | None = None,
        as_of: datetime | None = None,
        budget_chars: int | None = None,
    ) -> Recall:
        body = self._recall_body(
            query,
            top_k=top_k,
            recent_turns=recent_turns,
            session_id=session_id,
            now=now,
            as_of=as_of,
            budget_chars=budget_chars,
        )
        return Recall.from_json(await self._request("POST", "/recall", json=body))

    async def remember(
        self, turns: Iterable[TurnLike], *, session_id: str | None = None
    ) -> Remembered:
        body = self._remember_body(turns, session_id)
        return Remembered.from_json(await self._request("POST", "/remember", json=body))

    async def feedback(self, used: Iterable[str]) -> int:
        ids = list(dict.fromkeys(used))
        if not ids:
            return 0
        data = await self._request("POST", "/feedback", json={"used": ids})
        return int(data["reinforced"])

    async def ingest(
        self,
        text: str,
        *,
        source: str | None = None,
        occurred_at: datetime | None = None,
        pinned: bool = False,
    ) -> list[str]:
        body = _drop_none(
            {"text": text, "source": source, "occurred_at": _iso(occurred_at), "pinned": pinned}
        )
        return list((await self._request("POST", "/ingest", json=body))["episode_ids"])

    async def users(self) -> list[EndUser]:
        return [EndUser.from_json(u) for u in (await self._request("GET", "/users"))["users"]]

    async def forget_user(self, user: str) -> int:
        return int((await self._request("DELETE", f"/users/{user}"))["deleted_notes"])
