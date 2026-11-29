"""Episode Writer (spec §3.1): append raw input as episode notes. No LLM calls."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal

from app.llm.embeddings import Embedder, aembed_documents
from app.memory.models import MemoryNote, NewNote, Tier
from app.memory.store import MemoryStore

CITATION_RE = re.compile(r"\s?\[M\d+\]")
_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+")


def strip_citations(text: str) -> str:
    """[M#] refs only mean something inside one prompt, so don't persist them."""
    return CITATION_RE.sub("", text).strip()


def format_turn(user_message: str, assistant_message: str | None) -> str:
    parts = [f"User: {user_message.strip()}"]
    if assistant_message:
        parts.append(f"Assistant: {strip_citations(assistant_message)}")
    return "\n".join(parts)


def chunk_text(text: str, max_chars: int = 1200) -> list[str]:
    """Pack paragraphs greedily into chunks of at most `max_chars`. Oversized paragraphs are
    split at sentence boundaries, and as a last resort at max_chars."""
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")

    pieces: list[str] = []
    for para in (p.strip() for p in re.split(r"\n\s*\n", text)):
        if not para:
            continue
        if len(para) <= max_chars:
            pieces.append(para)
            continue
        for sentence in _SENTENCE_END_RE.split(para):
            while len(sentence) > max_chars:
                pieces.append(sentence[:max_chars])
                sentence = sentence[max_chars:]
            if sentence:
                pieces.append(sentence)

    chunks: list[str] = []
    current = ""
    for piece in pieces:
        candidate = f"{current}\n\n{piece}" if current else piece
        if len(candidate) <= max_chars:
            current = candidate
        else:
            chunks.append(current)
            current = piece
    if current:
        chunks.append(current)
    return chunks


TurnRole = Literal["user", "assistant", "system", "tool"]


@dataclass(frozen=True)
class Turn:
    role: TurnRole
    content: str
    occurred_at: datetime | None = None


@dataclass(frozen=True)
class EpisodeDraft:
    content: str
    occurred_at: datetime
    ext_key: str | None


@dataclass(frozen=True)
class Grouped:
    episodes: list[EpisodeDraft]
    skipped: int  # system/tool turns, and assistant turns before the first user turn


def episode_key(session_id: str, content: str, occurred_at: datetime | None) -> str:
    """Same session, same text (and same timestamp, when the client gave one) = the same
    episode sent again. Positions aren't used, so a full transcript re-sent and the latest
    exchange sent alone both find the episodes already written."""
    stamp = occurred_at.isoformat() if occurred_at else ""
    raw = "\x00".join((session_id, stamp, content)).encode()
    return hashlib.sha256(raw).hexdigest()


def group_turns(turns: Sequence[Turn], *, now: datetime, session_id: str | None) -> Grouped:
    """A transcript as episodes, one per exchange: the user's turn (consecutive user turns
    joined) with the assistant's replies after it, formatted like a /chat turn.

    The sleep agent learns only from what the user said, so system and tool turns are
    skipped, and so are assistant turns before the user has said anything. Turns without a
    timestamp keep their order: each episode gets `now` plus its position in milliseconds,
    so "I moved to Dallas" still comes after "I live in Austin"."""
    episodes: list[EpisodeDraft] = []
    skipped = 0
    user: list[str] = []
    replies: list[str] = []
    started: datetime | None = None

    def flush() -> None:
        nonlocal user, replies, started
        if user:
            content = format_turn("\n".join(user), "\n\n".join(replies) or None)
            at = started or now + timedelta(milliseconds=len(episodes))
            key = episode_key(session_id, content, started) if session_id else None
            episodes.append(EpisodeDraft(content=content, occurred_at=at, ext_key=key))
        user, replies, started = [], [], None

    for t in turns:
        text = t.content.strip()
        if not text:
            skipped += 1
        elif t.role == "user":
            if replies:
                flush()
            if not user:
                started = t.occurred_at
            user.append(text)
        elif t.role == "assistant" and user:
            replies.append(text)
        else:
            skipped += 1
    flush()
    return Grouped(episodes=episodes, skipped=skipped)


class TooManyNew(Exception):
    """More new exchanges than the caller may still write (nothing was written)."""

    def __init__(self, new: int, allowed: int) -> None:
        super().__init__(f"{new} new exchanges, {allowed} allowed")
        self.new = new
        self.allowed = allowed


@dataclass(frozen=True)
class TranscriptResult:
    written: list[MemoryNote]
    duplicates: int
    skipped: int


class EpisodeWriter:
    def __init__(self, store: MemoryStore, embedder: Embedder) -> None:
        self._store = store
        self._embedder = embedder

    async def write_turn(
        self, user_message: str, assistant_message: str | None, *, occurred_at: datetime
    ) -> MemoryNote:
        """One episode per chat turn. In a live chat (and a benchmark replay) the system learns
        the turn when it happens, so valid time and transaction time are the same."""
        content = format_turn(user_message, assistant_message)
        [vec] = await aembed_documents(self._embedder, [content])
        [note] = await self._store.insert_notes(
            [
                NewNote(
                    tier=Tier.EPISODE,
                    content=content,
                    embedding=vec,
                    valid_from=occurred_at,
                    recorded_at=occurred_at,
                )
            ]
        )
        return note

    async def write_transcript(
        self,
        turns: Sequence[Turn],
        *,
        session_id: str | None,
        now: datetime,
        max_new: int | None = None,
    ) -> TranscriptResult:
        """A conversation from another agent (POST /remember), as episodes the sleep agent
        consolidates like /chat turns. With a session id, episodes already written for that
        session are skipped, so clients can send the whole transcript every time.

        Raises TooManyNew, before embedding or writing anything, if there are more new
        exchanges than `max_new` (the account's daily allowance)."""
        grouped = group_turns(turns, now=now, session_id=session_id)
        drafts = grouped.episodes
        known = await self._store.existing_ext_keys(
            [d.ext_key for d in drafts if d.ext_key is not None]
        )
        fresh: dict[str | None, EpisodeDraft] = {}
        new: list[EpisodeDraft] = []
        for d in drafts:
            if d.ext_key is not None and (d.ext_key in known or d.ext_key in fresh):
                continue
            if d.ext_key is not None:
                fresh[d.ext_key] = d
            new.append(d)
        if max_new is not None and len(new) > max_new:
            raise TooManyNew(len(new), max_new)
        vecs = await aembed_documents(self._embedder, [d.content for d in new]) if new else []
        written = await self._store.insert_new_episodes(
            [
                NewNote(
                    tier=Tier.EPISODE,
                    content=d.content,
                    embedding=v,
                    valid_from=d.occurred_at,
                    recorded_at=d.occurred_at,
                    session_id=session_id,
                    ext_key=d.ext_key,
                )
                for d, v in zip(new, vecs, strict=True)
            ]
        )
        return TranscriptResult(
            written=written, duplicates=len(drafts) - len(written), skipped=grouped.skipped
        )

    async def write_document(
        self,
        text: str,
        *,
        source: str | None,
        occurred_at: datetime | None,
        pinned: bool = False,
    ) -> list[MemoryNote]:
        """Ingested notes: valid time is when the material is from (e.g. lecture date) and
        transaction time is now, when the system learned it. `pinned` documents (a role's
        knowledge base) are never archived, nor are the facts sleep draws from them."""
        header = f"[Source: {source}]\n" if source else ""
        contents = [header + chunk for chunk in chunk_text(text)]
        if not contents:
            return []
        vecs = await aembed_documents(self._embedder, contents)
        return await self._store.insert_notes(
            [
                NewNote(
                    tier=Tier.EPISODE, content=c, embedding=v, valid_from=occurred_at, pinned=pinned
                )
                for c, v in zip(contents, vecs, strict=True)
            ]
        )
