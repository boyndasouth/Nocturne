"""Plain result types. Every field mirrors the API's JSON; `raw` keeps the whole response."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

TurnRole = Literal["user", "assistant", "system", "tool"]


@dataclass(frozen=True)
class Turn:
    role: TurnRole
    content: str
    occurred_at: datetime | None = None

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.occurred_at is not None:
            out["occurred_at"] = self.occurred_at.isoformat()
        return out


TurnLike = Turn | tuple[str, str] | dict[str, Any]


def to_turn_json(t: TurnLike) -> dict[str, Any]:
    """A Turn, a (role, content) pair, or an OpenAI-style {"role", "content"} message."""
    if isinstance(t, Turn):
        return t.to_json()
    if isinstance(t, tuple):
        role, content = t
        return {"role": role, "content": content}
    out = {"role": t["role"], "content": t.get("content") or ""}
    if t.get("occurred_at") is not None:
        at = t["occurred_at"]
        out["occurred_at"] = at.isoformat() if isinstance(at, datetime) else at
    return out


def _dt(v: str | None) -> datetime | None:
    return None if v is None else datetime.fromisoformat(v.replace("Z", "+00:00"))


@dataclass(frozen=True)
class Memory:
    id: str
    ref: str | None
    tier: str  # theme | fact | episode
    status: str
    content: str
    valid_from: datetime | None
    valid_to: datetime | None
    recorded_at: datetime | None
    score: float
    via: str

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Memory:
        return cls(
            id=d["id"],
            ref=d.get("ref"),
            tier=d["tier"],
            status=d["status"],
            content=d["content"],
            valid_from=_dt(d.get("valid_from")),
            valid_to=_dt(d.get("valid_to")),
            recorded_at=_dt(d.get("recorded_at")),
            score=float(d["score"]),
            via=d.get("via", "search"),
        )


@dataclass(frozen=True)
class Recall:
    context: str
    guide: str
    memories: list[Memory]
    role_id: str
    role_instructions: str
    raw: dict[str, Any] = field(repr=False, default_factory=dict)

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Recall:
        role = d.get("role") or {}
        return cls(
            context=d["context"],
            guide=d["guide"],
            memories=[Memory.from_json(m) for m in d.get("memories", [])],
            role_id=role.get("id", "default"),
            role_instructions=role.get("instructions", ""),
            raw=d,
        )

    def ref_ids(self, answer: str) -> list[str]:
        """Ids of the memories an answer cites as [M#], for `feedback`."""
        by_ref = {m.ref: m.id for m in self.memories if m.ref}
        seen: dict[str, None] = {}
        for ref, note_id in by_ref.items():
            if f"[{ref}]" in answer:
                seen[note_id] = None
        return list(seen)

    def system_prompt(self, base: str = "", *, include_role: bool = True) -> str:
        """`base` (your own system prompt), how to read memories, the role's instructions,
        and the memories themselves: a complete system prompt for your model."""
        parts = [p for p in (base.strip(), self.guide) if p]
        if include_role and self.role_instructions:
            parts.append(f"<role>\n{self.role_instructions}\n</role>")
        parts.append(f"<memories>\n{self.context}\n</memories>")
        return "\n\n".join(parts)


@dataclass(frozen=True)
class Remembered:
    episode_ids: list[str]
    duplicates: int
    skipped_turns: int
    remembered_left: int | None

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Remembered:
        return cls(
            episode_ids=list(d["episode_ids"]),
            duplicates=int(d["duplicates"]),
            skipped_turns=int(d["skipped_turns"]),
            remembered_left=d.get("remembered_left"),
        )


@dataclass(frozen=True)
class Role:
    id: str
    name: str
    instructions: str
    extraction_focus: str
    decay_multiplier: float
    archived: bool

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Role:
        return cls(
            id=d["id"],
            name=d["name"],
            instructions=d.get("instructions", ""),
            extraction_focus=d.get("extraction_focus", ""),
            decay_multiplier=float(d.get("decay_multiplier", 1.0)),
            archived=bool(d.get("archived", False)),
        )


@dataclass(frozen=True)
class EndUser:
    """An end user of your app, with their own memory inside a role."""

    id: str
    notes: int  # active notes (episodes, facts and themes)
    facts: int
    pending: int  # turns waiting for the next sleep cycle
    created_at: datetime | None = None
    last_at: datetime | None = None  # when their latest note was recorded

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> EndUser:
        def when(v: str | None) -> datetime | None:
            return datetime.fromisoformat(v) if v else None

        return cls(
            id=d["id"],
            notes=int(d.get("notes", 0)),
            facts=int(d.get("facts", 0)),
            pending=int(d.get("pending", 0)),
            created_at=when(d.get("created_at")),
            last_at=when(d.get("last_at")),
        )
