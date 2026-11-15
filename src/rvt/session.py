"""Session state: language pair, glossaries and the conversation so far.

Kept in memory by default, or in Redis (``RVT_REDIS_URL``) so a session
survives a reconnect or a server restart and can be resumed from another
server process; the handover summary then covers the whole conversation.
"""

from __future__ import annotations

import time
import uuid
from typing import Protocol

from pydantic import BaseModel, Field


class TurnRecord(BaseModel):
    turn: int
    source_lang: str
    target_lang: str
    source_text: str
    target_text: str
    at: float = Field(default_factory=time.time)


class SessionState(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    source_lang: str = "en"
    target_lang: str = "es"
    # "en-es" → {source term: required translation}
    glossaries: dict[str, dict[str, str]] = Field(default_factory=dict)
    created_at: float = Field(default_factory=time.time)
    turns: int = 0

    @property
    def pair(self) -> str:
        return f"{self.source_lang}-{self.target_lang}"

    def glossary(self) -> dict[str, str]:
        return self.glossaries.get(self.pair, {})


class SessionStore(Protocol):
    async def load(self, session_id: str) -> SessionState | None: ...
    async def save(self, state: SessionState) -> None: ...
    async def append_turn(self, session_id: str, record: TurnRecord) -> None: ...
    async def history(self, session_id: str) -> list[TurnRecord]: ...
    async def delete(self, session_id: str) -> None: ...
    async def ping(self) -> None: ...


class MemorySessionStore:
    def __init__(self) -> None:
        self._states: dict[str, SessionState] = {}
        self._history: dict[str, list[TurnRecord]] = {}

    async def load(self, session_id: str) -> SessionState | None:
        state = self._states.get(session_id)
        return state.model_copy(deep=True) if state else None

    async def save(self, state: SessionState) -> None:
        self._states[state.id] = state.model_copy(deep=True)

    async def append_turn(self, session_id: str, record: TurnRecord) -> None:
        self._history.setdefault(session_id, []).append(record)

    async def history(self, session_id: str) -> list[TurnRecord]:
        return list(self._history.get(session_id, []))

    async def delete(self, session_id: str) -> None:
        self._states.pop(session_id, None)
        self._history.pop(session_id, None)

    async def ping(self) -> None:
        return None


class RedisSessionStore:
    """``rvt:session:<id>`` holds the state as JSON, ``rvt:history:<id>`` a
    list of turn records. Both expire ``ttl`` seconds after the last write."""

    def __init__(self, client, ttl: int = 6 * 3600) -> None:
        self.r = client  # a redis.asyncio.Redis (or fakeredis in tests)
        self.ttl = ttl

    @classmethod
    def from_url(cls, url: str, ttl: int = 6 * 3600) -> RedisSessionStore:
        import redis.asyncio as redis

        return cls(redis.from_url(url), ttl)

    @staticmethod
    def _keys(session_id: str) -> tuple[str, str]:
        return f"rvt:session:{session_id}", f"rvt:history:{session_id}"

    async def load(self, session_id: str) -> SessionState | None:
        raw = await self.r.get(self._keys(session_id)[0])
        return SessionState.model_validate_json(raw) if raw else None

    async def save(self, state: SessionState) -> None:
        await self.r.set(self._keys(state.id)[0], state.model_dump_json(), ex=self.ttl)

    async def append_turn(self, session_id: str, record: TurnRecord) -> None:
        key = self._keys(session_id)[1]
        async with self.r.pipeline(transaction=True) as pipe:
            pipe.rpush(key, record.model_dump_json())
            pipe.expire(key, self.ttl)
            await pipe.execute()

    async def history(self, session_id: str) -> list[TurnRecord]:
        raw = await self.r.lrange(self._keys(session_id)[1], 0, -1)
        return [TurnRecord.model_validate_json(item) for item in raw]

    async def delete(self, session_id: str) -> None:
        await self.r.delete(*self._keys(session_id))

    async def ping(self) -> None:
        await self.r.ping()


def make_store(redis_url: str = "", ttl: int = 6 * 3600) -> SessionStore:
    if redis_url:
        return RedisSessionStore.from_url(redis_url, ttl)
    return MemorySessionStore()
