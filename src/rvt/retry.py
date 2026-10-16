"""Retries with exponential backoff and jitter, for calls that fail
transiently (the LLM CLI, model downloads)."""

from __future__ import annotations

import asyncio
import logging
import random
import time
from collections.abc import Awaitable, Callable
from typing import TypeVar

T = TypeVar("T")
_LOG = logging.getLogger(__name__)


def backoff_delays(
    attempts: int, base: float = 0.5, cap: float = 8.0, seed: int | None = None
) -> list[float]:
    """Delays before retries 1..attempts-1: base·2^n with ±25% jitter, capped."""
    rng = random.Random(seed)
    return [
        min(cap, base * 2**n) * rng.uniform(0.75, 1.25) for n in range(attempts - 1)
    ]


async def retry_async(
    fn: Callable[[], Awaitable[T]],
    *,
    attempts: int = 3,
    base: float = 0.5,
    cap: float = 8.0,
    retry_on: tuple[type[BaseException], ...] = (Exception,),
    what: str = "call",
) -> T:
    delays = backoff_delays(attempts, base, cap)
    for attempt in range(attempts):
        try:
            return await fn()
        except retry_on as exc:
            if attempt == attempts - 1:
                raise
            _LOG.warning(
                "%s failed, retrying",
                what,
                extra={"attempt": attempt + 1, "error": str(exc)[:200]},
            )
            await asyncio.sleep(delays[attempt])
    raise AssertionError("unreachable")


def retry_sync(
    fn: Callable[[], T],
    *,
    attempts: int = 3,
    base: float = 0.5,
    cap: float = 8.0,
    retry_on: tuple[type[BaseException], ...] = (Exception,),
    what: str = "call",
) -> T:
    delays = backoff_delays(attempts, base, cap)
    for attempt in range(attempts):
        try:
            return fn()
        except retry_on as exc:
            if attempt == attempts - 1:
                raise
            _LOG.warning(
                "%s failed, retrying",
                what,
                extra={"attempt": attempt + 1, "error": str(exc)[:200]},
            )
            time.sleep(delays[attempt])
    raise AssertionError("unreachable")
