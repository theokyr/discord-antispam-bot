from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class QueueResult:
    ok: bool
    value: Any = None
    error: str = ""
    detail: str = ""


@dataclass(frozen=True)
class WorkerHealth:
    queue_overloaded: bool
    worker_degraded: bool
    queued_items: int


class AnalysisQueue:
    def __init__(
        self,
        *,
        max_size: int,
        max_global_workers: int,
        max_per_guild_workers: int = 1,
        job_timeout_seconds: float = 30,
    ) -> None:
        _require_positive_int("max_size", max_size)
        _require_positive_int("max_global_workers", max_global_workers)
        _require_positive_int("max_per_guild_workers", max_per_guild_workers)
        _require_positive_number("job_timeout_seconds", job_timeout_seconds)

        self._queue: asyncio.Queue[object] = asyncio.Queue(maxsize=max_size)
        self._global_semaphore = asyncio.Semaphore(max_global_workers)
        self._guild_semaphores: dict[int, asyncio.Semaphore] = {}
        self._max_per_guild_workers = max_per_guild_workers
        self._job_timeout_seconds = job_timeout_seconds
        self._queue_overloaded = False
        self._worker_degraded = False

    async def enqueue(self, item: object) -> QueueResult:
        await self._queue.put(item)
        return QueueResult(ok=True, value=item)

    async def try_enqueue(self, item: object) -> QueueResult:
        try:
            self._queue.put_nowait(item)
        except asyncio.QueueFull:
            self._queue_overloaded = True
            return QueueResult(ok=False, error="queue_full")
        return QueueResult(ok=True, value=item)

    async def dequeue(self) -> object:
        return await self._queue.get()

    def task_done(self) -> None:
        self._queue.task_done()

    async def run_job(
        self,
        job: Callable[[], Awaitable[Any]],
        *,
        guild_id: int | None = None,
    ) -> QueueResult:
        if guild_id is None:
            async with self._global_semaphore:
                return await self._run_timed_job(job)

        _require_positive_int("guild_id", guild_id)
        async with self._guild_semaphore(guild_id):
            async with self._global_semaphore:
                return await self._run_timed_job(job)

    def health(self) -> WorkerHealth:
        return WorkerHealth(
            queue_overloaded=self._queue_overloaded,
            worker_degraded=self._worker_degraded,
            queued_items=self._queue.qsize(),
        )

    def reset_health(self) -> None:
        self._queue_overloaded = False
        self._worker_degraded = False

    def _guild_semaphore(self, guild_id: int) -> asyncio.Semaphore:
        semaphore = self._guild_semaphores.get(guild_id)
        if semaphore is None:
            semaphore = asyncio.Semaphore(self._max_per_guild_workers)
            self._guild_semaphores[guild_id] = semaphore
        return semaphore

    async def _run_timed_job(
        self,
        job: Callable[[], Awaitable[Any]],
    ) -> QueueResult:
        try:
            value = await asyncio.wait_for(job(), timeout=self._job_timeout_seconds)
        except asyncio.TimeoutError:
            self._worker_degraded = True
            return QueueResult(ok=False, error="timeout")
        except Exception as exc:
            self._worker_degraded = True
            return QueueResult(ok=False, error="job_failed", detail=str(exc))
        return QueueResult(ok=True, value=value)


def _require_positive_int(name: str, value: int) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive int")


def _require_positive_number(name: str, value: float) -> None:
    if type(value) not in {int, float} or value <= 0:
        raise ValueError(f"{name} must be positive")
