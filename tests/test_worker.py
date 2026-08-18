import asyncio

import pytest

from antiscam_bot.worker import AnalysisQueue


def test_queue_reports_overload_when_full():
    async def scenario():
        queue = AnalysisQueue(max_size=1, max_global_workers=1)
        await queue.enqueue(object())
        result = await queue.try_enqueue(object())
        return result, queue.health()

    result, health = asyncio.run(scenario())

    assert result.ok is False
    assert result.error == "queue_full"
    assert health.queue_overloaded is True
    assert health.queued_items == 1


def test_global_concurrency_cap_is_respected():
    async def scenario():
        running = 0
        peak = 0

        async def job():
            nonlocal running, peak
            running += 1
            peak = max(peak, running)
            await asyncio.sleep(0.01)
            running -= 1

        queue = AnalysisQueue(max_size=10, max_global_workers=1)
        await asyncio.gather(queue.run_job(job), queue.run_job(job))
        return peak

    assert asyncio.run(scenario()) == 1


def test_per_guild_concurrency_cap_is_respected():
    async def scenario():
        running = 0
        peak = 0

        async def job():
            nonlocal running, peak
            running += 1
            peak = max(peak, running)
            await asyncio.sleep(0.01)
            running -= 1

        queue = AnalysisQueue(max_size=10, max_global_workers=10, max_per_guild_workers=1)
        await asyncio.gather(
            queue.run_job(job, guild_id=1),
            queue.run_job(job, guild_id=1),
        )
        return peak

    assert asyncio.run(scenario()) == 1


def test_different_guilds_can_run_concurrently_when_global_limit_allows():
    async def scenario():
        running = 0
        peak = 0

        async def job():
            nonlocal running, peak
            running += 1
            peak = max(peak, running)
            await asyncio.sleep(0.01)
            running -= 1

        queue = AnalysisQueue(max_size=10, max_global_workers=10, max_per_guild_workers=1)
        await asyncio.gather(
            queue.run_job(job, guild_id=1),
            queue.run_job(job, guild_id=2),
        )
        return peak

    assert asyncio.run(scenario()) == 2


def test_same_guild_waiter_does_not_consume_global_capacity():
    async def scenario():
        running = 0
        peak = 0
        first_started = asyncio.Event()
        other_started = asyncio.Event()
        release = asyncio.Event()

        async def job(name):
            nonlocal running, peak
            running += 1
            peak = max(peak, running)
            if name == "first":
                first_started.set()
                await release.wait()
            elif name == "other":
                other_started.set()
            running -= 1

        queue = AnalysisQueue(max_size=10, max_global_workers=2, max_per_guild_workers=1)
        first = asyncio.create_task(queue.run_job(lambda: job("first"), guild_id=1))
        await first_started.wait()
        second_same_guild = asyncio.create_task(
            queue.run_job(lambda: job("second"), guild_id=1)
        )
        other_guild = asyncio.create_task(queue.run_job(lambda: job("other"), guild_id=2))

        await asyncio.wait_for(other_started.wait(), timeout=0.05)
        release.set()
        await asyncio.gather(first, second_same_guild, other_guild)
        return peak

    assert asyncio.run(scenario()) == 2


def test_timeout_marks_degraded_health():
    async def scenario():
        async def slow_job():
            await asyncio.sleep(1)

        queue = AnalysisQueue(
            max_size=10,
            max_global_workers=1,
            job_timeout_seconds=0.01,
        )
        result = await queue.run_job(slow_job)
        return result, queue.health()

    result, health = asyncio.run(scenario())

    assert result.ok is False
    assert result.error == "timeout"
    assert health.worker_degraded is True


def test_job_exceptions_mark_degraded_health():
    async def scenario():
        async def failing_job():
            raise RuntimeError("boom")

        queue = AnalysisQueue(max_size=10, max_global_workers=1)
        result = await queue.run_job(failing_job)
        return result, queue.health()

    result, health = asyncio.run(scenario())

    assert result.ok is False
    assert result.error == "job_failed"
    assert "boom" in result.detail
    assert health.worker_degraded is True


def test_successful_job_returns_value_without_degrading_health():
    async def scenario():
        async def job():
            return "ok"

        queue = AnalysisQueue(max_size=10, max_global_workers=1)
        result = await queue.run_job(job)
        return result, queue.health()

    result, health = asyncio.run(scenario())

    assert result.ok is True
    assert result.value == "ok"
    assert health.worker_degraded is False


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_size": 0, "max_global_workers": 1},
        {"max_size": 1, "max_global_workers": 0},
        {"max_size": 1, "max_global_workers": 1, "max_per_guild_workers": 0},
        {"max_size": 1, "max_global_workers": 1, "job_timeout_seconds": 0},
    ],
)
def test_queue_rejects_invalid_limits(kwargs):
    with pytest.raises(ValueError):
        AnalysisQueue(**kwargs)


def test_health_can_be_reset_after_overload_or_timeout():
    async def scenario():
        async def slow_job():
            await asyncio.sleep(1)

        queue = AnalysisQueue(
            max_size=1,
            max_global_workers=1,
            job_timeout_seconds=0.01,
        )
        await queue.enqueue(object())
        await queue.try_enqueue(object())
        await queue.run_job(slow_job)
        queue.reset_health()
        return queue.health()

    health = asyncio.run(scenario())

    assert health.queue_overloaded is False
    assert health.worker_degraded is False
