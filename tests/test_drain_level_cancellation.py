import asyncio

import anyio
import pytest

from app.db import _drain, _drain_quietly
from app.orchestrator import Orchestrator


@pytest.mark.asyncio
@pytest.mark.parametrize('drain,propagates', [
    (_drain, True), (_drain_quietly, False), (Orchestrator._await_owned, True),
])
async def test_draining_under_level_cancellation_does_not_spin(monkeypatch, drain, propagates):
    entered, release = asyncio.Event(), asyncio.Event()
    shield_calls = 0
    real_shield = asyncio.shield

    def shield(task):
        nonlocal shield_calls
        shield_calls += 1
        return real_shield(task)

    monkeypatch.setattr(asyncio, 'shield', shield)

    async def child():
        entered.set()
        await release.wait()

    owned = asyncio.create_task(child())
    await entered.wait()
    cancelled = []

    async def owner():
        with anyio.CancelScope() as scope:
            scope.cancel()
            try:
                await drain(owned)
            except asyncio.CancelledError:
                cancelled.append(True)
        return scope.cancelled_caught

    task = asyncio.create_task(owner())
    try:
        for _ in range(100):
            await asyncio.sleep(0)
        assert not task.done()
        assert shield_calls <= 3, f'drain retried shield {shield_calls} times'
    finally:
        release.set()
        await asyncio.gather(task, owned, return_exceptions=True)
    assert owned.done() and not owned.cancelled()
    assert bool(cancelled) is propagates
