import asyncio

import pytest

import app.collective_ai as collective_ai
from test_reliability import council, snapshot


def capture_dispatch(monkeypatch):
    created = []
    original = collective_ai.CollectiveAI

    class Capturing(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            created.append(self)

    monkeypatch.setattr(collective_ai, 'CollectiveAI', Capturing)
    return created


def assert_balanced(state):
    assert state['committed'] == state['spent']
    assert state['overrun'] == 0
    assert state['available'] >= 0


@pytest.mark.asyncio
async def test_budget_is_balanced_after_successful_council(council, monkeypatch):
    orch, sid = council
    orch.ai.mode = 'success'
    created = capture_dispatch(monkeypatch)
    await orch.run(sid)
    row, _, _ = await snapshot(orch, sid)
    assert row.status == 'completed'
    assert len(created) == 1
    state = await created[0].budget.snapshot()
    assert_balanced(state)
    assert all(amount > 0 for amount in state['spent'].values())


@pytest.mark.asyncio
async def test_budget_is_balanced_after_failed_council(council, monkeypatch):
    orch, sid = council
    orch.ai.mode = 'all_fail'
    created = capture_dispatch(monkeypatch)
    await orch.run(sid)
    row, _, _ = await snapshot(orch, sid)
    assert row.status == 'failed'
    assert len(created) == 1
    state = await created[0].budget.snapshot()
    assert_balanced(state)
    assert state['spent']['generation'] > 0


@pytest.mark.asyncio
async def test_budget_is_balanced_after_cancelled_council(council, monkeypatch):
    orch, sid = council
    orch.ai.mode = 'experts'
    created = capture_dispatch(monkeypatch)
    task = asyncio.create_task(orch.run(sid))
    try:
        async with asyncio.timeout(2):
            await orch.ai.entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    row, _, _ = await snapshot(orch, sid)
    assert row.status == 'interrupted'
    assert len(created) == 1
    assert_balanced(await created[0].budget.snapshot())
