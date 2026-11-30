import asyncio

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.db import CouncilSession
from test_reliability import council, snapshot


@pytest.mark.asyncio
async def test_sqlite_concurrent_finalizers_preserve_first_commit(council, monkeypatch):
    orch, sid = council
    claimed, release, contender_entered = (asyncio.Event() for _ in range(3))
    original_get, original_execute = AsyncSession.get, AsyncSession.execute

    async def get(db, entity, *args, **kwargs):
        if entity is CouncilSession and asyncio.current_task().get_name() == 'first-finalizer':
            claimed.set()
            await release.wait()
        return await original_get(db, entity, *args, **kwargs)

    async def execute(db, statement, *args, **kwargs):
        if asyncio.current_task().get_name() == 'second-finalizer':
            contender_entered.set()
        return await original_execute(db, statement, *args, **kwargs)

    monkeypatch.setattr(AsyncSession, 'get', get)
    monkeypatch.setattr(AsyncSession, 'execute', execute)
    first = asyncio.create_task(orch._finish(sid, 'interrupted', 'first', 'first', None),
                                name='first-finalizer')
    second = None
    try:
        async with asyncio.timeout(10):
            await claimed.wait()
            second = asyncio.create_task(orch._finish(sid, 'failed', 'second', 'second', None),
                                         name='second-finalizer')
            await contender_entered.wait()
            release.set()
            await asyncio.gather(first, second)
    finally:
        release.set()
        for task in (first, second):
            if task is not None and not task.done():
                task.cancel()
        await asyncio.gather(*(t for t in (first, second) if t is not None), return_exceptions=True)

    row, experts, result = await snapshot(orch, sid)
    assert (row.status, row.error_code) == ('interrupted', 'first')
    assert (result.status, result.error_code) == ('interrupted', 'first')
    assert all(expert.error_code == 'first' for expert in experts)
