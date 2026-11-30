import asyncio
import sqlite3

import pytest
from httpx import ASGITransport, AsyncClient

from app.db import (CancellationSafeAiosqliteConnection, _BACKGROUND_CLOSES,
                    pending_background_closes)
from app.main import create_app
from app.peer_review import REVIEW_SYSTEM
from collective_fakes import CollectiveFake, configured


@pytest.mark.asyncio
async def test_review_cancellation_closes_workers_and_sqlite_handles(tmp_path, monkeypatch):
    path = tmp_path / 'cleanup.db'
    app = create_app(configured(database_url=f'sqlite+aiosqlite:///{path}'), CollectiveFake())
    connections = []
    original = CancellationSafeAiosqliteConnection._connect

    async def connect(connection):
        result = await original(connection)
        connections.append((connection, connection._connection))
        return result

    monkeypatch.setattr(CancellationSafeAiosqliteConnection, '_connect', connect)
    initial = set(asyncio.all_tasks())
    async with app.router.lifespan_context(app):
        original_generate = app.state.ai.generate
        entered = asyncio.Event()

        async def generate(routes, settings, system, prompt, output):
            if system == REVIEW_SYSTEM:
                entered.set()
                await asyncio.Event().wait()
            return await original_generate(routes, settings, system, prompt, output)

        monkeypatch.setattr(app.state.ai, 'generate', generate)
        async with AsyncClient(transport=ASGITransport(app=app), base_url='http://127.0.0.1:8000') as client:
            response = await client.post('/api/council', json={'question': 'Q'})
            sid = response.json()['session_id']
            await asyncio.wait_for(entered.wait(), 5)
            task = app.state.manager.tasks[sid]
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    # The application itself must drain background close tasks before lifespan
    # exits; the test does not finish them by hand.
    assert not pending_background_closes()
    await asyncio.sleep(0)
    assert not _BACKGROUND_CLOSES
    for connection, raw in connections:
        await asyncio.to_thread(connection.join, 5)
        assert not connection.is_alive()
        assert connection._connection is None
        with pytest.raises(sqlite3.ProgrammingError, match='closed'):
            _ = raw.in_transaction
    assert connections and not _BACKGROUND_CLOSES
    probe = sqlite3.connect(path, timeout=0)
    try:
        probe.execute('BEGIN IMMEDIATE')
        assert probe.in_transaction
        probe.rollback()
        assert not probe.in_transaction
    finally:
        probe.close()
    await asyncio.sleep(0)
    remaining = {task for task in asyncio.all_tasks() - initial
                 if task is not asyncio.current_task() and not task.done()}
    assert not remaining, [(task.get_name(), str(task.get_coro())) for task in remaining]
