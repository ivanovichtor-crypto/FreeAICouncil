import asyncio
import json
import sqlite3

import pytest
from sqlalchemy import text
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession

from app.collective_db import CollectiveResult
from app.db import CouncilSession, ExpertResponse, init_db
from app.collective_store import update, get_child
from app.main import create_app
from test_reliability import council, snapshot


@pytest.mark.asyncio
async def test_synthesis_deadline_after_receipt_preserves_saved_result(council, monkeypatch):
    orch, sid = council
    orch.ai.mode = 'success'
    orch.s.council_budget = 600
    orch.s.judge_budget = 599
    real_timeout = asyncio.timeout
    timer = None
    entered, release = asyncio.Event(), asyncio.Event()
    original_commit = AsyncSession.commit

    class ControlledTimeout:
        async def __aenter__(self):
            nonlocal timer
            timer = real_timeout(None)
            await timer.__aenter__()
            return self

        async def __aexit__(self, *args):
            return await timer.__aexit__(*args)

    def timeout(delay):
        return ControlledTimeout() if delay == 599 else real_timeout(delay)

    async def commit(db):
        if any(isinstance(row, CollectiveResult) and row.synthesis_status == 'succeeded'
               for row in db.dirty):
            entered.set()
            await release.wait()
        await original_commit(db)

    monkeypatch.setattr(asyncio, 'timeout', timeout)
    monkeypatch.setattr(AsyncSession, 'commit', commit)
    task = asyncio.create_task(orch.run(sid))
    try:
        async with real_timeout(30):
            await entered.wait()
            timer.reschedule(asyncio.get_running_loop().time())
            tick = asyncio.get_running_loop().create_future()
            asyncio.get_running_loop().call_later(0, tick.set_result, None)
            await tick
            release.set()
            await task
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    row, _, result = await snapshot(orch, sid)
    assert row.status == result.status == 'partial'
    assert row.error_code == 'timeout'
    assert result.synthesis_status == 'succeeded'
    assert result.final_text == 'corrected code'
    assert result.actual_provider and result.actual_model


@pytest.mark.asyncio
async def test_finalization_exhaustion_is_not_reclassified(council, monkeypatch):
    orch, sid = council
    orch.ai.mode = 'success'
    orch.finalization_retry_delay = 0
    calls = []
    error = OperationalError('test', {}, Exception('unavailable'))

    async def broken(sid, status, code, msg, start):
        calls.append((status, code))
        if len(calls) <= orch.finalization_attempts:
            raise error
        raise AssertionError('unexpected second finalization cycle')

    monkeypatch.setattr(orch, '_finish', broken)
    with pytest.raises(OperationalError) as caught:
        await orch.run(sid)
    assert caught.value is error
    assert calls == [('completed', None)] * orch.finalization_attempts
    row, experts, result = await snapshot(orch, sid)
    assert row.status == 'running'
    assert all(e.status == 'succeeded' and e.text for e in experts)
    assert result.synthesis_status == 'succeeded' and result.final_text == 'corrected code'


@pytest.mark.asyncio
async def test_default_settings_are_used_for_startup_recovery(council, monkeypatch):
    orch, sid = council
    async with orch.sessions() as db:
        row = await db.get(CouncilSession, sid)
        row.status = 'running'
        await db.commit()
    monkeypatch.setattr('app.main.Settings', lambda: orch.s)
    app = create_app(ai_client=orch.ai)
    async with app.router.lifespan_context(app):
        row, _, result = await snapshot(orch, sid)
        assert row.status == result.status == 'interrupted'
        assert row.error_code == 'process_interrupted'


@pytest.mark.asyncio
async def test_failed_finalization_rolls_back_and_can_be_retried(council, monkeypatch):
    orch, sid = council
    orch.ai.mode = 'success'
    orch.finalization_attempts = 1
    original_commit = AsyncSession.commit
    failed = False

    async def commit(db):
        nonlocal failed
        if not failed and any(isinstance(row, CouncilSession) and row.phase == 'finished'
                              for row in db.dirty):
            await db.flush()
            failed = True
            raise OperationalError('test', {}, Exception('injected failure after flush'))
        await original_commit(db)

    monkeypatch.setattr(AsyncSession, 'commit', commit)
    with pytest.raises(OperationalError):
        await orch.run(sid)
    row, experts, result = await snapshot(orch, sid)
    assert failed and row.status == 'running' and result.status == 'running'
    assert result.synthesis_status == 'succeeded' and result.final_text == 'corrected code'
    assert all(e.status == 'succeeded' and e.text for e in experts)
    await orch._settle(sid, 'completed', None, None, None)
    first, _, result = await snapshot(orch, sid)
    await orch._settle(sid, 'failed', 'later', 'later', None)
    second, _, again = await snapshot(orch, sid)
    assert first.status == second.status == result.status == again.status == 'completed'
    assert second.error_code is None and again.final_text == 'corrected code'
    assert second.finished_at == first.finished_at
    async with orch.sessions() as db:
        assert (await db.execute(text('PRAGMA integrity_check'))).scalar_one() == 'ok'
        await db.execute(text('UPDATE council_sessions SET question = question WHERE id = :sid'), {'sid': sid})
        await db.commit()


@pytest.mark.asyncio
async def test_first_saved_answer_and_usage_survive_replay(council):
    orch, sid = council
    slot = orch.s.collective_participants[0].name
    first = {'total_tokens': 10}
    assert await update(orch.sessions, ExpertResponse, sid, slot, status='running')
    assert await update(orch.sessions, ExpertResponse, sid, slot, status='succeeded',
                        text='first', actual_provider='actual', actual_model='model', usage=first)
    assert not await update(orch.sessions, ExpertResponse, sid, slot, status='succeeded',
                            text='replacement', actual_provider='other', usage={'total_tokens': 999})
    assert not await update(orch.sessions, ExpertResponse, sid, slot, status='running')
    async with orch.sessions() as db:
        answer = await get_child(db, ExpertResponse, sid, slot)
        session = await db.get(CouncilSession, sid)
        assert (answer.status, answer.text, answer.actual_provider, answer.actual_model) == (
            'succeeded', 'first', 'actual', 'model')
        assert json.loads(session.config_snapshot)['usage_' + slot] == first


@pytest.mark.asyncio
async def test_saved_review_batch_survives_late_accounting_error(council, monkeypatch):
    from sqlalchemy import select
    from app.ai import AIError
    from app.budget import TokenBudgetManager
    from app.collective_db import ReviewBatch, PeerReview

    orch, sid = council
    orch.ai.mode = 'success'
    original = TokenBudgetManager.settle
    failed = False

    async def settle(manager, reservation, actual_tokens=None):
        nonlocal failed
        if manager._entry(reservation)[0] == 'peer_review' and not failed:
            failed = True
            raise AIError('late_error', 'failure after persistence')
        await original(manager, reservation, actual_tokens)

    monkeypatch.setattr(TokenBudgetManager, 'settle', settle)
    await orch.run(sid)
    async with orch.sessions() as db:
        batches = (await db.scalars(select(ReviewBatch).where(ReviewBatch.session_id == sid))).all()
        reviews = (await db.scalars(select(PeerReview).where(PeerReview.session_id == sid))).all()
        assert failed
        assert all(b.status == 'succeeded' and b.error_code is None for b in batches)
        assert all(r.status == 'succeeded' and r.score is not None for r in reviews)


@pytest.mark.asyncio
async def test_one_review_storage_failure_does_not_cancel_other_packages(council, monkeypatch):
    from sqlalchemy import select
    from app.collective_db import ReviewBatch, PeerReview
    import app.collective_store as store

    orch, sid = council
    orch.ai.mode = 'success'
    first = orch.s.collective_participants[0].name
    original = store.save_review_package
    failed = False

    async def save(sessions, sid, reviewer, valid, invalid, result, settings):
        nonlocal failed
        if reviewer == first and not failed:
            failed = True
            raise OperationalError('test', {}, Exception('single package failure'))
        return await original(sessions, sid, reviewer, valid, invalid, result, settings)

    monkeypatch.setattr(store, 'save_review_package', save)
    await orch.run(sid)
    row, experts, result = await snapshot(orch, sid)
    assert row.status == result.status == 'partial'
    assert all(e.status == 'succeeded' and e.text for e in experts)
    async with orch.sessions() as db:
        batches = (await db.scalars(select(ReviewBatch).where(ReviewBatch.session_id == sid))).all()
        reviews = (await db.scalars(select(PeerReview).where(PeerReview.session_id == sid))).all()
        assert failed
        assert next(b for b in batches if b.reviewer_slot == first).error_code == 'storage_error'
        assert sum(b.status == 'succeeded' for b in batches) == 3
        assert sum(r.status == 'succeeded' for r in reviews) == 9
        assert all(r.score is None for r in reviews if r.reviewer_slot == first)


@pytest.mark.asyncio
async def test_saved_synthesis_resists_late_failure_and_replay(council):
    orch, sid = council
    assert await update(orch.sessions, CollectiveResult, sid, synthesis_status='succeeded',
                        final_text='first', actual_provider='p', actual_model='m')
    assert not await update(orch.sessions, CollectiveResult, sid, synthesis_status='failed',
                            error_code='late_error')
    assert not await update(orch.sessions, CollectiveResult, sid, synthesis_status='succeeded',
                            final_text='second')
    async with orch.sessions() as db:
        result = await db.get(CollectiveResult, sid)
        assert (result.synthesis_status, result.final_text, result.error_code) == ('succeeded', 'first', None)
        assert (result.actual_provider, result.actual_model) == ('p', 'm')


@pytest.mark.asyncio
async def test_cancelled_session_close_releases_sqlite_lock(tmp_path, monkeypatch):
    engine, sessions = await init_db(f"sqlite+aiosqlite:///{tmp_path}/close.db")
    try:
        async with sessions() as db:
            db.add(CouncilSession(id='lock', question='Q', min_success=2))
            await db.commit()

        entered, release = asyncio.Event(), asyncio.Event()
        original_close = AsyncSession.close

        async def slow_close(db):
            entered.set()
            await release.wait()
            await original_close(db)

        monkeypatch.setattr(AsyncSession, 'close', slow_close)

        async def writer():
            async with sessions() as db:
                await db.execute(text(
                    "UPDATE council_sessions SET question='changed' WHERE id='lock'"
                ))

        task = asyncio.create_task(writer())
        await entered.wait()
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done(), "session close was cancelled instead of drained"
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

        async with asyncio.timeout(1):
            async with sessions() as db:
                await db.execute(text(
                    "UPDATE council_sessions SET question='ok' WHERE id='lock'"
                ))
                await db.commit()
        async with sessions() as db:
            assert (await db.execute(text('PRAGMA integrity_check'))).scalar_one() == 'ok'
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_cancelled_sqlite_write_is_drained_before_release(tmp_path, monkeypatch):
    """A cancelled write must finish before its SQLite lock can be reused.

    Cancelling the SQLAlchemy await directly invalidates the aiosqlite
    connection while its worker is still inside sqlite3.  The resulting lock
    can outlive every Python connection object and block finalization.
    """
    engine, sessions = await init_db(f'sqlite+aiosqlite:///{tmp_path}/drain.db')
    holder = None
    try:
        async with sessions() as db:
            db.add(CouncilSession(id='drain', question='Q', min_success=2))
            await db.commit()

        holder = sqlite3.connect(engine.url.database, timeout=5)
        holder.execute('BEGIN IMMEDIATE')
        entered = asyncio.Event()
        original_execute = AsyncSession.execute

        async def execute(db, statement, *args, **kwargs):
            if "question='blocked'" in str(statement):
                entered.set()
            return await original_execute(db, statement, *args, **kwargs)

        monkeypatch.setattr(AsyncSession, 'execute', execute)

        async def writer():
            async with sessions() as db:
                await db.execute(text(
                    "UPDATE council_sessions SET question='blocked' WHERE id='drain'"
                ))
                await db.commit()

        task = asyncio.create_task(writer())
        await asyncio.wait_for(entered.wait(), 1)
        await asyncio.sleep(0.05)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done(), "SQLite write was cancelled instead of drained"

        holder.rollback()
        holder.close()
        holder = None
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 2)

        async with asyncio.timeout(1):
            async with sessions() as db:
                await db.execute(text(
                    "UPDATE council_sessions SET question='ok' WHERE id='drain'"
                ))
                await db.commit()
        async with sessions() as db:
            assert (await db.execute(text('PRAGMA integrity_check'))).scalar_one() == 'ok'
    finally:
        if holder is not None:
            holder.rollback()
            holder.close()
        await engine.dispose()


@pytest.mark.asyncio
async def test_finalization_retries_after_cancelled_write(council, monkeypatch):
    orch, sid = council
    orch.ai.mode = 'success'
    orch.finalization_timeout = 1.0
    orch.finalization_attempts = 2
    orch.finalization_retry_delay = 0
    original_execute = AsyncSession.execute
    first = True

    async def execute(db, statement, *args, **kwargs):
        nonlocal first
        if (first and asyncio.current_task().get_name() == f'{sid}-finalize'
                and 'UPDATE council_sessions' in str(statement)):
            first = False
            await asyncio.sleep(0.6)
        return await original_execute(db, statement, *args, **kwargs)

    monkeypatch.setattr(AsyncSession, 'execute', execute)
    await orch.run(sid)
    row, experts, result = await snapshot(orch, sid)
    assert not first
    assert row.status == 'completed'
    assert result.synthesis_status == 'succeeded' and result.final_text
    async with orch.sessions() as db:
        assert (await db.execute(text('PRAGMA integrity_check'))).scalar_one() == 'ok'
