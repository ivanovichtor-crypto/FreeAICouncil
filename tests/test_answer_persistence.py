import asyncio

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.collective_db import CollectiveResult
from app.db import ExpertResponse
from app.peer_review import SYNTHESIS_SYSTEM
from test_reliability import council, snapshot, assert_terminal


@pytest.mark.asyncio
@pytest.mark.parametrize('phase', ['expert', 'synthesis'])
@pytest.mark.parametrize('stop', ['cancel', 'repeat_cancel', 'deadline'])
@pytest.mark.parametrize('boundary', ['read', 'commit'])
async def test_received_answer_survives_cancellation(council, monkeypatch, phase, stop, boundary):
    orch, sid = council
    orch.ai.mode = 'experts' if phase == 'expert' else 'success'
    orch.s.council_budget = 600
    real_timeout = asyncio.timeout
    deadline_context = None

    class ControlledDeadline:
        async def __aenter__(self):
            nonlocal deadline_context
            deadline_context = real_timeout(None)
            await deadline_context.__aenter__()
            return self

        async def __aexit__(self, *args):
            return await deadline_context.__aexit__(*args)

    def timeout(delay):
        return ControlledDeadline() if delay == 600 else real_timeout(delay)

    monkeypatch.setattr(asyncio, 'timeout', timeout)
    received = False
    blocked = False
    entered, release = asyncio.Event(), asyncio.Event()
    original_generate = orch.ai.generate
    original_execute, original_get = AsyncSession.execute, AsyncSession.get
    original_finish, original_commit = orch._finish, AsyncSession.commit
    finish_raced = False

    async def generate(routes, settings, system, prompt, max_tokens):
        nonlocal received
        result = await original_generate(routes, settings, system, prompt, max_tokens)
        target = system == SYNTHESIS_SYSTEM if phase == 'synthesis' else (
            system != SYNTHESIS_SYSTEM and max_tokens == settings.generation_output_tokens
            and routes[0].provider == 'groq')
        if target:
            received = True
            result.text = '  received answer  '
            result.actual_provider, result.actual_model = 'actual-provider', 'actual-model'
        return result

    async def barrier():
        nonlocal blocked
        if received and not blocked:
            blocked = True
            entered.set()
            await release.wait()

    async def execute(db, statement, *args, **kwargs):
        if boundary == 'read' and phase == 'expert' and 'expert_responses.expert_slot =' in str(statement):
            await barrier()
        return await original_execute(db, statement, *args, **kwargs)

    async def get(db, entity, *args, **kwargs):
        if boundary == 'read' and phase == 'synthesis' and entity is CollectiveResult:
            await barrier()
        return await original_get(db, entity, *args, **kwargs)

    async def commit(db):
        if boundary == 'commit' and any(
            (getattr(row, 'text', None) or getattr(row, 'final_text', None)) == 'received answer'
            for row in db.dirty
        ):
            await barrier()
        return await original_commit(db)

    async def finish(*args):
        nonlocal finish_raced
        finish_raced |= blocked and not release.is_set()
        await original_finish(*args)

    monkeypatch.setattr(orch.ai, 'generate', generate)
    monkeypatch.setattr(AsyncSession, 'execute', execute)
    monkeypatch.setattr(AsyncSession, 'get', get)
    monkeypatch.setattr(AsyncSession, 'commit', commit)
    monkeypatch.setattr(orch, '_finish', finish)
    task = asyncio.create_task(orch.run(sid))
    try:
        async with real_timeout(30):
            await entered.wait()
            if stop == 'deadline':
                deadline_context.reschedule(asyncio.get_running_loop().time())
                # The loop executes the timeout callback before this future resumes.
                tick = asyncio.get_running_loop().create_future()
                asyncio.get_running_loop().call_later(0, tick.set_result, None)
                await tick
            else:
                task.cancel()
                if stop == 'repeat_cancel':
                    tick = asyncio.get_running_loop().create_future()
                    asyncio.get_running_loop().call_later(0, tick.set_result, None)
                    await tick
                    assert not task.done()
                    task.cancel()
            assert not task.done()
            release.set()
            if stop == 'deadline':
                await task
            else:
                with pytest.raises(asyncio.CancelledError):
                    await task
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    row, experts, result = await snapshot(orch, sid)
    answer = result if phase == 'synthesis' else next(e for e in experts if e.expert_slot == 'groq_expert')
    assert (answer.final_text if phase == 'synthesis' else answer.text) == 'received answer'
    assert answer.actual_provider == 'actual-provider'
    assert answer.actual_model == 'actual-model'
    assert (answer.synthesis_status if phase == 'synthesis' else answer.status) == 'succeeded'
    assert (answer.completed_at if phase == 'synthesis' else answer.finished_at) is not None
    if phase == 'expert':
        assert answer.duration_ms >= 0
    assert not finish_raced
    assert row.status == ('partial' if stop == 'deadline' else 'interrupted')
    if stop == 'deadline':
        assert row.error_code == 'deadline_exceeded'
    assert_terminal(orch, row, experts, result)


@pytest.mark.asyncio
@pytest.mark.parametrize('phase', ['expert', 'synthesis'])
async def test_answer_persistence_timeout_is_drained(council, monkeypatch, phase):
    orch, sid = council
    orch.ai.mode = 'success'
    orch.s.council_budget = 60
    orch.persistence_timeout = 60
    original_commit, original_close = AsyncSession.commit, AsyncSession.close
    real_timeout = asyncio.timeout
    entered, cancelled, release, cleaned = (asyncio.Event() for _ in range(4))
    target_db, target_timer = None, None
    expected = f'{sid}-groq_expert-save' if phase == 'expert' else f'{sid}-synthesis-save'

    class ControlledTimeout:
        async def __aenter__(self):
            nonlocal target_timer
            target_timer = real_timeout(None)
            await target_timer.__aenter__()
            return self

        async def __aexit__(self, *args):
            return await target_timer.__aexit__(*args)

    def timeout(delay):
        task = asyncio.current_task()
        return ControlledTimeout() if task and task.get_name() == expected and delay == 60 else real_timeout(delay)

    async def commit(db):
        nonlocal target_db
        target = next((row for row in db.dirty if (
            isinstance(row, CollectiveResult) and row.synthesis_status == 'succeeded'
            if phase == 'synthesis' else isinstance(row, ExpertResponse)
            and row.expert_slot == 'groq_expert' and row.status == 'succeeded')), None)
        if target is not None and target_db is None:
            target_db = db
            await db.flush()
            entered.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                await release.wait()
                raise
        await original_commit(db)

    async def close(db):
        try:
            await original_close(db)
        finally:
            if db is target_db:
                cleaned.set()

    monkeypatch.setattr(asyncio, 'timeout', timeout)
    monkeypatch.setattr(AsyncSession, 'commit', commit)
    monkeypatch.setattr(AsyncSession, 'close', close)
    task = asyncio.create_task(orch.run(sid))
    try:
        async with real_timeout(30):
            await entered.wait()
            assert target_timer is not None
            target_timer.reschedule(asyncio.get_running_loop().time())
            await cancelled.wait()
            assert not task.done() and not cleaned.is_set()
            release.set()
            await task
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    assert cleaned.is_set()
    row, experts, result = await snapshot(orch, sid)
    answer = result if phase == 'synthesis' else next(e for e in experts if e.expert_slot == 'groq_expert')
    assert (answer.synthesis_status if phase == 'synthesis' else answer.status) == 'failed'
    assert (answer.final_text if phase == 'synthesis' else answer.text) is None
    assert_terminal(orch, row, experts, result)
    async with orch.sessions() as db:
        assert (await db.execute(text('PRAGMA integrity_check'))).scalar_one() == 'ok'
        await db.execute(text('UPDATE council_sessions SET question = question WHERE id = :sid'), {'sid': sid})
        await db.commit()
