import asyncio

import pytest
from sqlalchemy import select, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession

from app.collective_db import CollectiveResult, PeerReview, ReviewBatch
from app.collective_store import update
from app.db import ExpertResponse
from app.peer_review import SYNTHESIS_SYSTEM
from app.reviews import ModelIdentity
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


@pytest.mark.asyncio
async def test_committed_answer_recovered_after_close_timeout(council, monkeypatch):
    orch, sid = council
    orch.ai.mode = 'success'
    orch.s.council_budget = 60
    orch.persistence_timeout = 60
    real_timeout = asyncio.timeout
    timer = None
    committed, release = asyncio.Event(), asyncio.Event()
    target_db = None
    expected = f'{sid}-groq_expert-save'
    original_commit, original_close = AsyncSession.commit, AsyncSession.close

    class ControlledTimeout:
        async def __aenter__(self):
            nonlocal timer
            timer = real_timeout(None)
            await timer.__aenter__()
            return self

        async def __aexit__(self, *args):
            return await timer.__aexit__(*args)

    def timeout(delay):
        task = asyncio.current_task()
        return ControlledTimeout() if task and task.get_name() == expected and delay == 60 else real_timeout(delay)

    async def commit(db):
        nonlocal target_db
        target = any(isinstance(row, ExpertResponse) and row.expert_slot == 'groq_expert'
                     and row.status == 'succeeded' for row in db.dirty)
        await original_commit(db)
        if target:
            target_db = db
            committed.set()

    async def close(db):
        if db is target_db:
            await release.wait()
        await original_close(db)

    monkeypatch.setattr(asyncio, 'timeout', timeout)
    monkeypatch.setattr(AsyncSession, 'commit', commit)
    monkeypatch.setattr(AsyncSession, 'close', close)
    task = asyncio.create_task(orch.run(sid))
    try:
        async with real_timeout(30):
            await committed.wait()
            # The answer is durable while the save session is still closing.
            async with orch.sessions() as db:
                durable = (await db.execute(select(ExpertResponse).where(
                    ExpertResponse.session_id == sid,
                    ExpertResponse.expert_slot == 'groq_expert'))).scalar_one()
                assert (durable.status, durable.text) == ('succeeded', 'saved-groq')
            assert target_db is not None and not task.done() and timer is not None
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

    row, experts, result = await snapshot(orch, sid)
    assert row.status == 'completed' and row.error_code is None
    assert all(e.status == 'succeeded' and e.text for e in experts)
    assert result.synthesis_status == 'succeeded' and result.final_text == 'corrected code'
    assert result.winner_slot == 'groq_expert'
    assert [call[3] for call in orch.ai.calls].count('generation') == 4
    assert [call[3] for call in orch.ai.calls].count('peer_review') == 4
    assert [call[3] for call in orch.ai.calls].count('synthesis') == 1
    assert len(orch.ai.calls) == 9
    async with orch.sessions() as db:
        batches = list((await db.scalars(select(ReviewBatch).where(
            ReviewBatch.session_id == sid))).all())
        reviews = list((await db.scalars(select(PeerReview).where(
            PeerReview.session_id == sid))).all())
        answer = (await db.execute(select(ExpertResponse).where(
            ExpertResponse.session_id == sid,
            ExpertResponse.expert_slot == 'groq_expert'))).scalar_one()
    assert all(b.status == 'succeeded' for b in batches)
    assert len(reviews) == 12 and all(r.status == 'succeeded' for r in reviews)
    assert (answer.actual_provider, answer.actual_model) == ('groq', 'openai/gpt-oss-20b')
    assert answer.identity_confirmed and answer.canonical_model_id and answer.identity_source


@pytest.mark.asyncio
async def test_committed_answer_recovered_after_close_error(council, monkeypatch):
    orch, sid = council
    orch.ai.mode = 'success'
    orch.s.council_budget = 60
    committed = asyncio.Event()
    target_db = None
    injected = False
    original_commit, original_close = AsyncSession.commit, AsyncSession.close

    async def commit(db):
        nonlocal target_db
        target = any(isinstance(row, ExpertResponse) and row.expert_slot == 'groq_expert'
                     and row.status == 'succeeded' for row in db.dirty)
        await original_commit(db)
        if target:
            target_db = db
            committed.set()

    async def close(db):
        nonlocal injected
        if db is target_db:
            injected = True
            raise RuntimeError('injected close failure')
        await original_close(db)

    monkeypatch.setattr(AsyncSession, 'commit', commit)
    monkeypatch.setattr(AsyncSession, 'close', close)
    task = asyncio.create_task(orch.run(sid))
    try:
        async with asyncio.timeout(30):
            await committed.wait()
            await task
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    row, experts, result = await snapshot(orch, sid)
    assert injected
    assert row.status == 'completed' and row.error_code is None
    assert all(e.status == 'succeeded' and e.text for e in experts)
    assert result.synthesis_status == 'succeeded' and result.final_text == 'corrected code'
    assert result.winner_slot == 'groq_expert'
    assert [call[3] for call in orch.ai.calls].count('generation') == 4
    assert [call[3] for call in orch.ai.calls].count('peer_review') == 4
    assert [call[3] for call in orch.ai.calls].count('synthesis') == 1
    assert len(orch.ai.calls) == 9
    async with orch.sessions() as db:
        batches = list((await db.scalars(select(ReviewBatch).where(
            ReviewBatch.session_id == sid))).all())
        reviews = list((await db.scalars(select(PeerReview).where(
            PeerReview.session_id == sid))).all())
    assert all(b.status == 'succeeded' for b in batches)
    assert len(reviews) == 12 and all(r.status == 'succeeded' for r in reviews)


@pytest.mark.asyncio
async def test_uncommitted_answer_is_not_recovered(council, monkeypatch):
    orch, sid = council
    orch.ai.mode = 'success'
    orch.s.council_budget = 60
    injected = False
    others_saved = asyncio.Event()
    saved_slots = set()
    original_commit = AsyncSession.commit
    original_generate = orch.ai.generate

    async def commit(db):
        nonlocal injected
        succeeded = [row for row in db.dirty
                     if isinstance(row, ExpertResponse) and row.status == 'succeeded']
        target = any(row.expert_slot == 'groq_expert' for row in succeeded)
        if target and not injected:
            injected = True
            raise OperationalError('test', {}, Exception('injected commit failure'))
        await original_commit(db)
        saved_slots.update(row.expert_slot for row in succeeded)
        if len(saved_slots) == 3:
            others_saved.set()

    async def generate(routes, settings, system, prompt, max_tokens):
        if (routes[0].provider == 'groq'
                and max_tokens == settings.generation_output_tokens):
            await others_saved.wait()
        return await original_generate(routes, settings, system, prompt, max_tokens)

    monkeypatch.setattr(AsyncSession, 'commit', commit)
    monkeypatch.setattr(orch.ai, 'generate', generate)
    async with asyncio.timeout(30):
        await orch.run(sid)

    row, experts, result = await snapshot(orch, sid)
    answer = next(e for e in experts if e.expert_slot == 'groq_expert')
    assert injected
    assert row.status == 'partial' and row.error_code == 'internal_error'
    assert answer.status == 'failed' and answer.text is None
    generation_calls = [call for call in orch.ai.calls if call[3] == 'generation']
    assert len(generation_calls) == 4
    assert not [call for call in orch.ai.calls if call[3] in {'peer_review', 'synthesis'}]
    assert await orch._recover_persisted_answer(sid, 'groq_expert') is None


@pytest.mark.asyncio
async def test_durable_answer_recovery_is_idempotent(council):
    orch, sid = council
    slot = 'groq_expert'
    assert await update(orch.sessions, ExpertResponse, sid, slot, status='succeeded',
                        text='first', actual_provider='actual', actual_model='model',
                        canonical_model_id='fixture-groq', identity_source='fixture',
                        identity_confirmed=True)
    first = await orch._recover_persisted_answer(sid, slot)
    second = await orch._recover_persisted_answer(sid, slot)
    assert first == second == ('first', ModelIdentity('fixture-groq', 'fixture'))
    assert not await update(orch.sessions, ExpertResponse, sid, slot, status='succeeded',
                            text='replacement', actual_provider='other', actual_model='other',
                            canonical_model_id='other', identity_source='other',
                            identity_confirmed=True)
    third = await orch._recover_persisted_answer(sid, slot)
    assert third == first
    async with orch.sessions() as db:
        rows = list((await db.scalars(select(ExpertResponse).where(
            ExpertResponse.session_id == sid,
            ExpertResponse.expert_slot == slot))).all())
        assert len(rows) == 1
        assert (rows[0].text, rows[0].actual_provider, rows[0].actual_model) == (
            'first', 'actual', 'model')
    assert not orch.ai.calls


@pytest.mark.asyncio
async def test_durable_answer_verification_error_is_not_confirmed(council, monkeypatch):
    orch, sid = council
    slot = 'groq_expert'
    assert await update(orch.sessions, ExpertResponse, sid, slot, status='succeeded',
                        text='first', actual_provider='actual', actual_model='model',
                        canonical_model_id='fixture-groq', identity_source='fixture',
                        identity_confirmed=True)

    def broken_sessions():
        raise OperationalError('test', {}, Exception('verification unavailable'))

    monkeypatch.setattr(orch, 'sessions', broken_sessions)
    assert await orch._recover_persisted_answer(sid, slot) is None
