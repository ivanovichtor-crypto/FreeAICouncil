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


def instrument_review_save(monkeypatch, reviewer):
    import contextvars
    import app.collective_store as store

    marker = contextvars.ContextVar('review_save_target', default=False)
    captured = {}
    original = store.save_review_package

    async def save(sessions, sid, name, valid, invalid, result, settings):
        if name != reviewer:
            return await original(sessions, sid, name, valid, invalid, result, settings)
        captured['valid'] = list(valid)
        captured['invalid'] = set(invalid)
        token = marker.set(True)
        try:
            return await original(sessions, sid, name, valid, invalid, result, settings)
        finally:
            marker.reset(token)

    monkeypatch.setattr(store, 'save_review_package', save)
    return marker, captured


def limit_review_response(monkeypatch, orch, provider, keep):
    from dataclasses import replace
    from app.peer_review import REVIEW_SYSTEM

    original = orch.ai.generate

    async def generate(routes, settings, system, prompt, max_tokens):
        result = await original(routes, settings, system, prompt, max_tokens)
        if system == REVIEW_SYSTEM and routes[0].provider == provider:
            objects = json.loads(result.text)
            return replace(result, text=json.dumps(objects[:keep], ensure_ascii=False))
        return result

    monkeypatch.setattr(orch.ai, 'generate', generate)


def synthesis_reviews(orch):
    calls = [call for call in orch.ai.calls if call[3] == 'synthesis']
    assert len(calls) == 1
    return json.loads(calls[0][2])['reviews']


def expected_review_pairs(orch, reviewers=None):
    names = [slot.name for slot in orch.s.collective_participants]
    reviewers = names if reviewers is None else reviewers
    return {(reviewer, target) for reviewer in reviewers for target in names if reviewer != target}


async def save_durable_review_package(orch, sid, reviewer='groq_expert',
                                      invalid_targets=(), canonical_id='fixture-reviewer'):
    from app.ai import AIResult
    from app.collective_db import ReviewBatch
    from app.collective_store import save_review_package
    from app.reviews import Review

    names = [slot.name for slot in orch.s.collective_participants]
    for slot in names:
        async with orch.sessions() as db:
            answer = await get_child(db, ExpertResponse, sid, slot)
        if answer.status != 'succeeded':
            assert await update(orch.sessions, ExpertResponse, sid, slot,
                                status='succeeded', text=f'answer-{slot}',
                                actual_provider='fixture', actual_model=f'model-{slot}',
                                canonical_model_id=f'fixture-{slot}',
                                identity_source='fixture', identity_confirmed=True)
    assert await update(orch.sessions, ReviewBatch, sid, reviewer, status='running')
    invalid = set(invalid_targets)
    valid = [Review(reviewer=reviewer, target=target, correctness=80, reasoning=80,
                    completeness=80, instruction_adherence=80, rationale='evidence')
             for target in names if target != reviewer and target not in invalid]
    result = AIResult('review', 'fixture', 'review-model',
                      actual_provider='fixture', actual_model='review-model',
                      canonical_model_id=canonical_id,
                      identity_source='fixture', identity_confirmed=True)
    assert await save_review_package(orch.sessions, sid, reviewer, valid, invalid, result, orch.s)
    return valid, result


@pytest.mark.asyncio
async def test_review_evidence_recovered_after_close_error(council, monkeypatch):
    from sqlalchemy import select
    from app.collective_db import PeerReview, ReviewBatch

    orch, sid = council
    orch.ai.mode = 'success'
    orch.s.council_budget = 60
    marker, captured = instrument_review_save(monkeypatch, 'groq_expert')
    original_close = AsyncSession.close
    injected = False

    async def close(db):
        nonlocal injected
        if not injected and marker.get():
            injected = True
            await original_close(db)
            raise RuntimeError('injected review close failure')
        await original_close(db)

    monkeypatch.setattr(AsyncSession, 'close', close)
    await orch.run(sid)
    assert injected and len(captured['valid']) == 3
    row, experts, result = await snapshot(orch, sid)
    assert row.status == result.status == 'completed'
    assert result.synthesis_status == 'succeeded' and result.final_text == 'corrected code'
    assert all(expert.status == 'succeeded' for expert in experts)
    async with orch.sessions() as db:
        batches = list((await db.scalars(
            select(ReviewBatch).where(ReviewBatch.session_id == sid))).all())
        rows = list((await db.scalars(
            select(PeerReview).where(PeerReview.session_id == sid))).all())
    assert len(batches) == 4 and all(
        batch.status == 'succeeded' and batch.error_code is None for batch in batches)
    assert len(rows) == 12 and all(
        review.status == 'succeeded' and review.score is not None for review in rows)
    reviews = synthesis_reviews(orch)
    pairs = [(item['reviewer'], item['target']) for item in reviews]
    assert len(pairs) == len(set(pairs)) == 12
    assert set(pairs) == expected_review_pairs(orch)
    assert [call[3] for call in orch.ai.calls].count('generation') == 4
    assert [call[3] for call in orch.ai.calls].count('peer_review') == 4
    assert [call[3] for call in orch.ai.calls].count('synthesis') == 1
    assert len(orch.ai.calls) == 9


@pytest.mark.asyncio
async def test_review_evidence_recovered_after_close_timeout(council, monkeypatch):
    from sqlalchemy import select
    from app.collective_db import PeerReview, ReviewBatch

    orch, sid = council
    orch.ai.mode = 'success'
    orch.s.council_budget = 60
    orch.persistence_timeout = 60
    marker, captured = instrument_review_save(monkeypatch, 'groq_expert')
    original_close = AsyncSession.close
    committed, release = asyncio.Event(), asyncio.Event()
    target_seen = False

    async def close(db):
        nonlocal target_seen
        if not target_seen and marker.get():
            target_seen = True
            committed.set()
            await release.wait()
        await original_close(db)

    monkeypatch.setattr(AsyncSession, 'close', close)
    real_timeout = asyncio.timeout
    timer = None

    class ControlledTimeout:
        async def __aenter__(self):
            nonlocal timer
            timer = real_timeout(None)
            await timer.__aenter__()
            return self

        async def __aexit__(self, *args):
            return await timer.__aexit__(*args)

    def timeout(delay):
        current = asyncio.current_task()
        if (delay == 60 and current is not None
                and current.get_name() == f'{sid}-groq_expert-review-save'):
            return ControlledTimeout()
        return real_timeout(delay)

    monkeypatch.setattr(asyncio, 'timeout', timeout)
    task = asyncio.create_task(orch.run(sid))
    try:
        async with real_timeout(30):
            await committed.wait()
            async with orch.sessions() as db:
                batch = (await db.execute(select(ReviewBatch).where(
                    ReviewBatch.session_id == sid,
                    ReviewBatch.reviewer_slot == 'groq_expert'))).scalar_one()
                package = list((await db.scalars(select(PeerReview).where(
                    PeerReview.session_id == sid,
                    PeerReview.reviewer_slot == 'groq_expert'))).all())
            assert batch.status == 'succeeded' and batch.completed_at is not None
            assert len(package) == 3 and all(
                review.status == 'succeeded' and review.score is not None for review in package)
            assert timer is not None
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
    assert target_seen and len(captured['valid']) == 3
    row, experts, result = await snapshot(orch, sid)
    assert row.status == result.status == 'completed'
    assert result.synthesis_status == 'succeeded' and result.final_text == 'corrected code'
    assert all(expert.status == 'succeeded' for expert in experts)
    async with orch.sessions() as db:
        batches = list((await db.scalars(
            select(ReviewBatch).where(ReviewBatch.session_id == sid))).all())
        rows = list((await db.scalars(
            select(PeerReview).where(PeerReview.session_id == sid))).all())
    assert len(batches) == 4 and all(
        batch.status == 'succeeded' and batch.error_code is None for batch in batches)
    assert len(rows) == 12 and all(
        review.status == 'succeeded' and review.score is not None for review in rows)
    reviews = synthesis_reviews(orch)
    pairs = [(item['reviewer'], item['target']) for item in reviews]
    assert len(pairs) == len(set(pairs)) == 12
    assert set(pairs) == expected_review_pairs(orch)
    assert len(orch.ai.calls) == 9


@pytest.mark.asyncio
async def test_uncommitted_review_package_is_not_recovered(council, monkeypatch):
    from sqlalchemy import select
    from app.collective_db import PeerReview, ReviewBatch
    import app.collective_store as store

    orch, sid = council
    orch.ai.mode = 'success'
    orch.s.council_budget = 60
    failed_reviewer = 'cloudflare_expert'
    original = store.save_review_package
    failed = False
    captured = {}

    async def save(sessions, sid, reviewer, valid, invalid, result, settings):
        nonlocal failed
        if reviewer == failed_reviewer and not failed:
            failed = True
            captured['valid'] = list(valid)
            raise OperationalError('test', {}, Exception('injected pre-commit failure'))
        return await original(sessions, sid, reviewer, valid, invalid, result, settings)

    monkeypatch.setattr(store, 'save_review_package', save)
    await orch.run(sid)
    assert failed and len(captured['valid']) == 3
    row, experts, result = await snapshot(orch, sid)
    assert row.status == result.status == 'partial'
    assert result.synthesis_status == 'succeeded' and result.final_text == 'corrected code'
    assert all(expert.status == 'succeeded' for expert in experts)
    async with orch.sessions() as db:
        batches = list((await db.scalars(
            select(ReviewBatch).where(ReviewBatch.session_id == sid))).all())
        rows = list((await db.scalars(
            select(PeerReview).where(PeerReview.session_id == sid))).all())
    failed_batch = next(batch for batch in batches if batch.reviewer_slot == failed_reviewer)
    assert failed_batch.status == 'failed' and failed_batch.error_code == 'storage_error'
    assert sum(batch.status == 'succeeded' for batch in batches) == 3
    assert all(review.status != 'succeeded' for review in rows
               if review.reviewer_slot == failed_reviewer)
    reviewers = [slot.name for slot in orch.s.collective_participants
                 if slot.name != failed_reviewer]
    reviews = synthesis_reviews(orch)
    pairs = [(item['reviewer'], item['target']) for item in reviews]
    assert len(pairs) == len(set(pairs)) == 9
    assert set(pairs) == expected_review_pairs(orch, reviewers)
    assert all(item['reviewer'] != failed_reviewer for item in reviews)
    assert [call[3] for call in orch.ai.calls].count('peer_review') == 4
    assert len(orch.ai.calls) == 9


@pytest.mark.asyncio
async def test_durable_review_recovery_is_idempotent(council):
    from sqlalchemy import select
    from app.collective_db import PeerReview, ReviewBatch
    from app.collective_store import save_review_package
    from app.reviews import ModelIdentity, Review

    orch, sid = council
    valid, result = await save_durable_review_package(orch, sid)
    evidence = []
    assert await orch._recover_persisted_review(sid, 'groq_expert', valid, set(), evidence)
    first = list(evidence)
    assert len(first) == 3
    assert [item.review.target for item in first] == [item.target for item in valid]
    assert all(item.actual_model == ModelIdentity('fixture-reviewer', 'fixture')
               for item in first)
    assert len({(item.review.reviewer, item.review.target) for item in first}) == 3
    assert await orch._recover_persisted_review(sid, 'groq_expert', valid, set(), evidence)
    assert evidence == first
    assert len(evidence) == 3

    async with orch.sessions() as db:
        batch = (await db.execute(select(ReviewBatch).where(
            ReviewBatch.session_id == sid,
            ReviewBatch.reviewer_slot == 'groq_expert'))).scalar_one()
        rows = list((await db.scalars(select(PeerReview).where(
            PeerReview.session_id == sid,
            PeerReview.reviewer_slot == 'groq_expert'))).all())
        before = (batch.status, batch.completed_at, batch.canonical_model_id,
                  [(row.target_slot, row.score, row.status, row.correctness, row.rationale)
                   for row in sorted(rows, key=lambda row: row.target_slot)])

    replacement = [Review(reviewer='groq_expert', target=item.target, correctness=1,
                          reasoning=1, completeness=1, instruction_adherence=1,
                          rationale='replacement') for item in valid]
    assert not await save_review_package(orch.sessions, sid, 'groq_expert', replacement,
                                         set(), result, orch.s)
    durable_again = []
    assert await orch._recover_persisted_review(
        sid, 'groq_expert', replacement, set(), durable_again)
    assert durable_again == first
    assert await orch._recover_persisted_review(
        sid, 'groq_expert', replacement, set(), evidence)
    assert evidence == first

    async with orch.sessions() as db:
        batch = (await db.execute(select(ReviewBatch).where(
            ReviewBatch.session_id == sid,
            ReviewBatch.reviewer_slot == 'groq_expert'))).scalar_one()
        rows = list((await db.scalars(select(PeerReview).where(
            PeerReview.session_id == sid,
            PeerReview.reviewer_slot == 'groq_expert'))).all())
        after = (batch.status, batch.completed_at, batch.canonical_model_id,
                 [(row.target_slot, row.score, row.status, row.correctness, row.rationale)
                  for row in sorted(rows, key=lambda row: row.target_slot)])
    assert after == before
    assert orch.ai.calls == []


@pytest.mark.asyncio
async def test_durable_review_verification_error_is_not_confirmed(council, monkeypatch):
    from sqlalchemy import select
    from app.collective_db import PeerReview

    orch, sid = council
    valid, _ = await save_durable_review_package(orch, sid)
    original_sessions = orch.sessions
    evidence = []

    def unavailable():
        raise OperationalError('test', {}, Exception('verification unavailable'))

    monkeypatch.setattr(orch, 'sessions', unavailable)
    assert not await orch._recover_persisted_review(
        sid, 'groq_expert', valid, set(), evidence)
    assert evidence == []
    async with original_sessions() as db:
        rows = list((await db.scalars(select(PeerReview).where(
            PeerReview.session_id == sid,
            PeerReview.reviewer_slot == 'groq_expert'))).all())
    assert len(rows) == 3 and all(row.status == 'succeeded' for row in rows)


@pytest.mark.asyncio
async def test_mixed_review_package_recovered_after_close_error(council, monkeypatch):
    from sqlalchemy import select
    from app.collective_db import PeerReview, ReviewBatch

    orch, sid = council
    orch.ai.mode = 'success'
    orch.s.council_budget = 60
    limit_review_response(monkeypatch, orch, 'groq', 2)
    marker, captured = instrument_review_save(monkeypatch, 'groq_expert')
    original_close = AsyncSession.close
    injected = False

    async def close(db):
        nonlocal injected
        if not injected and marker.get():
            injected = True
            await original_close(db)
            raise RuntimeError('injected mixed review close failure')
        await original_close(db)

    monkeypatch.setattr(AsyncSession, 'close', close)
    await orch.run(sid)
    assert injected and len(captured['valid']) == 2 and len(captured['invalid']) == 1
    invalid_target = next(iter(captured['invalid']))
    row, experts, result = await snapshot(orch, sid)
    assert row.status == result.status == 'partial'
    assert result.synthesis_status == 'succeeded' and result.final_text == 'corrected code'
    assert all(expert.status == 'succeeded' for expert in experts)
    async with orch.sessions() as db:
        batches = list((await db.scalars(
            select(ReviewBatch).where(ReviewBatch.session_id == sid))).all())
        reviews = list((await db.scalars(
            select(PeerReview).where(PeerReview.session_id == sid))).all())
    batch = next(item for item in batches if item.reviewer_slot == 'groq_expert')
    assert batch.status == 'invalid' and batch.error_code == 'invalid_response'
    assert batch.completed_at is not None
    assert sum(item.status == 'succeeded' for item in batches) == 3
    package = {item.target_slot: item for item in reviews
               if item.reviewer_slot == 'groq_expert'}
    assert set(package) == {item.target for item in captured['valid']} | {invalid_target}
    for item in captured['valid']:
        persisted = package[item.target]
        assert persisted.status in {'succeeded', 'invalid'}
        assert persisted.score is not None
        assert not (persisted.status == 'invalid'
                    and persisted.rationale == 'invalid_response')
    invalid_row = package[invalid_target]
    assert (invalid_row.status, invalid_row.rationale, invalid_row.score) == (
        'invalid', 'invalid_response', None)
    assert sum(item.status == 'succeeded' for item in reviews) == 11
    prompt_reviews = synthesis_reviews(orch)
    pairs = [(item['reviewer'], item['target']) for item in prompt_reviews]
    assert len(pairs) == len(set(pairs)) == 11
    assert set(pairs) == expected_review_pairs(orch) - {('groq_expert', invalid_target)}
    assert [call[3] for call in orch.ai.calls].count('peer_review') == 4
    assert len(orch.ai.calls) == 9


@pytest.mark.asyncio
async def test_fully_invalid_review_package_recovered_after_close_error(council, monkeypatch):
    from sqlalchemy import select
    from app.collective_db import PeerReview, ReviewBatch

    orch, sid = council
    orch.ai.mode = 'success'
    orch.s.council_budget = 60
    limit_review_response(monkeypatch, orch, 'groq', 0)
    marker, captured = instrument_review_save(monkeypatch, 'groq_expert')
    recovery_results = []
    original_recover = orch._recover_persisted_review

    async def recover(*args, **kwargs):
        result = await original_recover(*args, **kwargs)
        recovery_results.append(result)
        return result

    monkeypatch.setattr(orch, '_recover_persisted_review', recover)
    original_close = AsyncSession.close
    injected = False

    async def close(db):
        nonlocal injected
        if not injected and marker.get():
            injected = True
            await original_close(db)
            raise RuntimeError('injected fully invalid review close failure')
        await original_close(db)

    monkeypatch.setattr(AsyncSession, 'close', close)
    await orch.run(sid)
    assert injected and captured['valid'] == [] and len(captured['invalid']) == 3
    assert recovery_results == [True]
    row, experts, result = await snapshot(orch, sid)
    assert row.status == result.status == 'partial'
    assert result.synthesis_status == 'succeeded' and result.final_text == 'corrected code'
    assert all(expert.status == 'succeeded' for expert in experts)
    async with orch.sessions() as db:
        batches = list((await db.scalars(
            select(ReviewBatch).where(ReviewBatch.session_id == sid))).all())
        reviews = list((await db.scalars(
            select(PeerReview).where(PeerReview.session_id == sid))).all())
    batch = next(item for item in batches if item.reviewer_slot == 'groq_expert')
    assert batch.status == 'invalid' and batch.error_code == 'invalid_response'
    assert batch.completed_at is not None
    assert sum(item.status == 'succeeded' for item in batches) == 3
    package = [item for item in reviews if item.reviewer_slot == 'groq_expert']
    assert len(package) == 3
    assert all(item.status == 'invalid' and item.rationale == 'invalid_response'
               and item.score is None for item in package)
    assert sum(item.status == 'succeeded' for item in reviews) == 9
    prompt_reviews = synthesis_reviews(orch)
    pairs = [(item['reviewer'], item['target']) for item in prompt_reviews]
    assert len(pairs) == len(set(pairs)) == 9
    assert set(pairs) == expected_review_pairs(
        orch, [slot.name for slot in orch.s.collective_participants
               if slot.name != 'groq_expert'])
    assert all(item['reviewer'] != 'groq_expert' for item in prompt_reviews)
    assert len(orch.ai.calls) == 9


@pytest.mark.asyncio
async def test_incomplete_or_corrupt_review_package_is_not_confirmed(council):
    from sqlalchemy import select
    from app.collective_db import PeerReview, ReviewBatch

    orch, sid = council
    mixed_invalid = {'participant_d'}
    full_invalid = {'groq_expert', 'zai_expert', 'participant_d'}
    mixed_valid, _ = await save_durable_review_package(
        orch, sid, 'groq_expert', invalid_targets=mixed_invalid,
        canonical_id='fixture-groq')
    full_valid, _ = await save_durable_review_package(
        orch, sid, 'cloudflare_expert', invalid_targets=full_invalid,
        canonical_id='fixture-cloudflare')
    assert full_valid == []

    async def recover(reviewer, valid, invalid):
        evidence = []
        confirmed = await orch._recover_persisted_review(
            sid, reviewer, valid, invalid, evidence)
        return confirmed, evidence

    confirmed, evidence = await recover('groq_expert', mixed_valid, mixed_invalid)
    assert confirmed
    assert [item.review.target for item in evidence] == [item.target for item in mixed_valid]
    confirmed, evidence = await recover('cloudflare_expert', [], full_invalid)
    assert confirmed and evidence == []

    async with orch.sessions() as db:
        valid_row = await get_child(db, PeerReview, sid, 'groq_expert',
                                    mixed_valid[0].target)
        valid_original = (valid_row.status, valid_row.score, valid_row.rationale)
        invalid_target = next(iter(mixed_invalid))
        invalid_row = await get_child(db, PeerReview, sid, 'groq_expert',
                                      invalid_target)
        invalid_original = (invalid_row.status, invalid_row.correctness,
                            invalid_row.reasoning, invalid_row.completeness,
                            invalid_row.instruction_adherence, invalid_row.score,
                            invalid_row.rationale)
        batch = await get_child(db, ReviewBatch, sid, 'groq_expert')
        batch_original = (batch.status, batch.completed_at)
    assert valid_original[0] == 'succeeded'
    assert invalid_original == (
        'invalid', None, None, None, None, None, 'invalid_response')
    assert batch_original[0] == 'invalid' and batch_original[1] is not None

    async def set_review(reviewer, target, **values):
        async with orch.sessions() as db:
            row = await get_child(db, PeerReview, sid, reviewer, target)
            for name, value in values.items():
                setattr(row, name, value)
            await db.commit()

    async def set_batch(reviewer, **values):
        async with orch.sessions() as db:
            row = await get_child(db, ReviewBatch, sid, reviewer)
            for name, value in values.items():
                setattr(row, name, value)
            await db.commit()

    async def assert_rejected(reviewer, valid, invalid):
        confirmed, evidence = await recover(reviewer, valid, invalid)
        assert not confirmed
        assert evidence == []

    await set_review('groq_expert', mixed_valid[0].target, status='pending')
    await assert_rejected('groq_expert', mixed_valid, mixed_invalid)
    await set_review('groq_expert', mixed_valid[0].target,
                     status=valid_original[0])

    await set_review('groq_expert', mixed_valid[0].target, status='invalid',
                     score=None, rationale='corrupt_rejection')
    await assert_rejected('groq_expert', mixed_valid, mixed_invalid)
    await set_review('groq_expert', mixed_valid[0].target,
                     status=valid_original[0], score=valid_original[1],
                     rationale=valid_original[2])

    await set_review('groq_expert', invalid_target, status='succeeded',
                     correctness=80, reasoning=80, completeness=80,
                     instruction_adherence=80, score=80.0, rationale='evidence')
    await assert_rejected('groq_expert', mixed_valid, mixed_invalid)
    await set_review('groq_expert', invalid_target,
                     status=invalid_original[0], correctness=invalid_original[1],
                     reasoning=invalid_original[2], completeness=invalid_original[3],
                     instruction_adherence=invalid_original[4],
                     score=invalid_original[5], rationale=invalid_original[6])

    await set_review('groq_expert', invalid_target, score=80.0)
    await assert_rejected('groq_expert', mixed_valid, mixed_invalid)
    await set_review('groq_expert', invalid_target, score=None)

    await set_batch('groq_expert', status='succeeded')
    await assert_rejected('groq_expert', mixed_valid, mixed_invalid)
    await set_batch('groq_expert', status=batch_original[0])

    await set_batch('groq_expert', completed_at=None)
    await assert_rejected('groq_expert', mixed_valid, mixed_invalid)
    await set_batch('groq_expert', completed_at=batch_original[1])

    await set_batch('cloudflare_expert', status='succeeded')
    await assert_rejected('cloudflare_expert', [], full_invalid)
    await set_batch('cloudflare_expert', status='invalid')

    async with orch.sessions() as db:
        row = await get_child(db, PeerReview, sid, 'groq_expert',
                              mixed_valid[0].target)
        await db.delete(row)
        await db.commit()
    await assert_rejected('groq_expert', mixed_valid, mixed_invalid)

    async with orch.sessions() as db:
        row = await get_child(db, PeerReview, sid, 'cloudflare_expert',
                              next(iter(full_invalid)))
        await db.delete(row)
        await db.commit()
    await assert_rejected('cloudflare_expert', [], full_invalid)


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
