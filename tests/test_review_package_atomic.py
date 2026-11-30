import asyncio

import pytest
import pytest_asyncio
from sqlalchemy import select

from app.ai import AIResult
from app.collective_db import PeerReview, ReviewBatch
from app.collective_store import initialize, save_review, save_review_package, reconcile_reviews
from app.db import CouncilSession, ExpertResponse, init_db, utcnow
from app.reviews import Review
from collective_fakes import configured


@pytest_asyncio.fixture
async def store(tmp_path):
    settings = configured(database_url=f'sqlite+aiosqlite:///{tmp_path}/reviews.db')
    engine, sessions = await init_db(settings.database_url)
    names = [s.name for s in settings.collective_participants]
    async with sessions() as db:
        db.add(CouncilSession(id='session', question='Q', min_success=2, protocol_version=2))
        await db.flush()
        await initialize(db, 'session', settings)
        await db.flush()
        for i, name in enumerate(names):
            answer = (await db.scalars(select(ExpertResponse).where(ExpertResponse.expert_slot == name))).one()
            answer.status, answer.canonical_model_id = 'succeeded', f'model-{i}'
            answer.identity_source, answer.identity_confirmed = 'test', True
            batch = (await db.scalars(select(ReviewBatch).where(ReviewBatch.reviewer_slot == name))).one()
            batch.status = 'running'
        await db.commit()
    yield sessions, settings, names
    await engine.dispose()


def item(reviewer, target, score=80):
    return Review(reviewer=reviewer, target=target, correctness=score, reasoning=score,
                  completeness=score, instruction_adherence=score, rationale='evidence')


def result(i):
    return AIResult('text', 'provider', 'model', actual_provider='provider', actual_model='model',
                    canonical_model_id=f'model-{i}', identity_source='test', identity_confirmed=True)


async def snapshot(sessions, reviewer):
    async with sessions() as db:
        batch = (await db.scalars(select(ReviewBatch).where(ReviewBatch.reviewer_slot == reviewer))).one()
        rows = list((await db.scalars(select(PeerReview).where(PeerReview.reviewer_slot == reviewer))).all())
        return (batch.status, batch.completed_at, batch.canonical_model_id,
                {r.target_slot: (r.status, r.score, r.rationale) for r in rows})


@pytest.mark.asyncio
async def test_failure_after_flush_rolls_back_entire_package(store, monkeypatch):
    sessions, settings, names = store
    import app.collective_reconcile as reconcile_module
    before = await snapshot(sessions, names[0])
    async def fail(db, sid, settings):
        await db.flush()
        raise RuntimeError('injected failure')
    monkeypatch.setattr(reconcile_module, 'reconcile', fail)
    with pytest.raises(RuntimeError, match='injected'):
        await save_review_package(sessions, 'session', names[0], [item(names[0], names[1])],
                                  {names[2]}, result(0), settings)
    assert await snapshot(sessions, names[0]) == before


@pytest.mark.asyncio
async def test_replay_does_not_overwrite_and_other_batch_is_independent(store):
    sessions, settings, n = store
    assert await save_review_package(sessions, 'session', n[0], [item(n[0], n[1])], {n[2]}, result(0), settings)
    before = await snapshot(sessions, n[0])
    assert before[0] == 'invalid' and before[3][n[1]][0] == 'succeeded'
    assert not await save_review_package(sessions, 'session', n[0], [item(n[0], n[1], 1)], set(), result(3), settings)
    assert await snapshot(sessions, n[0]) == before
    assert await save_review_package(sessions, 'session', n[1], [item(n[1], n[2])], set(), result(1), settings)
    assert await snapshot(sessions, n[0]) == before


@pytest.mark.asyncio
async def test_concurrent_replay_only_one_wins(store):
    sessions, settings, n = store
    async def save(score):
        return await save_review_package(sessions, 'session', n[0], [item(n[0], n[1], score)], set(), result(0), settings)
    outcomes = await asyncio.gather(save(25), save(75))
    assert sorted(outcomes) == [False, True]
    before = await snapshot(sessions, n[0])
    assert before[3][n[1]][1] in (25, 75)
    assert not await save(50)
    assert await snapshot(sessions, n[0]) == before


@pytest.mark.asyncio
async def test_reconcile_excludes_failed_batches_but_includes_invalid(store):
    sessions, settings, n = store
    assert await save_review_package(sessions, 'session', n[0], [item(n[0], n[2])], {n[3]}, result(0), settings)
    assert await save_review_package(sessions, 'session', n[1], [item(n[1], n[2])], set(), result(1), settings)
    async with sessions() as db:
        batch = (await db.scalars(select(ReviewBatch).where(ReviewBatch.reviewer_slot == n[1]))).one()
        batch.status, batch.completed_at = 'failed', utcnow()
        await db.commit()
    evaluation = await reconcile_reviews(sessions, 'session', settings)
    target = next(c for c in evaluation.candidates if c.slot == n[2])
    assert target.coverage == 1
    assert (n[1], n[2]) in evaluation.missing_pairs
    assert (await snapshot(sessions, n[1]))[3][n[2]][0] == 'invalid'
    assert (await snapshot(sessions, n[0]))[3][n[2]][0] == 'succeeded'


@pytest.mark.asyncio
async def test_invalid_review_with_stale_score_is_excluded_from_reconciliation(store):
    sessions, settings, n = store
    assert await save_review_package(
        sessions, 'session', n[0], [item(n[0], n[1], 95)], {n[2]}, result(0), settings)
    async with sessions() as db:
        stale = (await db.scalars(select(PeerReview).where(
            PeerReview.session_id == 'session', PeerReview.reviewer_slot == n[0],
            PeerReview.target_slot == n[2]))).one()
        stale.status = 'invalid'
        stale.rationale = 'invalid_response'
        stale.score = 1
        stale.correctness = stale.reasoning = stale.completeness = stale.instruction_adherence = 1
        await db.commit()
    evaluation = await reconcile_reviews(sessions, 'session', settings)
    candidate = next(c for c in evaluation.candidates if c.slot == n[1])
    assert candidate.coverage == 1
    assert (n[0], n[2]) in evaluation.missing_pairs
    async with sessions() as db:
        rows = list((await db.scalars(select(PeerReview).where(
            PeerReview.session_id == 'session', PeerReview.reviewer_slot == n[0]))).all())
        valid = next(row for row in rows if row.target_slot == n[1])
        invalid = next(row for row in rows if row.target_slot == n[2])
        assert valid.status == 'succeeded' and valid.score == 95
        assert invalid.status == 'invalid' and invalid.score == 1


@pytest.mark.asyncio
async def test_invalid_package_clears_previously_persisted_score(store):
    sessions, settings, n = store
    await save_review(sessions, 'session', item(n[0], n[2], 70))
    assert (await snapshot(sessions, n[0]))[3][n[2]][1] == 70
    assert await save_review_package(sessions, 'session', n[0], [item(n[0], n[1], 95)],
                                     {n[2]}, result(0), settings)
    evaluation = await reconcile_reviews(sessions, 'session', settings)
    assert (n[0], n[2]) in evaluation.missing_pairs
    assert next(c for c in evaluation.candidates if c.slot == n[1]).coverage == 1
    async with sessions() as db:
        rows = list((await db.scalars(select(PeerReview).where(
            PeerReview.session_id == 'session', PeerReview.reviewer_slot == n[0]))).all())
        invalid = next(row for row in rows if row.target_slot == n[2])
        assert (invalid.status, invalid.rationale, invalid.score) == ('invalid', 'invalid_response', None)
        assert all(getattr(invalid, name) is None for name in (
            'correctness', 'reasoning', 'completeness', 'instruction_adherence', 'errors', 'recommendations'))
