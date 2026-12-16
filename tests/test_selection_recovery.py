"""C3 regressions: persisted evidence only, no provider calls or local .env."""
import json

import pytest
import pytest_asyncio
from sqlalchemy import select

from app.collective_db import CollectiveResult, PeerReview, ReviewBatch
from app.collective_reconcile import reconcile
from app.collective_selection import selection_complete, selection_values
from app.collective_store import initialize, save_review_package, reconcile_reviews
from app.db import CouncilSession, ExpertResponse, init_db, utcnow
from app.main import create_app
from collective_fakes import configured, CollectiveFake
from test_review_package_atomic import item, result


@pytest_asyncio.fixture
async def crash(tmp_path):
    settings = configured(database_url=f'sqlite+aiosqlite:///{tmp_path}/crash.db')
    engine, sessions = await init_db(settings.database_url)
    names = [s.name for s in settings.collective_participants]
    async with sessions() as db:
        db.add(CouncilSession(id='session', question='Q', min_success=2, protocol_version=2,
                             status='running', started_at=utcnow(),
                             config_snapshot=json.dumps({'slots': names})))
        await db.flush()
        await initialize(db, 'session', settings)
        await db.flush()
        for i, name in enumerate(names):
            answer = (await db.scalars(select(ExpertResponse).where(
                ExpertResponse.expert_slot == name))).one()
            answer.status, answer.text = 'succeeded', 'saved answer ' + name
            answer.canonical_model_id = f'model-{i}'
            answer.identity_source, answer.identity_confirmed = 'test', True
            batch = (await db.scalars(select(ReviewBatch).where(
                ReviewBatch.reviewer_slot == name))).one()
            batch.status = 'running'
        await db.commit()
    yield sessions, settings, names
    await engine.dispose()


async def packages(crash, leaders=4, missing=False, insufficient=False):
    sessions, settings, names = crash
    for i, name in enumerate(names):
        if missing and i == 3:
            continue
        reviews = [item(name, target, 90 if target in names[:leaders] else 60)
                   for target in names if target != name]
        if insufficient:
            reviews = reviews[:1] if i == 0 else []
        await save_review_package(sessions, 'session', name, reviews, set(), result(i), settings)


async def state(sessions):
    async with sessions() as db:
        parent = await db.get(CouncilSession, 'session')
        saved = await db.get(CollectiveResult, 'session')
        return ({c.name: getattr(parent, c.name) for c in parent.__table__.columns},
                {c.name: getattr(saved, c.name) for c in saved.__table__.columns})


async def restart(settings):
    ai = CollectiveFake()
    app = create_app(settings, ai)
    async with app.router.lifespan_context(app):
        assert not ai.calls
    assert not ai.calls
    return ai


@pytest.mark.asyncio
@pytest.mark.parametrize('leaders', [2, 3, 4])
async def test_full_tie_recovers_and_repeated_startup_is_noop(crash, leaders):
    sessions, settings, names = crash
    await packages(crash, leaders)
    before = await state(sessions)
    assert before[1]['selection_reason'] is None  # Intermediate packages never select.
    await restart(settings)
    parent, saved = await state(sessions)
    assert parent['status'] == saved['status'] == 'completed'
    assert saved['selection_reason'] == 'multiple_finalists'
    assert saved['winner_slot'] is None
    assert json.loads(saved['tied_slots']) == names[:leaders]
    assert saved['synthesis_status'] == 'skipped' and saved['final_text'] is None
    assert parent['error_code'] is saved['error_code'] is None
    assert parent['error_message'] is saved['error_message'] is None
    async with sessions() as db:
        assert selection_complete(await db.get(CollectiveResult, 'session'))
    await restart(settings)
    assert await state(sessions) == (parent, saved)


@pytest.mark.asyncio
@pytest.mark.parametrize('unfinished,expected', [('running', 'failed'), ('pending', 'skipped')])
async def test_incomplete_tie_settles_unfinished_children_with_interruption_cause(
        crash, unfinished, expected):
    sessions, settings, names = crash
    await packages(crash, 4, missing=True)
    unfinished_slot = names[-1]
    async with sessions() as db:
        answer = (await db.scalars(select(ExpertResponse).where(
            ExpertResponse.expert_slot == unfinished_slot))).one()
        answer.status, answer.text = unfinished, None
        answer.finished_at, answer.duration_ms = None, None
        await db.commit()
    await restart(settings)
    parent, saved = await state(sessions)
    assert parent['status'] == saved['status'] == 'partial'
    assert parent['error_code'] == saved['error_code'] == 'process_interrupted'
    assert parent['error_message'] == saved['error_message'] == 'Process stopped before completion'
    assert saved['selection_reason'] == 'multiple_finalists'
    async with sessions() as db:
        answers = {a.expert_slot: a for a in (await db.scalars(select(ExpertResponse))).all()}
        unfinished_answer = answers[unfinished_slot]
        assert unfinished_answer.status == expected
        assert unfinished_answer.error_code == 'process_interrupted'
        assert unfinished_answer.error_message == saved['error_message']
        for name in names[:-1]:
            answer = answers[name]
            assert answer.status == 'succeeded' and answer.text == 'saved answer ' + name
            assert answer.error_code is None and answer.error_message is None
        batch = (await db.scalars(select(ReviewBatch).where(
            ReviewBatch.reviewer_slot == unfinished_slot))).one()
        assert batch.status == 'failed'
        assert batch.error_code == 'process_interrupted'
        assert batch.error_message == saved['error_message']
        unfinished_reviews = list((await db.scalars(select(PeerReview).where(
            PeerReview.reviewer_slot == unfinished_slot))).all())
        assert len(unfinished_reviews) == 3
        assert all(r.status == 'skipped' and r.rationale == 'process_interrupted'
                   for r in unfinished_reviews)
        for name in names[:-1]:
            batch = (await db.scalars(select(ReviewBatch).where(
                ReviewBatch.reviewer_slot == name))).one()
            assert batch.status == 'succeeded'


@pytest.mark.asyncio
@pytest.mark.parametrize('mode,reason,status', [
    ('winner', 'median', 'interrupted'),
    ('incomplete', 'multiple_finalists', 'partial'),
    ('insufficient', 'insufficient_coverage', 'partial'),
])
async def test_other_recovery_outcomes(crash, mode, reason, status):
    sessions, settings, names = crash
    await packages(crash, 1 if mode == 'winner' else 4,
                   missing=mode == 'incomplete', insufficient=mode == 'insufficient')
    await restart(settings)
    parent, saved = await state(sessions)
    assert parent['status'] == saved['status'] == status
    assert parent['error_code'] == saved['error_code'] == 'process_interrupted'
    assert parent['error_message'] == saved['error_message']
    assert parent['error_message']
    assert saved['selection_reason'] == reason
    assert saved['synthesis_status'] == 'skipped' and saved['final_text'] is None
    if mode == 'winner':
        assert saved['winner_slot'] == names[0]
    elif mode == 'incomplete':
        assert saved['winner_slot'] is None
        assert json.loads(saved['tied_slots']) == names
        assert saved['error_code'] == 'process_interrupted'


@pytest.mark.asyncio
@pytest.mark.parametrize('reason', ['median', 'capability_rating', 'multiple_finalists',
                                    'unresolved_capability_tie'])
async def test_existing_selection_is_immutable(crash, reason):
    sessions, settings, names = crash
    await packages(crash, 4)
    async with sessions() as db:
        evaluation = await reconcile(db, 'session', settings)
        saved = await db.get(CollectiveResult, 'session')
        values = selection_values(evaluation)
        values['selection_reason'] = reason
        if reason in {'median', 'capability_rating'}:
            values['winner_slot'] = names[-1]
        for key, value in values.items():
            setattr(saved, key, value)
        assert selection_complete(saved)
        await db.commit()
    before = (await state(sessions))[1]
    settings.capability_ratings = ()
    await restart(settings)
    after = (await state(sessions))[1]
    for key in values:
        assert after[key] == before[key]
    if reason != 'multiple_finalists':
        assert after['status'] == 'interrupted'


@pytest.mark.asyncio
async def test_successful_synthesis_survives_even_conflicting_evaluation(crash):
    sessions, settings, names = crash
    await packages(crash, 1)
    await reconcile_reviews(sessions, 'session', settings)
    async with sessions() as db:
        saved = await db.get(CollectiveResult, 'session')
        assert selection_complete(saved)
        assert saved.winner_slot == names[0] and saved.selection_reason == 'median'
        saved.synthesis_status, saved.final_text = 'succeeded', 'durable synthesis'
        saved.canonical_model_id, saved.identity_source = 'synthesis-model', 'test'
        saved.identity_confirmed = True
        saved.actual_provider, saved.actual_model = 'test-provider', 'test-model'
        await db.commit()
    # Make persisted evidence support a different result on fresh reconciliation.
    async with sessions() as db:
        for review in (await db.scalars(select(PeerReview))).all():
            review.correctness = review.reasoning = review.completeness = 70
            review.instruction_adherence = 70
            review.score = 70
        await db.commit()
    async with sessions() as db:
        conflicting = await reconcile(db, 'session', settings)
        assert conflicting.winner is None and conflicting.reason == 'multiple_finalists'
        await db.rollback()
    before = (await state(sessions))[1]
    ai = await restart(settings)
    parent, saved = await state(sessions)
    assert parent['status'] == saved['status'] == 'interrupted'
    assert parent['error_code'] == saved['error_code'] == 'process_interrupted'
    for key in ('aggregated_scores', 'review_coverage', 'winner_slot', 'selection_reason',
                'tied_slots', 'synthesis_status', 'final_text', 'canonical_model_id',
                'identity_source', 'identity_confirmed', 'actual_provider', 'actual_model'):
        assert saved[key] == before[key]
    assert saved['selection_reason'] == 'median' and saved['winner_slot'] == names[0]
    assert saved['synthesis_status'] == 'succeeded'
    assert not ai.calls
    assert not any(call[3] == 'synthesis' for call in ai.calls)


@pytest.mark.asyncio
async def test_running_synthesis_fails_with_interruption_cause_and_preserves_result(crash):
    sessions, settings, names = crash
    await packages(crash, 1)
    await reconcile_reviews(sessions, 'session', settings)
    async with sessions() as db:
        parent = await db.get(CouncilSession, 'session')
        snapshot = json.loads(parent.config_snapshot)
        snapshot['usage_synthesis'] = {'source': 'provider_response', 'total_tokens': 321}
        parent.config_snapshot = json.dumps(snapshot)
        saved = await db.get(CollectiveResult, 'session')
        assert selection_complete(saved) and saved.winner_slot == names[0]
        saved.synthesis_status = 'running'
        saved.started_at = utcnow()
        saved.final_text = 'saved synthesis text'
        saved.canonical_model_id, saved.identity_source = 'synthesis-model', 'test'
        saved.identity_confirmed = True
        saved.actual_provider, saved.actual_model = 'test-provider', 'test-model'
        await db.commit()
    before_parent, before_saved = await state(sessions)
    ai = await restart(settings)
    parent, saved = await state(sessions)
    assert parent['status'] == saved['status'] == 'interrupted'
    assert saved['synthesis_status'] == 'failed'
    assert parent['error_code'] == saved['error_code'] == 'process_interrupted'
    assert parent['error_message'] == saved['error_message'] == 'Process stopped before completion'
    for key in ('aggregated_scores', 'review_coverage', 'winner_slot', 'selection_reason',
                'tied_slots', 'final_text', 'started_at', 'canonical_model_id',
                'identity_source', 'identity_confirmed', 'actual_provider', 'actual_model'):
        assert saved[key] == before_saved[key]
    assert saved['final_text'] == 'saved synthesis text'
    assert parent['config_snapshot'] == before_parent['config_snapshot']
    assert json.loads(parent['config_snapshot'])['usage_synthesis'] == {
        'source': 'provider_response', 'total_tokens': 321}
    assert not ai.calls
    assert not any(call[3] == 'synthesis' for call in ai.calls)


@pytest.mark.asyncio
async def test_mismatched_snapshot_is_not_completed(crash):
    sessions, settings, names = crash
    await packages(crash)
    async with sessions() as db:
        parent = await db.get(CouncilSession, 'session')
        parent.config_snapshot = json.dumps({'slots': names[:3] + ['other']})
        await db.commit()
    await restart(settings)
    parent, saved = await state(sessions)
    assert parent['status'] == saved['status'] == 'interrupted'
    assert parent['error_code'] == 'participant_mismatch'
    assert saved['selection_reason'] is None


@pytest.mark.asyncio
async def test_reconcile_idempotent_and_final_selection_atomic(crash, monkeypatch):
    sessions, settings, _ = crash
    await packages(crash)
    async with sessions() as db:
        first = await reconcile(db, 'session', settings)
        await db.flush()
        assert await reconcile(db, 'session', settings) == first
        await db.commit()
    import app.collective_selection as selection
    original = selection.persist_selection
    async def fail(db, sid, evaluation):
        await original(db, sid, evaluation)
        await db.flush()
        raise RuntimeError('before commit')
    monkeypatch.setattr(selection, 'persist_selection', fail)
    before = await state(sessions)
    with pytest.raises(RuntimeError, match='before commit'):
        await reconcile_reviews(sessions, 'session', settings)
    assert await state(sessions) == before
    with pytest.raises(RuntimeError, match='before commit'):
        await restart(settings)
    assert await state(sessions) == before
    async with sessions() as db:
        assert all(b.status == 'succeeded' for b in (await db.scalars(select(ReviewBatch))).all())


@pytest.mark.asyncio
async def test_failure_after_recovery_flush_rolls_back_children_and_timestamps(crash, monkeypatch):
    sessions, settings, _ = crash
    await packages(crash, missing=True)
    import app.collective_selection as selection
    original = selection.recover_session
    async def fail(db, sid, settings):
        await original(db, sid, settings)
        await db.flush()
        raise RuntimeError('recovery before commit')
    monkeypatch.setattr(selection, 'recover_session', fail)
    before = await state(sessions)
    async def children():
        async with sessions() as db:
            return [(b.reviewer_slot, b.status, b.completed_at) for b in
                    (await db.scalars(select(ReviewBatch).order_by(ReviewBatch.id))).all()], [
                    (p.reviewer_slot, p.target_slot, p.status, p.rationale) for p in
                    (await db.scalars(select(PeerReview).order_by(PeerReview.id))).all()]
    before_children = await children()
    with pytest.raises(RuntimeError, match='recovery before commit'):
        await restart(settings)
    assert await state(sessions) == before
    assert await children() == before_children


@pytest.mark.asyncio
async def test_partially_saved_conflicting_choice_is_not_overwritten(crash):
    sessions, settings, names = crash
    await packages(crash)
    async with sessions() as db:
        saved = await db.get(CollectiveResult, 'session')
        saved.winner_slot, saved.selection_reason = names[0], 'capability_rating'
        await db.commit()
    await reconcile_reviews(sessions, 'session', settings)
    await restart(settings)
    _, saved = await state(sessions)
    assert saved['winner_slot'] == names[0]
    assert saved['selection_reason'] == 'capability_rating'
    assert saved['status'] == 'interrupted'


@pytest.mark.asyncio
async def test_malformed_selection_does_not_crash_recovery(crash):
    sessions, settings, _ = crash
    await packages(crash)
    async with sessions() as db:
        saved = await db.get(CollectiveResult, 'session')
        saved.aggregated_scores = json.dumps([dict(slot=[], score=90, coverage=3,
                                                   expected=3, disqualified=False)])
        saved.review_coverage, saved.tied_slots = '{}', '[]'
        saved.selection_reason = 'multiple_finalists'
        assert not selection_complete(saved)
        await db.commit()
    await restart(settings)
    assert (await state(sessions))[0]['status'] == 'interrupted'


@pytest.mark.asyncio
@pytest.mark.parametrize('protocol', [1, 2])
async def test_terminal_history_is_untouched(crash, protocol):
    sessions, settings, _ = crash
    async with sessions() as db:
        parent = await db.get(CouncilSession, 'session')
        parent.protocol_version, parent.status, parent.finished_at = protocol, 'completed', utcnow()
        saved = await db.get(CollectiveResult, 'session')
        saved.status, saved.completed_at = 'completed', utcnow()
        await db.commit()
    before = await state(sessions)
    await restart(settings)
    assert await state(sessions) == before
