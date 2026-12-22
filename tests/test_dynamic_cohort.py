"""Dynamic admission and persisted cohort regression tests; never live providers."""
import asyncio
import json

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select

from app.ai import AIError
from app.cohort import admit, load
from app.collective_ai import CollectiveAI
from app.collective_db import CollectiveResult, PeerReview, ReviewBatch
from app.collective_selection import recover_session
from app.collective_store import initialize
from app.db import CouncilSession, ExpertResponse, init_db
from app.main import create_app
from app.peer_review import REVIEW_SYSTEM, SYNTHESIS_SYSTEM
from app.reviews import expected_pairs
from collective_fakes import configured, CollectiveFake
from test_collective_flow import finish
from test_budget_councils import capture_dispatch, assert_balanced


def test_recovery_equivalence_preserves_directed_pairs():
    from app.collective_selection import equivalent
    def coverage(missing, rejected=()):
        return json.dumps(dict(missing=missing, rejected=rejected))
    assert equivalent(coverage([['a', 'b'], ['b', 'c']]),
                      coverage([['b', 'c'], ['a', 'b']]))
    assert not equivalent(coverage([['a', 'b']]), coverage([['b', 'a']]))
    assert not equivalent(coverage([], [['a', 'b', 'unknown_identity']]),
                          coverage([], [['b', 'a', 'unknown_identity']]))


def settings_for(n, **kwargs):
    settings = configured(**kwargs)
    excluded = {r for s in settings.collective_participants[n:] for r in s.routes}
    settings.model_route_capabilities = tuple(
        c for c in settings.model_route_capabilities
        if not any((c.provider, c.model) == (r.provider, r.model) for r in excluded))
    return settings


@pytest.mark.parametrize('n', [3, 4])
def test_snapshot_roundtrip_and_immutability(n):
    settings = settings_for(n)
    cohort = admit(settings)
    restored = load({'cohort': cohort.model_dump(mode='json')})
    assert restored == cohort
    assert len(cohort.slots) == n
    assert len(expected_pairs(cohort.slots)) == n * (n - 1)
    assert len({a.canonical_id for a in cohort.assignments}) == n
    with pytest.raises(Exception):
        cohort.total_slots = 8
    settings.model_route_capabilities = ()
    assert len(cohort.slots) == n
    assert len(cohort.assignments) == n


@pytest.mark.asyncio
@pytest.mark.parametrize('n', [3, 4])
@pytest.mark.parametrize('mode', ['winner', 'tie', 'missing', 'invalid', 'synthesis_error', 'generation_error'])
async def test_dynamic_complete_flow(tmp_path, monkeypatch, n, mode):
    settings = settings_for(n, database_url=f'sqlite+aiosqlite:///{tmp_path}/flow.db')
    ai = CollectiveFake()
    original = ai.generate
    slots = admit(settings).slots
    synthesis = []

    async def generate(routes, settings, system, prompt, output):
        if (mode == 'generation_error' and system not in {SYNTHESIS_SYSTEM, REVIEW_SYSTEM}
                and routes[0] in slots[-1].routes):
            raise AIError('timeout', 'fake active participant failure', dispatched=False)
        if system == SYNTHESIS_SYSTEM:
            synthesis.append(json.loads(prompt))
            if mode == 'synthesis_error':
                raise AIError('timeout', 'fake synthesis failure', dispatched=False)
        if system == REVIEW_SYSTEM and mode == 'missing' and routes[0] in slots[-1].routes:
            raise AIError('timeout', 'fake review failure', dispatched=False)
        result = await original(routes, settings, system, prompt, output)
        if system == REVIEW_SYSTEM:
            items = json.loads(result.text)
            if mode == 'tie':
                for item in items:
                    for key in ('correctness', 'reasoning', 'completeness', 'instruction_adherence'):
                        item[key] = 80
            if mode == 'invalid' and routes[0] in slots[-1].routes:
                items[0]['correctness'] = 'bad'
            result.text = json.dumps(items)
        return result

    monkeypatch.setattr(ai, 'generate', generate)
    dispatchers = capture_dispatch(monkeypatch)
    app = create_app(settings, ai)
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url='http://127.0.0.1:8000') as client:
            readiness = (await client.get('/api/readiness')).json()
            assert readiness['ready']
            assert readiness['cohort']['reduced_diversity'] == (n == 3)
            sid, data = await finish(client)
            assert data['status'] == ('partial' if mode in {'missing', 'invalid', 'synthesis_error', 'generation_error'} else 'completed')
            assert len(data['experts']) == len(data['review_batches']) == n
            assert len(data['peer_reviews']) == n * (n - 1)
            assert all(r['reviewer_slot'] != r['target_slot'] for r in data['peer_reviews'])
            assert len({(r['reviewer_slot'], r['target_slot']) for r in data['peer_reviews']}) == n * (n - 1)
            assert len(data['cohort']['excluded']) == 4 - n
            assert data['cohort']['active_count'] == n
            assert bool(data['cohort']['warning']) == (n == 3)
            scores = json.loads(data['collective_result']['aggregated_scores'])
            assert all(c['expected'] == n - 1 for c in scores)
            if mode == 'tie':
                assert data['collective_result']['selection_reason'] == 'multiple_finalists'
                assert len(json.loads(data['collective_result']['tied_slots'])) == n
                assert not synthesis
            if mode == 'winner':
                assert synthesis and set(synthesis[0]['answers']) == set(data['cohort']['active_slots'])
                assert sum(r['status'] == 'succeeded' for r in data['peer_reviews']) == n * (n - 1)
            review_calls = [c for c in ai.calls if c[3] == 'peer_review']
            assert all(len(json.loads(c[2])['answers']) == n - 1 - (mode == 'generation_error')
                       for c in review_calls)
            if mode == 'generation_error':
                assert len(review_calls) == n - 1
                assert sum(r['status'] == 'succeeded' for r in data['peer_reviews']) < n * (n - 1)
            assert sum(c[3] == 'generation' for c in ai.calls) == n - (mode == 'generation_error')
            if mode == 'generation_error':
                assert sum(e['status'] == 'failed' for e in data['experts']) == 1
                assert len(data['cohort']['active_slots']) == n
            assert len(dispatchers) == 1
            assert_balanced(await dispatchers[0].budget.snapshot())
            assert dispatchers[0].sem._value == settings.max_ai_calls
            assert all(e['status'] not in {'pending', 'running'} for e in data['experts'])


@pytest.mark.asyncio
async def test_two_models_rejected_before_budget_or_provider(tmp_path, monkeypatch):
    settings = settings_for(2, database_url=f'sqlite+aiosqlite:///{tmp_path}/reject.db')
    ai = CollectiveFake()
    owners = capture_dispatch(monkeypatch)
    app = create_app(settings, ai)
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url='http://127.0.0.1:8000') as client:
            assert not (await client.get('/api/readiness')).json()['ready']
            assert (await client.post('/api/council', json={'question': 'Q'})).status_code == 503
            async with app.state.sessions() as db:
                assert not (await db.scalars(select(CouncilSession))).all()
    assert not owners and not ai.calls


@pytest.mark.asyncio
@pytest.mark.parametrize('n', [3, 4])
async def test_recovery_uses_admission_snapshot_after_config_and_evidence_change(tmp_path, monkeypatch, n):
    settings = settings_for(n)
    cohort = admit(settings)
    engine, sessions = await init_db(f'sqlite+aiosqlite:///{tmp_path}/recovery.db')
    try:
        async with sessions() as db:
            db.add(CouncilSession(id='cohort', question='Q', protocol_version=2,
                min_success=2, status='running', config_snapshot=json.dumps(dict(
                    slots=[s.name for s in cohort.slots], cohort=cohort.model_dump(mode='json')))))
            await db.flush()
            await initialize(db, 'cohort', settings)
            await db.commit()
        settings.model_route_capabilities = ()
        settings.model_identity_catalog = ()
        monkeypatch.setattr(type(settings), 'collective_participants', property(lambda self: ()))
        async with sessions() as db:
            async with db.begin():
                await recover_session(db, 'cohort', settings)
            parent = await db.get(CouncilSession, 'cohort')
            finished = parent.finished_at
            assert parent.error_code != 'participant_mismatch'
            assert load(parent.config_snapshot) == cohort
            assert len((await db.scalars(select(ExpertResponse))).all()) == n
            assert len((await db.scalars(select(PeerReview))).all()) == n * (n - 1)
            assert len((await db.scalars(select(ReviewBatch))).all()) == n
            result = await db.get(CollectiveResult, 'cohort')
            assert all(c['expected'] == n - 1 for c in json.loads(result.aggregated_scores))
            await db.rollback()
            async with db.begin():
                await recover_session(db, 'cohort', settings)
            assert (await db.get(CouncilSession, 'cohort')).finished_at == finished
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_snapshot_dispatch_cannot_add_excluded_participant():
    settings = settings_for(3)
    cohort = admit(settings)
    ai = CollectiveFake()
    owner = CollectiveAI(settings, ai, asyncio.Semaphore(4), cohort=cohort)
    excluded = settings.collective_participants[-1]
    with pytest.raises(AIError):
        await owner.generate(excluded.routes, 'generation', 'S', 'Q', 100, participant=excluded.name)
    assert not ai.calls
    state = await owner.budget.snapshot()
    assert not any(state['spent'].values())


@pytest.mark.asyncio
@pytest.mark.parametrize('n', [3, 4])
@pytest.mark.parametrize('stage', ['generation', 'peer_review'])
@pytest.mark.parametrize('confirmed', [False, True])
async def test_response_identity_must_match_admission(n, stage, confirmed):
    settings = settings_for(n)
    cohort = admit(settings)
    ai = CollectiveFake()
    original = ai.generate
    received = []

    async def wrong_identity(*args):
        result = await original(*args)
        result.canonical_model_id = 'different-confirmed-model'
        result.identity_confirmed = confirmed
        return result

    async def callback(result):
        received.append(result)

    ai.generate = wrong_identity
    owner = CollectiveAI(settings, ai, asyncio.Semaphore(1), cohort=cohort)
    slot = cohort.slots[0]
    system = REVIEW_SYSTEM if stage == 'peer_review' else 'S'
    prompt = json.dumps({'answers': []}) if stage == 'peer_review' else 'Q'
    with pytest.raises(AIError) as caught:
        await owner.generate(slot.routes, stage, system, prompt, 100,
                             participant=slot.name, on_received=callback)
    assert caught.value.code == 'participant_identity_mismatch'
    assert not received
    assert_balanced(await owner.budget.snapshot())
    assert owner.sem._value == 1
    assert (await owner.budget.snapshot())['spent'][stage] > 0


@pytest.mark.asyncio
@pytest.mark.parametrize('n', [3, 4])
@pytest.mark.parametrize('after_dispatch', [False, True])
async def test_cohort_cancellation_balances_budget(n, after_dispatch):
    settings = settings_for(n)
    cohort = admit(settings)
    ai = CollectiveFake()
    entered = asyncio.Event()

    async def blocked(*args):
        entered.set()
        await asyncio.Event().wait()

    ai.generate = blocked
    semaphore = asyncio.Semaphore(1 if after_dispatch else 0)
    owner = CollectiveAI(settings, ai, semaphore, cohort=cohort)
    preflight = asyncio.Event()
    original = owner._preflight_routes

    def observed(*args):
        result = original(*args)
        preflight.set()
        return result

    owner._preflight_routes = observed
    slot = cohort.slots[0]
    task = asyncio.create_task(owner.generate(slot.routes, 'generation', 'S', 'Q', 100,
                                             participant=slot.name))
    await asyncio.wait_for(entered.wait() if after_dispatch else preflight.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    state = await owner.budget.snapshot()
    assert_balanced(state)
    assert bool(state['spent']['generation']) == after_dispatch
    assert semaphore._value == (1 if after_dispatch else 0)


@pytest.mark.asyncio
@pytest.mark.parametrize('n', [3, 4])
@pytest.mark.parametrize('stage', ['generation', 'peer_review'])
async def test_recovery_rejects_saved_identity_outside_cohort(tmp_path, n, stage):
    from app.collective_reconcile import reconcile
    from app.collective_store import save_review_package, update
    from app.ai import AIResult
    from app.reviews import Review

    settings = settings_for(n)
    cohort = admit(settings)
    engine, sessions = await init_db(f'sqlite+aiosqlite:///{tmp_path}/identity.db')
    try:
        async with sessions() as db:
            db.add(CouncilSession(id='saved', question='Q', protocol_version=2,
                min_success=2, status='running', config_snapshot=json.dumps(dict(
                    slots=[s.name for s in cohort.slots], cohort=cohort.model_dump(mode='json')))))
            await db.flush()
            await initialize(db, 'saved', settings)
            await db.commit()
        for p in cohort.participants:
            await update(sessions, ExpertResponse, 'saved', p.slot.name,
                         status='succeeded', text='answer', canonical_model_id=p.canonical_id,
                         identity_source='saved evidence', identity_confirmed=True)
        for p in cohort.participants:
            await update(sessions, ReviewBatch, 'saved', p.slot.name, status='running')
            reviews = [Review(reviewer=p.slot.name, target=q.slot.name,
                correctness=80, reasoning=80, completeness=80, instruction_adherence=80,
                rationale='evidence') for q in cohort.participants if q != p]
            result = AIResult('[]', p.slot.provider, p.slot.model,
                canonical_model_id=p.canonical_id, identity_source='saved evidence', identity_confirmed=True)
            await save_review_package(sessions, 'saved', p.slot.name, reviews, set(), result, settings)
        settings.model_identity_catalog = ()
        settings.model_route_capabilities = ()
        async with sessions() as db:
            model = ExpertResponse if stage == 'generation' else ReviewBatch
            rows = (await db.scalars(select(model))).all()
            for row in rows:
                row.canonical_model_id = 'same-unadmitted-model'
            await db.commit()
            evaluation = await reconcile(db, 'saved', settings)
            assert evaluation.status != 'completed'
            assert len(evaluation.missing_pairs) == n * (n - 1)
            await db.rollback()
            await recover_session(db, 'saved', settings)
            await db.commit()
            assert (await db.get(CouncilSession, 'saved')).status != 'completed'
            assert len((await db.scalars(select(PeerReview))).all()) == n * (n - 1)
    finally:
        await engine.dispose()
