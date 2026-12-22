import asyncio
import json
import pytest
import pytest_asyncio
from sqlalchemy import select, func
from httpx import ASGITransport, AsyncClient
from app.main import create_app
from app.db import CouncilSession, ExpertResponse, JudgeResponse
from app.collective_db import CollectiveResult, PeerReview, ReviewBatch
from app.orchestrator import Orchestrator
from app.collective_store import initialize
from collective_fakes import configured, CollectiveFake


@pytest_asyncio.fixture
async def flow(tmp_path):
    settings=configured(database_url=f'sqlite+aiosqlite:///{tmp_path}/flow.db')
    ai=CollectiveFake()
    app=create_app(settings,ai)
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app),base_url='http://127.0.0.1:8000') as client:
            yield app,client,ai


async def finish(client):
    accepted=await client.post('/api/council',json={'question':'Q'})
    assert accepted.status_code==202
    sid=accepted.json()['session_id']
    for _ in range(200):
        data=(await client.get('/api/council/'+sid)).json()
        if data['status'] in {'completed','partial','failed','interrupted'}:return sid,data
        await asyncio.sleep(.01)
    raise AssertionError('not terminal')


@pytest.mark.asyncio
async def test_full_cycle(flow):
    app,c,ai=flow
    sid,data=await finish(c)
    assert data['status']=='completed', data
    assert data['protocol_version']==2 and data['judge'] is None
    assert len(data['experts'])==4
    assert all(e['identity_confirmed'] and e['canonical_model_id'] for e in data['experts'])
    assert len([k for k in data['config_snapshot'] if k.startswith('usage_')])==4
    assert len(data['peer_reviews'])==12
    assert all(r['status']=='succeeded' for r in data['peer_reviews'])
    assert len({(r['reviewer_slot'],r['target_slot']) for r in data['peer_reviews']})==12
    result=data['collective_result']
    assert result['winner_slot']=='groq_expert'
    assert result['selection_reason']=='median'
    assert result['status']=='completed'
    assert result['synthesis_status']=='succeeded' and result['final_text']=='corrected code'
    assert [call[3] for call in ai.calls].count('generation')==4
    assert [call[3] for call in ai.calls].count('peer_review')==4
    assert len(ai.calls)==9
    async with app.state.sessions() as db:
        assert await db.scalar(select(func.count()).select_from(JudgeResponse))==0
    assert ai.active==0
    assert not [t for t in asyncio.all_tasks() if t.get_name().startswith(sid) and not t.done()]
    generations=[x for x in ai.calls if x[3]=='generation']
    assert all(x[2]=='Q' for x in generations)
    reviews=[x for x in ai.calls if x[3]=='peer_review']
    refs=[]
    for call in reviews:
        package=json.loads(call[2]);refs.extend(a['target'] for a in package['answers'])
        assert len(package['answers'])==3
        assert all(set(a)=={'target','text'} for a in package['answers'])
        assert not any(a['text']=='saved-'+call[0] for a in package['answers'])
        assert all(name not in call[2] for name in ('expert_slot','actual_provider','canonical_model_id'))
    assert len(set(refs))==12


@pytest.mark.asyncio
@pytest.mark.parametrize('mode,expected',[('all_fail','failed'),('judge_error','partial'),('success','completed')])
async def test_statuses(flow,mode,expected):
    app,c,ai=flow;ai.mode=mode
    _,data=await finish(c)
    assert data['status']==expected
    assert all(r['status'] not in {'running','pending'} for r in data['peer_reviews'])


@pytest.mark.asyncio
async def test_unknown_capacity_blocks_before_ai(flow):
    app,c,ai=flow;app.state.settings.model_route_capabilities=()
    response=await c.post('/api/council',json={'question':'Q'})
    assert response.status_code==503
    assert response.json()['detail']['code']=='insufficient_route_evidence'
    assert not ai.calls
    async with app.state.sessions() as db:
        assert await db.scalar(select(func.count()).select_from(CouncilSession))==0


@pytest.mark.asyncio
async def test_synthesis_budget_preserves_answers(flow):
    app,c,ai=flow;app.state.settings.synthesis_token_budget=1;app.state.settings.synthesis_token_reserve=0
    _,data=await finish(c)
    assert data['status']=='partial'
    assert all(e['status']=='succeeded' for e in data['experts'])
    assert data['collective_result']['error_code']=='context_budget_exceeded'
    assert not any(x[3]=='synthesis' for x in ai.calls)


@pytest.mark.asyncio
@pytest.mark.parametrize('leaders_count', [2, 3, 4])
@pytest.mark.parametrize('coverage', ['full', 'missing_batch', 'invalid_pair'])
async def test_finalists_persist_through_api_and_settlement(flow, monkeypatch, leaders_count, coverage):
    from app.ai import AIError
    from app.peer_review import REVIEW_SYSTEM, SYNTHESIS_SYSTEM

    app, client, ai = flow
    slots = app.state.settings.collective_participants
    leaders = tuple(slot.name for slot in slots[:leaders_count])
    leader_texts = {'saved-' + slot.provider for slot in slots[:leaders_count]}
    original = ai.generate
    synthesis_calls = []

    async def generate(routes, settings, system, prompt, output):
        if system == SYNTHESIS_SYSTEM:
            synthesis_calls.append(routes[0])
        if (system == REVIEW_SYSTEM and coverage == 'missing_batch'
                and routes[0] in slots[-1].routes):
            raise AIError('timeout', 'Synthetic missing review batch')
        result = await original(routes, settings, system, prompt, output)
        if system == REVIEW_SYSTEM:
            targets = {a['target']: a['text'] for a in json.loads(prompt)['answers']}
            items = json.loads(result.text)
            for item in items:
                score = 90 if targets[item['target']] in leader_texts else 60
                for field in ('correctness', 'reasoning', 'completeness', 'instruction_adherence'):
                    item[field] = score
            if coverage == 'invalid_pair' and routes[0].provider == slots[-1].provider:
                items[0]['correctness'] = 'invalid'
            result.text = json.dumps(items)
        return result

    monkeypatch.setattr(ai, 'generate', generate)
    sid, data = await finish(client)
    expected = 'completed' if coverage == 'full' else 'partial'
    result = data['collective_result']
    assert data['status'] == result['status'] == expected
    assert result['selection_reason'] == 'multiple_finalists'
    assert result['winner_slot'] is None
    assert json.loads(result['tied_slots']) == list(leaders)
    assert result['synthesis_status'] == 'skipped'
    assert result['final_text'] is None
    assert result['error_code'] is None and result['error_message'] is None
    assert data['error_code'] is None and data['error_message'] is None
    assert len(data['experts']) == 4
    assert all(e['status'] == 'succeeded' and e['text'] for e in data['experts'])
    assert len(data['peer_reviews']) == 12
    assert sum(r['status'] == 'succeeded' for r in data['peer_reviews']) == {
        'full': 12, 'missing_batch': 9, 'invalid_pair': 11}[coverage]
    assert not synthesis_calls and not any(call[3] == 'synthesis' for call in ai.calls)
    async with app.state.sessions() as db:
        parent = await db.get(CouncilSession, sid)
        saved = await db.get(CollectiveResult, sid)
        assert parent.status == saved.status == expected
        assert saved.winner_slot is None
        assert saved.selection_reason == 'multiple_finalists'
        assert isinstance(saved.tied_slots, str)
        assert json.loads(saved.tied_slots) == list(leaders)
        assert saved.synthesis_status == 'skipped' and saved.final_text is None
        assert saved.error_code is None and saved.error_message is None
        assert await db.scalar(select(func.count()).select_from(JudgeResponse)) == 0
    assert not [t for t in asyncio.all_tasks() if t.get_name().startswith(sid) and not t.done()]


@pytest.mark.asyncio
async def test_history_read_only(flow):
    app,c,ai=flow
    import uuid
    sid=str(uuid.uuid4())
    async with app.state.sessions() as db:
        db.add(CouncilSession(id=sid,question='old',min_success=2,status='completed'))
        await db.flush()
        db.add(JudgeResponse(session_id=sid,requested_provider='old',requested_model='old',text='old result',status='succeeded'))
        await db.commit()
    data=(await c.get('/api/council/'+sid)).json()
    assert data['protocol_version']==1 and data['judge']['text']=='old result'
    assert not ai.calls
