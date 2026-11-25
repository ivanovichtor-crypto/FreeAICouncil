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
    app,c,ai=flow;app.state.settings.model_capabilities=()
    _,data=await finish(c)
    assert data['status']=='failed' and not ai.calls
    assert all(e['error_code']=='context_budget_exceeded' for e in data['experts'])


@pytest.mark.asyncio
async def test_synthesis_budget_preserves_answers(flow):
    app,c,ai=flow;app.state.settings.synthesis_token_budget=1;app.state.settings.synthesis_token_reserve=0
    _,data=await finish(c)
    assert data['status']=='partial'
    assert all(e['status']=='succeeded' for e in data['experts'])
    assert data['collective_result']['error_code']=='context_budget_exceeded'
    assert not any(x[3]=='synthesis' for x in ai.calls)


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
