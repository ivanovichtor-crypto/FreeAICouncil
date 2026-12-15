import asyncio
import json
import pytest
from sqlalchemy import select
from app.ai import AIError
from app.collective_db import PeerReview, ReviewBatch, CollectiveResult
from app.db import CouncilSession, ExpertResponse
from app.orchestrator import Orchestrator
from app.peer_review import REVIEW_SYSTEM, SYNTHESIS_SYSTEM
from test_collective_flow import flow, finish


@pytest.mark.asyncio
@pytest.mark.parametrize('mode',['invalid','partial','tie','conflict','winner_route','winner_mismatch','generator'])
async def test_degraded_cycle(flow,monkeypatch,mode):
    app,c,ai=flow
    original=ai.generate
    calls=[]
    async def generate(routes,s,system,prompt,output):
        if mode=='generator' and system not in (REVIEW_SYSTEM,SYNTHESIS_SYSTEM) and 'participant_d' in system:
            raise AIError('timeout','fixture')
        result=await original(routes,s,system,prompt,output)
        if system==REVIEW_SYSTEM:
            if mode=='invalid':result.text='invalid json'
            elif mode=='partial':
                items=json.loads(result.text);items[0]['correctness']='wrong';result.text=json.dumps(items)
            elif mode=='tie':
                items=json.loads(result.text)
                for item in items:
                    for field in ('correctness','reasoning','completeness','instruction_adherence'):item[field]=80
                result.text=json.dumps(items)
            elif mode=='conflict':
                # All reviewers collapse onto the first answer's actual identity.
                result.canonical_model_id=s.model_identity_catalog[0].canonical_id
            elif mode=='winner_route':
                # Generation winner metadata stays confirmed, but route evidence is removed.
                s.model_identity_catalog=tuple(e for e in s.model_identity_catalog if e.provider!='groq')
        if system==SYNTHESIS_SYSTEM:
            calls.append(routes[0])
            if mode=='winner_mismatch':result.canonical_model_id='different'
        return result
    monkeypatch.setattr(ai,'generate',generate)
    _,data=await finish(c)
    assert data['status']==('completed' if mode=='tie' else 'partial'),data
    assert all(r['status'] not in {'pending','running'} for r in data['peer_reviews'])
    if mode=='tie':
        result=data['collective_result']
        assert result['selection_reason']=='multiple_finalists'
        assert result['status']=='completed'
        assert result['winner_slot'] is None
        assert set(json.loads(result['tied_slots']))=={e['expert_slot'] for e in data['experts']}
        assert result['synthesis_status']=='skipped' and result['final_text'] is None
        assert result['error_code'] is None and result['error_message'] is None
        assert data['error_code'] is None and data['error_message'] is None
        assert not calls
    if mode in ('invalid','conflict'):assert not calls
    if mode=='winner_mismatch':
        assert data['collective_result']['error_code']=='winner_identity_mismatch'
        assert data['collective_result']['final_text'] is None
    if mode=='partial':assert any(r['status']=='succeeded' for r in data['peer_reviews'])
    assert all(e['text'] for e in data['experts'] if e['status']=='succeeded')


@pytest.mark.asyncio
@pytest.mark.parametrize('stage',['generation','peer_review'])
async def test_parallel_stages(flow,monkeypatch,stage):
    app,c,ai=flow
    original=ai.generate
    entered=set();barrier=asyncio.Event()
    async def generate(routes,s,system,prompt,output):
        current='peer_review' if system==REVIEW_SYSTEM else 'synthesis' if system==SYNTHESIS_SYSTEM else 'generation'
        if current==stage:
            entered.add(routes[0].provider)
            if len(entered)==4:barrier.set()
            async with asyncio.timeout(2):await barrier.wait()
        return await original(routes,s,system,prompt,output)
    monkeypatch.setattr(ai,'generate',generate)
    _,data=await finish(c)
    assert len(entered)==4 and data['status']=='completed'


@pytest.mark.asyncio
async def test_review_cancel_drains_and_preserves(flow,monkeypatch):
    app,c,ai=flow
    original=ai.generate
    entered=asyncio.Event();stopped=[]
    async def generate(routes,s,system,prompt,output):
        if system==REVIEW_SYSTEM:
            entered.set()
            try:await asyncio.Event().wait()
            finally:stopped.append(routes[0].provider)
        return await original(routes,s,system,prompt,output)
    monkeypatch.setattr(ai,'generate',generate)
    accepted=await c.post('/api/council',json={'question':'Q'})
    sid=accepted.json()['session_id']
    await asyncio.wait_for(entered.wait(),2)
    task=app.state.manager.tasks[sid];task.cancel()
    with pytest.raises(asyncio.CancelledError):await task
    data=(await c.get('/api/council/'+sid)).json()
    assert data['status']=='interrupted'
    assert len(stopped)>=1
    assert all(e['status']=='succeeded' for e in data['experts'])
    assert all(r['status'] not in {'pending','running'} for r in data['review_batches'])
    assert not [t for t in asyncio.all_tasks() if t.get_name().startswith(sid) and not t.done()]
