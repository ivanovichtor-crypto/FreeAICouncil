import asyncio
import pytest
from app.ai import AIError
from app.collective_ai import CollectiveAI
from app.budget import TokenBudgetManager
from collective_fakes import configured, CollectiveFake


@pytest.mark.asyncio
async def test_received_answer_precedes_cancellation_in_settlement(monkeypatch):
    s=configured();ai=CollectiveFake();dispatch=CollectiveAI(s,ai,asyncio.Semaphore(1))
    entered=asyncio.Event();saved=[]
    original=dispatch.budget.settle
    async def settle(*args):
        entered.set();await asyncio.Event().wait()
    monkeypatch.setattr(dispatch.budget,'settle',settle)
    async def received(result):saved.append(result.text)
    task=asyncio.create_task(dispatch.generate(s.available_routes(s.collective_participants[0]),
        'generation','system','Q',512,on_received=received))
    await asyncio.wait_for(entered.wait(),2);task.cancel()
    with pytest.raises(asyncio.CancelledError):await task
    assert saved==['saved-groq']
    snapshot=await dispatch.budget.snapshot()
    assert snapshot['spent']['generation']>0
    assert snapshot['committed']==snapshot['spent']


@pytest.mark.asyncio
async def test_fallback_smaller_context_is_not_sent():
    s=configured();ai=CollectiveFake();ai.outcomes['groq']=AIError('rate_limit','fixture')
    slot=s.collective_participants[0]
    fallback=slot.routes[1]
    canonical=next(e.canonical_id for e in s.model_identity_catalog if (e.provider,e.model)==(fallback.provider,fallback.model))
    s.model_capabilities=tuple(c.model_copy(update={'context_window':10,'max_output_tokens':5}) if c.canonical_model_id==canonical else c for c in s.model_capabilities)
    dispatch=CollectiveAI(s,ai,asyncio.Semaphore(1))
    with pytest.raises(AIError) as error:
        await dispatch.generate(slot.routes,'generation','system','Q',512)
    assert error.value.code=='context_budget_exceeded'
    assert len(ai.calls)==1
    assert (await dispatch.budget.snapshot())['spent']['generation']>0


@pytest.mark.asyncio
async def test_database_error_never_repeats_ai():
    from sqlalchemy.exc import OperationalError
    s=configured();ai=CollectiveFake();dispatch=CollectiveAI(s,ai,asyncio.Semaphore(1))
    async def received(result):raise OperationalError('fixture',{},Exception('locked'))
    with pytest.raises(OperationalError):
        await dispatch.generate(s.collective_participants[0].routes,'generation','system','Q',512,on_received=received)
    assert len(ai.calls)==1
