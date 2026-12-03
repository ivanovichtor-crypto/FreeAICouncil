import asyncio

import anyio
import pytest

from app.ai import AIError, FreeLMClient
from app.collective_ai import CollectiveAI
from app.budget import TokenBudgetManager, estimate_input
from app.reviews import resolve_identity
from collective_fakes import configured, CollectiveFake


def reserve_tokens(settings, output=512, system='system', prompt='Q', stage='generation'):
    route = settings.collective_participants[0].routes[0]
    identity = resolve_identity(route.provider, route.model, settings.model_identity_catalog)
    capability = next(c for c in settings.model_capabilities
                      if c.canonical_model_id == identity.canonical_id)
    estimate = estimate_input(system, prompt, framing_tokens=capability.framing_tokens,
                              source=capability.estimation_source)
    return estimate.tokens + output + settings.token_safety_margin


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


@pytest.mark.asyncio
async def test_known_usage_survives_received_cancellation(monkeypatch):
    s=configured();ai=CollectiveFake();dispatch=CollectiveAI(s,ai,asyncio.Semaphore(1))
    original=ai.generate
    async def generate(*args):
        result=await original(*args)
        result.usage_source='provider_response'
        result.total_tokens=7
        return result
    monkeypatch.setattr(ai,'generate',generate)
    entered=asyncio.Event()
    async def received(result):
        entered.set()
        await asyncio.Event().wait()
    task=asyncio.create_task(dispatch.generate(
        s.collective_participants[0].routes,'generation','system','Q',512,on_received=received))
    await asyncio.wait_for(entered.wait(),2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    snapshot=await dispatch.budget.snapshot()
    assert snapshot['spent']['generation']==7
    assert snapshot['committed']==snapshot['spent']


@pytest.mark.asyncio
@pytest.mark.parametrize('usage_source,total_tokens', [
    ('unavailable', 7), ('invalid', 7), ('provider_response', None),
])
async def test_unverified_usage_charges_full_reserve(monkeypatch, usage_source, total_tokens):
    s=configured();ai=CollectiveFake();dispatch=CollectiveAI(s,ai,asyncio.Semaphore(1))
    original=ai.generate
    async def generate(*args):
        result=await original(*args)
        result.usage_source=usage_source
        result.total_tokens=total_tokens
        return result
    monkeypatch.setattr(ai,'generate',generate)
    async def received(result):
        raise RuntimeError('stop after receipt')
    with pytest.raises(RuntimeError, match='stop after receipt'):
        await dispatch.generate(s.collective_participants[0].routes,'generation',
                                'system','Q',512,on_received=received)
    assert len(ai.calls)==1
    snapshot=await dispatch.budget.snapshot()
    assert snapshot['spent']['generation']==reserve_tokens(s)
    assert snapshot['committed']==snapshot['spent']


@pytest.mark.asyncio
async def test_late_settlement_error_never_repeats_ai(monkeypatch):
    s=configured();ai=CollectiveFake();dispatch=CollectiveAI(s,ai,asyncio.Semaphore(1))
    async def settle(*args):
        raise AIError('late_error','failure after persistence')
    monkeypatch.setattr(dispatch.budget,'settle',settle)
    with pytest.raises(AIError) as caught:
        await dispatch.generate(s.collective_participants[0].routes,
                                'generation','system','Q',512)
    assert caught.value.code=='late_error'
    assert len(ai.calls)==1
    snapshot=await dispatch.budget.snapshot()
    assert snapshot['committed']==snapshot['spent']


@pytest.mark.asyncio
async def test_late_persistence_ai_error_never_repeats_ai():
    s=configured();ai=CollectiveFake();dispatch=CollectiveAI(s,ai,asyncio.Semaphore(1))
    async def received(result):
        raise AIError('late_error','failure after persistence')
    with pytest.raises(AIError) as caught:
        await dispatch.generate(s.collective_participants[0].routes,
                                'generation','system','Q',512,on_received=received)
    assert caught.value.code=='late_error'
    assert len(ai.calls)==1
    snapshot=await dispatch.budget.snapshot()
    assert snapshot['committed']==snapshot['spent']


@pytest.mark.asyncio
async def test_local_pre_dispatch_failure_releases_reservations(monkeypatch):
    s=configured();ai=FreeLMClient();dispatch=CollectiveAI(s,ai,asyncio.Semaphore(1))
    def fail(*args, **kwargs):
        raise ValueError('local provider setup failed')
    monkeypatch.setattr(ai,'_make_provider',fail)
    with pytest.raises(AIError) as caught:
        await dispatch.generate(s.collective_participants[0].routes,
                                'generation','system','Q',512)
    assert caught.value.dispatched is False
    assert dispatch.budget._entries
    assert all(entry[2]=='released' for entry in dispatch.budget._entries.values())
    snapshot=await dispatch.budget.snapshot()
    assert snapshot['spent']['generation']==0
    assert snapshot['committed']==snapshot['spent']


@pytest.mark.asyncio
async def test_cancelled_pre_dispatch_release_waiting_lock_releases_reservation(monkeypatch):
    s=configured();ai=CollectiveFake();dispatch=CollectiveAI(s,ai,asyncio.Semaphore(1))
    route=s.collective_participants[0].routes[0]
    ai.outcomes[route.provider]=AIError(
        'local_failure','fixture pre-dispatch failure',dispatched=False)
    release_entered=asyncio.Event();allow_release=asyncio.Event();release_started=asyncio.Event()
    original_release=dispatch.budget.release_before_dispatch

    async def release(reservation):
        release_entered.set()
        await allow_release.wait()
        release_started.set()
        await original_release(reservation)

    monkeypatch.setattr(dispatch.budget,'release_before_dispatch',release)
    task=asyncio.create_task(dispatch.generate(
        s.collective_participants[0].routes,'generation','system','Q',512))
    try:
        await asyncio.wait_for(release_entered.wait(),2)
        await dispatch.budget._lock.acquire()
        allow_release.set()
        await asyncio.wait_for(release_started.wait(),2)
        for _ in range(5):
            await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0)
    finally:
        if dispatch.budget._lock.locked():
            dispatch.budget._lock.release()
        if not task.done():
            task.cancel()
            await asyncio.gather(task,return_exceptions=True)
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task,2)
    entries=list(dispatch.budget._entries.values())
    assert len(entries)==1 and entries[0][2]=='released'
    snapshot=await dispatch.budget.snapshot()
    assert snapshot['spent']['generation']==0
    assert snapshot['committed']==snapshot['spent']


@pytest.mark.asyncio
async def test_anyio_cancelled_pre_dispatch_release_waiting_lock_releases_reservation(monkeypatch):
    s=configured();ai=CollectiveFake();dispatch=CollectiveAI(s,ai,asyncio.Semaphore(1))
    route=s.collective_participants[0].routes[0]
    ai.outcomes[route.provider]=AIError(
        'local_failure','fixture pre-dispatch failure',dispatched=False)
    release_entered=asyncio.Event();allow_release=asyncio.Event();release_started=asyncio.Event()
    original_release=dispatch.budget.release_before_dispatch

    async def release(reservation):
        release_entered.set()
        await allow_release.wait()
        release_started.set()
        await original_release(reservation)

    monkeypatch.setattr(dispatch.budget,'release_before_dispatch',release)
    state={}
    async def work():
        with anyio.CancelScope() as scope:
            state['scope']=scope
            await dispatch.generate(
                s.collective_participants[0].routes,'generation','system','Q',512)
        state['caught']=scope.cancelled_caught

    task=asyncio.create_task(work())
    try:
        await asyncio.wait_for(release_entered.wait(),2)
        await dispatch.budget._lock.acquire()
        allow_release.set()
        await asyncio.wait_for(release_started.wait(),2)
        for _ in range(5):
            await asyncio.sleep(0)
        state['scope'].cancel()
        await asyncio.sleep(0)
    finally:
        if dispatch.budget._lock.locked():
            dispatch.budget._lock.release()
    try:
        await asyncio.wait_for(task,2)
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task,return_exceptions=True)
    assert state['caught']
    entries=list(dispatch.budget._entries.values())
    assert len(entries)==1 and entries[0][2]=='released'
    snapshot=await dispatch.budget.snapshot()
    assert snapshot['spent']['generation']==0
    assert snapshot['committed']==snapshot['spent']


@pytest.mark.asyncio
async def test_cancelled_async_with_before_chat_releases_reservation(monkeypatch):
    import freelm

    s=configured();ai=FreeLMClient();dispatch=CollectiveAI(s,ai,asyncio.Semaphore(1))
    monkeypatch.setattr(ai,'_make_provider',lambda *args, **kwargs: object())
    entered=asyncio.Event();never_release=asyncio.Event();chat_calls=[]

    class FakeClient:
        def __init__(self,*args,**kwargs):
            pass

        async def __aenter__(self):
            entered.set()
            await never_release.wait()
            return self

        async def __aexit__(self,*args):
            return False

        async def chat(self,*args,**kwargs):
            chat_calls.append(True)
            raise AssertionError('chat must not be called')

    monkeypatch.setattr(freelm,'AsyncFreeLLM',FakeClient)
    task=asyncio.create_task(dispatch.generate(
        s.collective_participants[0].routes,'generation','system','Q',512))
    try:
        await asyncio.wait_for(entered.wait(),2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task,return_exceptions=True)
    assert chat_calls==[]
    snapshot=await dispatch.budget.snapshot()
    assert snapshot['spent']['generation']==0
    assert snapshot['committed']==snapshot['spent']
    assert next(iter(dispatch.budget._entries.values()))[2]=='released'


@pytest.mark.asyncio
async def test_cancelled_inside_chat_keeps_full_reserve(monkeypatch):
    import freelm

    s=configured();ai=FreeLMClient();dispatch=CollectiveAI(s,ai,asyncio.Semaphore(1))
    monkeypatch.setattr(ai,'_make_provider',lambda *args, **kwargs: object())
    chat_started=asyncio.Event();never_release=asyncio.Event()

    class FakeClient:
        def __init__(self,*args,**kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self,*args):
            return False

        async def chat(self,*args,**kwargs):
            chat_started.set()
            await never_release.wait()

    monkeypatch.setattr(freelm,'AsyncFreeLLM',FakeClient)
    task=asyncio.create_task(dispatch.generate(
        s.collective_participants[0].routes,'generation','system','Q',512))
    try:
        await asyncio.wait_for(chat_started.wait(),2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task,return_exceptions=True)
    snapshot=await dispatch.budget.snapshot()
    assert snapshot['spent']['generation']==reserve_tokens(s)
    assert snapshot['committed']==snapshot['spent']


@pytest.mark.asyncio
async def test_post_dispatch_error_keeps_full_reserve(monkeypatch):
    s=configured();ai=CollectiveFake();dispatch=CollectiveAI(s,ai,asyncio.Semaphore(1))
    route=s.collective_participants[0].routes[0]
    post_dispatch_started=asyncio.Event()
    failure=AIError('post_dispatch_failure','fixture post-dispatch failure',dispatched=True)

    async def generate(*args):
        post_dispatch_started.set()
        raise failure

    monkeypatch.setattr(ai,'generate',generate)
    with pytest.raises(AIError) as caught:
        await dispatch.generate((route,),'generation','system','Q',512)
    assert caught.value is failure
    assert post_dispatch_started.is_set()
    snapshot=await dispatch.budget.snapshot()
    assert snapshot['spent']['generation']==reserve_tokens(s)
    assert snapshot['committed']==snapshot['spent']


@pytest.mark.asyncio
async def test_cancelled_record_usage_waiting_lock_keeps_known_usage(monkeypatch):
    s=configured();ai=CollectiveFake();dispatch=CollectiveAI(s,ai,asyncio.Semaphore(1))
    original_generate=ai.generate
    async def generate(*args):
        result=await original_generate(*args)
        result.usage_source='provider_response'
        result.total_tokens=7
        return result
    monkeypatch.setattr(ai,'generate',generate)
    response_known=asyncio.Event();allow_record=asyncio.Event();record_started=asyncio.Event()
    original_record=dispatch.budget.record_usage
    async def record(reservation,actual_tokens):
        response_known.set()
        await allow_record.wait()
        record_started.set()
        await original_record(reservation,actual_tokens)
    monkeypatch.setattr(dispatch.budget,'record_usage',record)
    task=asyncio.create_task(dispatch.generate(
        s.collective_participants[0].routes,'generation','system','Q',512))
    try:
        await asyncio.wait_for(response_known.wait(),2)
        await dispatch.budget._lock.acquire()
        allow_record.set()
        await asyncio.wait_for(record_started.wait(),2)
        for _ in range(5):
            await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0)
    finally:
        if dispatch.budget._lock.locked():
            dispatch.budget._lock.release()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task,2)
    assert len(ai.calls)==1
    snapshot=await dispatch.budget.snapshot()
    assert snapshot['spent']['generation']==7
    assert snapshot['committed']==snapshot['spent']


@pytest.mark.asyncio
async def test_anyio_cancelled_record_usage_waiting_lock_keeps_known_usage(monkeypatch):
    s=configured();ai=CollectiveFake();dispatch=CollectiveAI(s,ai,asyncio.Semaphore(1))
    original_generate=ai.generate
    async def generate(*args):
        result=await original_generate(*args)
        result.usage_source='provider_response'
        result.total_tokens=7
        return result
    monkeypatch.setattr(ai,'generate',generate)
    response_known=asyncio.Event();allow_record=asyncio.Event();record_started=asyncio.Event()
    original_record=dispatch.budget.record_usage
    async def record(reservation,actual_tokens):
        response_known.set()
        await allow_record.wait()
        record_started.set()
        await original_record(reservation,actual_tokens)
    monkeypatch.setattr(dispatch.budget,'record_usage',record)
    state={}
    async def work():
        with anyio.CancelScope() as scope:
            state['scope']=scope
            await dispatch.generate(s.collective_participants[0].routes,
                                    'generation','system','Q',512)
        state['caught']=scope.cancelled_caught
    task=asyncio.create_task(work())
    try:
        await asyncio.wait_for(response_known.wait(),2)
        await dispatch.budget._lock.acquire()
        allow_record.set()
        await asyncio.wait_for(record_started.wait(),2)
        for _ in range(5):
            await asyncio.sleep(0)
        state['scope'].cancel()
        await asyncio.sleep(0)
    finally:
        if dispatch.budget._lock.locked():
            dispatch.budget._lock.release()
    try:
        await asyncio.wait_for(task,2)
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task,return_exceptions=True)
    assert state['caught']
    snapshot=await dispatch.budget.snapshot()
    assert snapshot['spent']['generation']==7
    assert snapshot['committed']==snapshot['spent']
