import asyncio
from types import SimpleNamespace

import anyio
import pytest

from app.ai import AIError, FreeLMClient
from app.collective_ai import CollectiveAI
from app.budget import TokenBudgetManager, estimate_input
from app.peer_review import SYNTHESIS_SYSTEM
from collective_fakes import configured, CollectiveFake


def reserve_tokens(settings, output=512, system='system', prompt='Q', stage='generation'):
    route = settings.collective_participants[0].routes[0]
    capability = next(c for c in settings.model_route_capabilities
                      if (c.provider, c.model) == (route.provider, route.model))
    estimate = estimate_input(system, prompt,
                              framing_tokens=capability.input_calibration.allowance_tokens,
                              source=capability.input_calibration.source)
    return estimate.tokens + output + settings.token_safety_margin


def selected_participant(settings):
    return settings.collective_participants[0].name


class ObservedSemaphore:
    """Deterministically signal entry into a semaphore context."""

    def __init__(self, semaphore):
        self._semaphore = semaphore
        self.waiting = asyncio.Event()

    async def __aenter__(self):
        self.waiting.set()
        await self._semaphore.acquire()
        return self

    async def __aexit__(self, exc_type, exc, traceback):
        self._semaphore.release()
        return False


def route_capability(settings, route):
    return next(
        capability for capability in settings.model_route_capabilities
        if (capability.provider, capability.model)
        == (route.provider, route.model)
    )


def replace_route_capability(settings, route, replacement):
    settings.model_route_capabilities = tuple(
        replacement
        if (capability.provider, capability.model)
        == (route.provider, route.model)
        else capability
        for capability in settings.model_route_capabilities
    )


def replace_route_canonical(settings, route, canonical_id):
    settings.model_identity_catalog = tuple(
        entry.model_copy(update={"canonical_id": canonical_id})
        if (entry.provider, entry.model) == (route.provider, route.model)
        else entry
        for entry in settings.model_identity_catalog
    )


def remove_route_identity(settings, route):
    settings.model_identity_catalog = tuple(
        entry for entry in settings.model_identity_catalog
        if (entry.provider, entry.model) != (route.provider, route.model)
    )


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
        'generation','system','Q',512,participant=selected_participant(s),
        on_received=received))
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
    s.model_route_capabilities=tuple(
        c.model_copy(update={'context_window':10,'max_output_tokens':5})
        if (c.provider,c.model)==(fallback.provider,fallback.model) else c
        for c in s.model_route_capabilities
    )
    dispatch=CollectiveAI(s,ai,asyncio.Semaphore(1))
    with pytest.raises(AIError) as error:
        await dispatch.generate(slot.routes,'generation','system','Q',512,
                                participant=slot.name)
    assert error.value.code=='rate_limit'
    assert len(ai.calls)==1
    assert (await dispatch.budget.snapshot())['spent']['generation']>0


@pytest.mark.asyncio
async def test_database_error_never_repeats_ai():
    from sqlalchemy.exc import OperationalError
    s=configured();ai=CollectiveFake();dispatch=CollectiveAI(s,ai,asyncio.Semaphore(1))
    async def received(result):raise OperationalError('fixture',{},Exception('locked'))
    with pytest.raises(OperationalError):
        await dispatch.generate(s.collective_participants[0].routes,'generation','system','Q',512,
                                participant=selected_participant(s),on_received=received)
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
        s.collective_participants[0].routes,'generation','system','Q',512,
        participant=selected_participant(s),on_received=received))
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
                                'system','Q',512,participant=selected_participant(s),
                                on_received=received)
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
                                'generation','system','Q',512,
                                participant=selected_participant(s))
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
                                'generation','system','Q',512,
                                participant=selected_participant(s),on_received=received)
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
                                'generation','system','Q',512,
                                participant=selected_participant(s))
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
        s.collective_participants[0].routes,'generation','system','Q',512,
        participant=selected_participant(s)))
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
                s.collective_participants[0].routes,'generation','system','Q',512,
                participant=selected_participant(s))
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
        s.collective_participants[0].routes,'generation','system','Q',512,
        participant=selected_participant(s)))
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
            self._client=SimpleNamespace(
                event_hooks={'request': [], 'response': []}
            )

        async def __aenter__(self):
            return self

        async def __aexit__(self,*args):
            return False

        async def chat(self,*args,**kwargs):
            # Simulate the real transport boundary reached by FreeLM.chat().
            request=SimpleNamespace(
                method='POST',
                url=SimpleNamespace(path='/chat/completions'),
            )
            for hook in self._client.event_hooks['request']:
                await hook(request)
            chat_started.set()
            await never_release.wait()

    monkeypatch.setattr(freelm,'AsyncFreeLLM',FakeClient)
    task=asyncio.create_task(dispatch.generate(
        s.collective_participants[0].routes,'generation','system','Q',512,
        participant=selected_participant(s)))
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
        await dispatch.generate((route,),'generation','system','Q',512,
                                participant=selected_participant(s))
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
        s.collective_participants[0].routes,'generation','system','Q',512,
        participant=selected_participant(s)))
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
                                    'generation','system','Q',512,
                                    participant=selected_participant(s))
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


@pytest.mark.asyncio
async def test_explicit_valid_synthesis_uses_selected_assignment():
    from app.peer_review import SYNTHESIS_SYSTEM

    s = configured()
    ai = CollectiveFake()
    dispatch = CollectiveAI(s, ai, asyncio.Semaphore(1))
    slot = s.collective_participants[0]
    assignment = dispatch._selected_assignments()[slot.name]
    result = await dispatch.generate(
        s.available_routes(slot),
        "synthesis",
        SYNTHESIS_SYSTEM,
        "Q",
        512,
        participant=slot.name,
        winner=assignment.canonical_id,
    )
    assert result.text == "corrected code"
    assert len(ai.calls) == 1
    assert ai.calls[0][3] == "synthesis"
    assert ai.calls[0][0] == assignment.route.provider


@pytest.mark.asyncio
@pytest.mark.parametrize("case", [
    "stale_identity",
    "missing_calibration",
    "reduced_output",
    "participant_binding_changed",
    "participant_binding_invalidated",
    "synthesis_winner_invalidated",
])
async def test_semaphore_wait_revalidates_evidence_before_provider(case):
    settings = configured()
    ai = CollectiveFake()
    holder = asyncio.Semaphore(1)
    await holder.acquire()
    semaphore = ObservedSemaphore(holder)
    dispatch = CollectiveAI(settings, ai, semaphore)
    slot = settings.collective_participants[0]
    assignment = dispatch._selected_assignments()[slot.name]
    primary = assignment.route
    output = 5000 if case == "reduced_output" else 512
    stage = "synthesis" if case == "synthesis_winner_invalidated" else "generation"
    system = SYNTHESIS_SYSTEM if stage == "synthesis" else "system"
    options = {"participant": slot.name}
    if stage == "synthesis":
        options["winner"] = assignment.canonical_id
    task = asyncio.create_task(
        dispatch.generate(
            settings.available_routes(slot), stage, system, "Q", output,
            **options,
        )
    )
    try:
        await asyncio.wait_for(semaphore.waiting.wait(), 2)
        if case == "stale_identity":
            capability = route_capability(settings, primary)
            stale = capability.reported_identities[0].model_copy(
                update={
                    "configuration_fingerprint": "stale-concurrency-identity",
                }
            )
            replace_route_capability(
                settings,
                primary,
                capability.model_copy(
                    update={"reported_identities": (stale,)}
                ),
            )
        elif case == "missing_calibration":
            capability = route_capability(settings, primary)
            replace_route_capability(
                settings,
                primary,
                capability.model_copy(update={"input_calibration": None}),
            )
        elif case == "reduced_output":
            capability = route_capability(settings, primary)
            assert capability.max_output_tokens >= output
            replace_route_capability(
                settings,
                primary,
                capability.model_copy(
                    update={"max_output_tokens": output - 1}
                ),
            )
        elif case == "participant_binding_changed":
            replace_route_canonical(
                settings, primary, "canonical/concurrent-reassigned"
            )
        elif case == "participant_binding_invalidated":
            remove_route_identity(settings, primary)
        else:
            replace_route_canonical(
                settings, primary, "canonical/concurrent-reassigned"
            )
    finally:
        if holder.locked():
            holder.release()
    with pytest.raises(AIError) as caught:
        await asyncio.wait_for(task, 2)
    assert caught.value.code == "route_evidence_unavailable"
    assert ai.calls == []
    assert not holder.locked()
    assert dispatch.budget._entries == {}
    snapshot = await dispatch.budget.snapshot()
    assert snapshot["spent"] == {
        "generation": 0,
        "peer_review": 0,
        "synthesis": 0,
    }
    assert snapshot["committed"] == snapshot["spent"]


@pytest.mark.asyncio
async def test_semaphore_wait_valid_route_still_dispatches():
    settings = configured()
    ai = CollectiveFake()
    holder = asyncio.Semaphore(1)
    await holder.acquire()
    semaphore = ObservedSemaphore(holder)
    dispatch = CollectiveAI(settings, ai, semaphore)
    slot = settings.collective_participants[0]
    assignment = dispatch._selected_assignments()[slot.name]
    primary = assignment.route
    task = asyncio.create_task(
        dispatch.generate(
            settings.available_routes(slot),
            "generation",
            "system",
            "Q",
            512,
            participant=slot.name,
        )
    )
    try:
        await asyncio.wait_for(semaphore.waiting.wait(), 2)
    finally:
        if holder.locked():
            holder.release()
    result = await asyncio.wait_for(task, 2)
    assert result.text == f"saved-{primary.provider}"
    assert len(ai.calls) == 1
    assert ai.calls[0][0] == primary.provider
    assert ai.calls[0][4] == primary.model
    assert not holder.locked()
    entries = list(dispatch.budget._entries.values())
    assert len(entries) == 1 and entries[0][2] == "settled"
    snapshot = await dispatch.budget.snapshot()
    assert snapshot["spent"]["generation"] == reserve_tokens(settings)
    assert snapshot["committed"] == snapshot["spent"]


@pytest.mark.asyncio
async def test_semaphore_wait_allows_fresh_valid_fallback():
    settings = configured()
    slot = settings.collective_participants[0]
    primary = slot.routes[0]
    fallback = slot.routes[1]
    target_canonical = next(
        entry.canonical_id
        for entry in settings.model_identity_catalog
        if (entry.provider, entry.model)
        == (primary.provider, primary.model)
    )
    replace_route_canonical(settings, fallback, target_canonical)
    ai = CollectiveFake()
    holder = asyncio.Semaphore(1)
    await holder.acquire()
    semaphore = ObservedSemaphore(holder)
    dispatch = CollectiveAI(settings, ai, semaphore)
    assignment = dispatch._selected_assignments()[slot.name]
    assert assignment.canonical_id == target_canonical
    assert settings.qualify_route(primary).qualified
    assert settings.qualify_route(fallback).qualified
    task = asyncio.create_task(
        dispatch.generate(
            settings.available_routes(slot),
            "generation",
            "system",
            "Q",
            512,
            participant=slot.name,
        )
    )
    try:
        await asyncio.wait_for(semaphore.waiting.wait(), 2)
        remove_route_identity(settings, primary)
    finally:
        if holder.locked():
            holder.release()
    result = await asyncio.wait_for(task, 2)
    assert result.text == f"saved-{fallback.provider}"
    assert ai.calls == [
        (fallback.provider, 512, "Q", "generation", fallback.model)
    ]
    assert not holder.locked()
    entries = list(dispatch.budget._entries.values())
    assert len(entries) == 1 and entries[0][2] == "settled"
    capability = route_capability(settings, fallback)
    expected = estimate_input(
        "system",
        "Q",
        framing_tokens=capability.input_calibration.allowance_tokens,
        source=capability.input_calibration.source,
    ).tokens + 512 + settings.token_safety_margin
    snapshot = await dispatch.budget.snapshot()
    assert snapshot["spent"]["generation"] == expected
    assert snapshot["committed"] == snapshot["spent"]


@pytest.mark.asyncio
async def test_reservation_lock_wait_revalidates_and_releases_stale_reservation(
    monkeypatch,
):
    settings = configured()
    ai = CollectiveFake()
    semaphore = asyncio.Semaphore(1)
    dispatch = CollectiveAI(settings, ai, semaphore)
    slot = settings.collective_participants[0]
    assignment = dispatch._selected_assignments()[slot.name]
    primary = assignment.route
    reserve_ready = asyncio.Event()
    allow_reserve_return = asyncio.Event()
    original_reserve = dispatch.budget.reserve
    first = True

    async def reserve(*args, **kwargs):
        nonlocal first
        reservation = await original_reserve(*args, **kwargs)
        if first:
            first = False
            reserve_ready.set()
            await allow_reserve_return.wait()
        return reservation

    monkeypatch.setattr(dispatch.budget, "reserve", reserve)
    task = asyncio.create_task(
        dispatch.generate(
            settings.available_routes(slot),
            "generation",
            "system",
            "Q",
            512,
            participant=slot.name,
        )
    )
    try:
        await asyncio.wait_for(reserve_ready.wait(), 2)
        remove_route_identity(settings, primary)
    finally:
        allow_reserve_return.set()
    with pytest.raises(AIError) as caught:
        await asyncio.wait_for(task, 2)
    assert caught.value.code == "route_evidence_unavailable"
    assert ai.calls == []
    assert not semaphore.locked()
    entries = list(dispatch.budget._entries.values())
    assert len(entries) == 1 and entries[0][2] == "released"
    snapshot = await dispatch.budget.snapshot()
    assert snapshot["spent"]["generation"] == 0
    assert snapshot["committed"] == snapshot["spent"]


@pytest.mark.asyncio
async def test_mark_sent_wait_revalidates_and_releases_stale_sent_reservation(
    monkeypatch,
):
    settings = configured()
    ai = CollectiveFake()
    semaphore = asyncio.Semaphore(1)
    dispatch = CollectiveAI(settings, ai, semaphore)
    slot = settings.collective_participants[0]
    assignment = dispatch._selected_assignments()[slot.name]
    primary = assignment.route
    mark_entered = asyncio.Event()
    allow_mark = asyncio.Event()
    original_mark_sent = dispatch.budget.mark_sent
    first = True

    async def mark_sent(reservation):
        nonlocal first
        if first:
            first = False
            mark_entered.set()
            await allow_mark.wait()
        await original_mark_sent(reservation)

    monkeypatch.setattr(dispatch.budget, "mark_sent", mark_sent)
    task = asyncio.create_task(
        dispatch.generate(
            settings.available_routes(slot),
            "generation",
            "system",
            "Q",
            512,
            participant=slot.name,
        )
    )
    try:
        await asyncio.wait_for(mark_entered.wait(), 2)
        assert list(dispatch.budget._entries.values())[0][2] == "reserved"
        remove_route_identity(settings, primary)
    finally:
        allow_mark.set()
    with pytest.raises(AIError) as caught:
        await asyncio.wait_for(task, 2)
    assert caught.value.code == "route_evidence_unavailable"
    assert ai.calls == []
    assert not semaphore.locked()
    entries = list(dispatch.budget._entries.values())
    assert len(entries) == 1 and entries[0][2] == "released"
    snapshot = await dispatch.budget.snapshot()
    assert snapshot["spent"]["generation"] == 0
    assert snapshot["committed"] == snapshot["spent"]


@pytest.mark.asyncio
async def test_mark_sent_wait_capability_change_retries_with_fresh_estimate(
    monkeypatch,
):
    settings = configured()
    ai = CollectiveFake()
    semaphore = asyncio.Semaphore(1)
    dispatch = CollectiveAI(settings, ai, semaphore)
    slot = settings.collective_participants[0]
    assignment = dispatch._selected_assignments()[slot.name]
    primary = assignment.route
    original_capability = route_capability(settings, primary)
    fresh_calibration = original_capability.input_calibration.model_copy(
        update={
            "allowance_tokens": 128,
            "source": "fresh concurrent calibration",
        }
    )
    fresh_capability = original_capability.model_copy(
        update={"input_calibration": fresh_calibration}
    )
    mark_entered = asyncio.Event()
    allow_mark = asyncio.Event()
    original_mark_sent = dispatch.budget.mark_sent
    first = True

    async def mark_sent(reservation):
        nonlocal first
        if first:
            first = False
            mark_entered.set()
            await allow_mark.wait()
        await original_mark_sent(reservation)

    monkeypatch.setattr(dispatch.budget, "mark_sent", mark_sent)
    task = asyncio.create_task(
        dispatch.generate(
            settings.available_routes(slot),
            "generation",
            "system",
            "Q",
            512,
            participant=slot.name,
        )
    )
    try:
        await asyncio.wait_for(mark_entered.wait(), 2)
        assert list(dispatch.budget._entries.values())[0][2] == "reserved"
        replace_route_capability(settings, primary, fresh_capability)
        assert settings.qualify_route(primary).qualified
    finally:
        allow_mark.set()
    result = await asyncio.wait_for(task, 2)
    assert result.text == f"saved-{primary.provider}"
    assert len(ai.calls) == 1
    assert ai.calls[0][0] == primary.provider
    assert not semaphore.locked()
    entries = list(dispatch.budget._entries.values())
    assert [entry[2] for entry in entries] == ["released", "settled"]
    expected = estimate_input(
        "system",
        "Q",
        framing_tokens=128,
        source="fresh concurrent calibration",
    ).tokens + 512 + settings.token_safety_margin
    snapshot = await dispatch.budget.snapshot()
    assert snapshot["spent"]["generation"] == expected
    assert snapshot["committed"] == snapshot["spent"]


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["reserve", "mark_sent"])
async def test_budget_lock_contention_rechecks_evidence_and_refunds(phase):
    settings = configured()
    ai = CollectiveFake()
    semaphore = asyncio.Semaphore(1)
    dispatch = CollectiveAI(settings, ai, semaphore)
    slot = settings.collective_participants[0]
    primary = dispatch._selected_assignments()[slot.name].route
    budget = dispatch.budget
    acquired = asyncio.Event()
    original_acquire = budget._lock.acquire

    async def acquire():
        acquired.set()
        return await original_acquire()

    budget._lock.acquire = acquire
    if phase == "mark_sent":
        original_mark_sent = budget.mark_sent
        ready = asyncio.Event()
        proceed = asyncio.Event()

        async def mark_sent(reservation):
            ready.set()
            await proceed.wait()
            await original_mark_sent(reservation)

        budget.mark_sent = mark_sent
    else:
        await original_acquire()
    task = None
    try:
        task = asyncio.create_task(dispatch.generate(
            (primary,), "generation", "system", "Q", 512,
            participant=slot.name,
        ))
        if phase == "mark_sent":
            await asyncio.wait_for(ready.wait(), 2)
            await original_acquire()
            acquired.clear()
            proceed.set()
        await asyncio.wait_for(acquired.wait(), 2)
        remove_route_identity(settings, primary)
    finally:
        if budget._lock.locked():
            budget._lock.release()
        if phase == "mark_sent":
            proceed.set()
    try:
        with pytest.raises(AIError) as caught:
            await asyncio.wait_for(task, 2)
        assert caught.value.code == "route_evidence_unavailable"
    finally:
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    assert ai.calls == []
    assert not semaphore.locked()
    assert budget._entries
    assert all(entry[2] == "released" for entry in budget._entries.values())
    snapshot = await budget.snapshot()
    assert snapshot["spent"]["generation"] == 0
    assert snapshot["committed"] == snapshot["spent"]
