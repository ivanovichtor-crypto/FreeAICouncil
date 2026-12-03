import asyncio

import pytest

from app.budget import BudgetError, InputEstimate, TokenBudgetManager, estimate_input
from app.config import ModelCapabilities


def cap(context=1000, output=500):
    return ModelCapabilities(canonical_model_id='fixture', context_window=context,
                             max_output_tokens=output, source='test fixture only')


def manager(total=1000, reserve=200, stages=None):
    return TokenBudgetManager(total, stages or dict(generation=1000, peer_review=1000, synthesis=1000),
                              reserve, safety_margin=0)


async def allocate(m, stage='generation', tokens=100, capabilities=None):
    return await m.reserve(stage, InputEstimate(tokens // 2, 'test evidence'),
                           tokens - tokens // 2, capabilities or cap())


@pytest.mark.asyncio
async def test_atomic_reserve_and_synthesis_protection():
    m = manager(total=500)
    results = await asyncio.gather(*(allocate(m) for _ in range(10)), return_exceptions=True)
    assert sum(not isinstance(r, Exception) for r in results) == 3
    assert all(isinstance(r, BudgetError) for r in results if isinstance(r, Exception))
    r = await allocate(m, 'synthesis', 200)
    await m.mark_sent(r)
    await m.settle(r, 200)
    assert (await m.snapshot())['available'] == 0


@pytest.mark.asyncio
async def test_active_synthesis_does_not_free_protection_before_release():
    m = manager(total=500)
    s = await allocate(m, 'synthesis', 200)
    await allocate(m, tokens=300)
    with pytest.raises(BudgetError):
        await allocate(m, tokens=100)
    await m.release(s)
    with pytest.raises(BudgetError):
        await allocate(m, tokens=100)


@pytest.mark.asyncio
async def test_stage_budget():
    m = manager(stages=dict(generation=100, peer_review=100, synthesis=500))
    await allocate(m)
    with pytest.raises(BudgetError, match='stage'):
        await allocate(m)
    await allocate(m, 'peer_review')


@pytest.mark.asyncio
async def test_total_without_reserve():
    m = manager(total=100, reserve=0)
    await allocate(m)
    with pytest.raises(BudgetError, match='session'):
        await allocate(m)


@pytest.mark.asyncio
async def test_settle_release_and_foreign_reservation():
    m = manager()
    r = await allocate(m)
    with pytest.raises(BudgetError):
        await manager().release(r)
    await m.release(r)
    for method in (m.release, m.settle, m.mark_sent):
        with pytest.raises(BudgetError):
            await method(r)
    r = await allocate(m)
    await m.mark_sent(r)
    with pytest.raises(BudgetError):
        await m.release(r)
    with pytest.raises(BudgetError):
        await m.mark_sent(r)
    await m.settle(r, 25)
    with pytest.raises(BudgetError):
        await m.settle(r, 25)
    assert (await m.snapshot())['spent']['generation'] == 25


@pytest.mark.asyncio
async def test_unknown_usage_charged_and_overrun_blocks():
    m = manager(total=300, reserve=0)
    async with m.attempt('generation', InputEstimate(50, 'fixture'), 50, cap()) as r:
        await m.mark_sent(r)
    assert (await m.snapshot())['spent']['generation'] == 100
    r = await allocate(m)
    await m.mark_sent(r)
    await m.settle(r, 400)
    state = await m.snapshot()
    assert state['available'] == 0 and state['overrun'] == 200
    with pytest.raises(BudgetError):
        await allocate(m)


@pytest.mark.asyncio
@pytest.mark.parametrize('sent', [False, True])
async def test_cancellation_cleanup(sent):
    m = manager()
    ready = asyncio.Event()
    async def work():
        async with m.attempt('generation', InputEstimate(50, 'fixture'), 50, cap()) as r:
            if sent:
                await m.mark_sent(r)
            ready.set()
            await asyncio.Event().wait()
    task = asyncio.create_task(work())
    await ready.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    state = await m.snapshot()
    assert state['spent']['generation'] == (100 if sent else 0)
    assert state['committed'] == state['spent']


@pytest.mark.asyncio
async def test_repeated_cancel_during_cleanup():
    m = manager()
    entered, cleaning, resume = asyncio.Event(), asyncio.Event(), asyncio.Event()
    original = m._finalize
    async def delayed(r):
        cleaning.set()
        await resume.wait()
        await original(r)
    m._finalize = delayed
    async def work():
        async with m.attempt('generation', InputEstimate(50, 'fixture'), 50, cap()) as r:
            await m.mark_sent(r)
            entered.set()
            await asyncio.Event().wait()
    t = asyncio.create_task(work())
    await entered.wait()
    t.cancel()
    await cleaning.wait()
    t.cancel()
    resume.set()
    with pytest.raises(asyncio.CancelledError):
        await t
    assert (await m.snapshot())['spent']['generation'] == 100


@pytest.mark.asyncio
async def test_failure_after_send_conservatively_charged():
    m = manager()
    with pytest.raises(RuntimeError):
        async with m.attempt('generation', InputEstimate(50, 'fixture'), 50, cap()) as r:
            await m.mark_sent(r)
            raise RuntimeError('offline')
    assert (await m.snapshot())['spent']['generation'] == 100


@pytest.mark.asyncio
async def test_pre_dispatch_cancel_fallback_keeps_release_semantics(monkeypatch):
    m = manager()
    original = m._release_pre_dispatch
    calls = []

    async def flaky(reservation):
        calls.append(reservation)
        if len(calls) == 1:
            raise RuntimeError('release cleanup failed')
        await original(reservation)

    monkeypatch.setattr(m, '_release_pre_dispatch', flaky)
    cancellation = asyncio.CancelledError()
    cancellation._budget_pre_dispatch = True

    async def work():
        async with m.attempt('generation', InputEstimate(50, 'fixture'), 50, cap()) as reservation:
            await m.mark_sent(reservation)
            raise cancellation

    task = asyncio.create_task(work())
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(calls) == 2
    state = await m.snapshot()
    assert state['spent']['generation'] == 0
    assert state['committed'] == state['spent']


@pytest.mark.asyncio
async def test_record_usage_keeps_cancellation_and_write_error_diagnosable(monkeypatch, caplog):
    m = manager()
    reservation = await allocate(m)
    await m.mark_sent(reservation)
    started = asyncio.Event()
    allow_record = asyncio.Event()
    record_started = asyncio.Event()
    original = m.record_usage

    async def record(res, tokens):
        started.set()
        await allow_record.wait()
        record_started.set()
        await original(res, tokens)

    monkeypatch.setattr(m, 'record_usage', record)
    task = asyncio.create_task(m.record_usage(reservation, 7))
    try:
        await started.wait()
        await m._lock.acquire()
        allow_record.set()
        await record_started.wait()
        for _ in range(5):
            await asyncio.sleep(0)
        # Force the owned write to fail only after cancellation is pending.
        m._entries[reservation.id][2] = 'settled'
        task.cancel()
        await asyncio.sleep(0)
    finally:
        if m._lock.locked():
            m._lock.release()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 2)
    assert any(
        'usage recording failed while cancellation was pending' in record.message
        for record in caplog.records
    )


@pytest.mark.asyncio
async def test_release_before_dispatch_keeps_cancellation_and_error_diagnosable(monkeypatch, caplog):
    m = manager()
    reservation = await allocate(m)
    await m.mark_sent(reservation)
    entered = asyncio.Event()
    allow_release = asyncio.Event()
    release_started = asyncio.Event()
    original_run_cleanup = m._run_cleanup

    async def run_cleanup(operation):
        entered.set()
        await allow_release.wait()
        release_started.set()
        return await original_run_cleanup(operation)

    monkeypatch.setattr(m, '_run_cleanup', run_cleanup)
    task = asyncio.create_task(m.release_before_dispatch(reservation))
    try:
        await entered.wait()
        await m._lock.acquire()
        allow_release.set()
        await release_started.wait()
        for _ in range(5):
            await asyncio.sleep(0)
        # Force the owned release to fail only after cancellation is pending.
        m._entries[reservation.id][2] = 'settled'
        task.cancel()
        await asyncio.sleep(0)
    finally:
        if m._lock.locked():
            m._lock.release()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 2)
    matching = [
        record for record in caplog.records
        if 'pre-dispatch release failed while cancellation was pending' in record.message
    ]
    assert matching and matching[0].exc_info is not None
    with pytest.raises(BudgetError, match='only an active reservation'):
        await m.release_before_dispatch(reservation)


@pytest.mark.asyncio
async def test_recorded_usage_is_used_by_settlement_and_cleanup():
    m = manager()
    r = await allocate(m)
    await m.mark_sent(r)
    await m.record_usage(r, 25)
    await m.settle(r)
    assert (await m.snapshot())['spent']['generation'] == 25

    with pytest.raises(RuntimeError):
        async with m.attempt('generation', InputEstimate(50, 'test evidence'),
                             50, cap()) as r:
            await m.mark_sent(r)
            await m.record_usage(r, 30)
            raise RuntimeError('offline')
    assert (await m.snapshot())['spent']['generation'] == 55


@pytest.mark.asyncio
async def test_cleanup_failure_does_not_mask_body_and_uses_fallback():
    m = manager()
    async def fail(_reservation):
        raise RuntimeError('cleanup-failed')
    m._finalize = fail
    with pytest.raises(RuntimeError, match='body-failed'):
        async with m.attempt('generation', InputEstimate(50, 'fixture'), 50, cap()) as r:
            await m.mark_sent(r)
            raise RuntimeError('body-failed')
    state = await m.snapshot()
    assert state['spent']['generation'] == 100
    assert state['committed'] == state['spent']


@pytest.mark.asyncio
async def test_cleanup_failure_without_body_is_reported_after_fallback():
    m = manager()
    async def fail(_reservation):
        raise RuntimeError('cleanup-failed')
    m._finalize = fail
    with pytest.raises(RuntimeError, match='cleanup-failed'):
        async with m.attempt('generation', InputEstimate(50, 'fixture'), 50, cap()) as r:
            await m.mark_sent(r)
    state = await m.snapshot()
    assert state['spent']['generation'] == 100
    assert state['committed'] == state['spent']


@pytest.mark.asyncio
async def test_each_fallback_window_and_unknown_capacity():
    m = manager()
    estimate = InputEstimate(100, 'fixture')
    r = await m.reserve('generation', estimate, 100, cap())
    await m.release(r)
    for c in (cap(150, 100), None, ModelCapabilities(canonical_model_id='unknown', source='fixture')):
        with pytest.raises(BudgetError):
            await m.reserve('generation', estimate, 100, c)
    with pytest.raises(BudgetError, match='output'):
        await m.reserve('generation', estimate, 100, cap(1000, 50))
    assert (await m.snapshot())['available'] == 1000


@pytest.mark.asyncio
async def test_safety_margin_context_and_budget():
    m = TokenBudgetManager(1000, dict.fromkeys(('generation', 'peer_review', 'synthesis'), 1000), 100,
                           safety_margin=20)
    with pytest.raises(BudgetError, match='context'):
        await m.reserve('generation', InputEstimate(100, 'fixture'), 100, cap(210, 100))
    await m.reserve('generation', InputEstimate(100, 'fixture'), 100, cap(220, 100))
    assert (await m.snapshot())['available'] == 780


def test_utf8_estimate_and_verified_tokenizer():
    text = 'Русский код: print("Привет")'
    e = estimate_input('system', text, framing_tokens=10, source='route-specific byte/framing evidence')
    assert e.tokens == len(('system' + text).encode('utf-8')) + 10
    assert e.approximate
    t = estimate_input('a', 'b', framing_tokens=2, source='verified tokenizer fixture', tokenizer=lambda text: 3)
    assert t.tokens == 8 and not t.approximate
    with pytest.raises(BudgetError):
        estimate_input('a', text, framing_tokens=0, source=' ')


@pytest.mark.parametrize('value', [True, -1, 1.5, '10'])
def test_strict_numbers(value):
    with pytest.raises(BudgetError):
        InputEstimate(value, 'fixture')
    with pytest.raises(BudgetError):
        manager(total=value)


@pytest.mark.asyncio
@pytest.mark.parametrize('value', [True, -1, 1.5, '10'])
async def test_invalid_settlement_does_not_consume_reservation(value):
    m = manager()
    r = await allocate(m)
    await m.mark_sent(r)
    with pytest.raises(BudgetError):
        await m.settle(r, value)
    await m.settle(r)
    assert (await m.snapshot())['spent']['generation'] == 100
