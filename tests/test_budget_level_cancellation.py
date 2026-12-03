import asyncio

import anyio
import pytest

from app.budget import InputEstimate, TokenBudgetManager
from app.config import ModelCapabilities


@pytest.mark.asyncio
async def test_cleanup_under_level_cancellation_waits_without_spinning(monkeypatch):
    manager = TokenBudgetManager(1000, dict.fromkeys(('generation', 'peer_review', 'synthesis'), 1000), 0, safety_margin=0)
    capability = ModelCapabilities(canonical_model_id='fixture', context_window=1000,
                                   max_output_tokens=500, source='test fixture')
    entered, cleanup_started, release_cleanup = asyncio.Event(), asyncio.Event(), asyncio.Event()
    original_finalize = manager._finalize
    original_shield = asyncio.shield
    shield_calls = 0

    async def finalize(reservation):
        cleanup_started.set()
        await release_cleanup.wait()
        await original_finalize(reservation)

    def shield(task):
        nonlocal shield_calls
        shield_calls += 1
        return original_shield(task)

    monkeypatch.setattr(manager, '_finalize', finalize)
    monkeypatch.setattr(asyncio, 'shield', shield)
    scope_result = []

    async def work():
        with anyio.CancelScope() as scope:
            async with manager.attempt('generation', InputEstimate(50, 'fixture'), 50, capability):
                entered.set()
                scope.cancel()
                await anyio.sleep(0)
            scope_result.append('unexpected continuation')
        scope_result.append(scope.cancelled_caught)

    task = asyncio.create_task(work())
    try:
        await entered.wait()
        await cleanup_started.wait()
        # Repeated event-loop checkpoints expose level cancellation without using
        # a timing-dependent threshold or leaving the owner blocked indefinitely.
        for _ in range(20):
            await asyncio.sleep(0)
        assert not task.done()
        assert shield_calls <= 3, f'cleanup retried shield {shield_calls} times while blocked'
    finally:
        release_cleanup.set()
        await asyncio.gather(task, return_exceptions=True)
    assert scope_result == [True]
    snapshot = await manager.snapshot()
    assert snapshot['committed'] == snapshot['spent']
    assert snapshot['spent']['generation'] == 0


@pytest.mark.asyncio
async def test_scope_cancelled_during_cleanup_wins_over_body_error():
    manager = TokenBudgetManager(1000, dict.fromkeys(('generation', 'peer_review', 'synthesis'), 1000), 0, safety_margin=0)
    capability = ModelCapabilities(canonical_model_id='fixture', context_window=1000,
                                   max_output_tokens=500, source='test fixture')
    cleaning, release = asyncio.Event(), asyncio.Event()
    original_finalize = manager._finalize
    state = {}

    async def finalize(reservation):
        cleaning.set()
        await release.wait()
        await original_finalize(reservation)

    manager._finalize = finalize

    async def work():
        with anyio.CancelScope() as scope:
            state['scope'] = scope
            async with manager.attempt('generation', InputEstimate(50, 'fixture'), 50, capability) as reservation:
                await manager.mark_sent(reservation)
                raise RuntimeError('body failure')
        state['caught'] = scope.cancelled_caught

    task = asyncio.create_task(work())
    try:
        await cleaning.wait()
        state['scope'].cancel()
        release.set()
        await task
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
    assert state['caught']
    snapshot = await manager.snapshot()
    assert snapshot['spent']['generation'] == 100
    assert snapshot['committed'] == snapshot['spent']


@pytest.mark.asyncio
async def test_cleanup_error_does_not_mask_cancellation():
    manager = TokenBudgetManager(1000, dict.fromkeys(('generation', 'peer_review', 'synthesis'), 1000), 0, safety_margin=0)
    capability = ModelCapabilities(canonical_model_id='fixture', context_window=1000,
                                   max_output_tokens=500, source='test fixture')
    entered = asyncio.Event()

    async def fail(_reservation):
        raise RuntimeError('cleanup-failed')

    manager._finalize = fail

    async def work():
        async with manager.attempt('generation', InputEstimate(50, 'fixture'), 50, capability) as reservation:
            await manager.mark_sent(reservation)
            entered.set()
            await asyncio.Event().wait()

    task = asyncio.create_task(work())
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    snapshot = await manager.snapshot()
    assert snapshot['spent']['generation'] == 100
    assert snapshot['committed'] == snapshot['spent']


@pytest.mark.asyncio
async def test_scope_cancelled_during_cleanup_preserves_body_error_context():
    manager = TokenBudgetManager(1000, dict.fromkeys(('generation', 'peer_review', 'synthesis'), 1000), 0, safety_margin=0)
    capability = ModelCapabilities(canonical_model_id='fixture', context_window=1000,
                                   max_output_tokens=500, source='test fixture')
    cleaning, release = asyncio.Event(), asyncio.Event()
    original_finalize = manager._finalize
    state = {}

    async def finalize(reservation):
        cleaning.set()
        await release.wait()
        await original_finalize(reservation)

    manager._finalize = finalize

    async def work():
        with anyio.CancelScope() as scope:
            state['scope'] = scope
            try:
                async with manager.attempt('generation', InputEstimate(50, 'fixture'), 50, capability) as reservation:
                    await manager.mark_sent(reservation)
                    raise RuntimeError('body failure')
            except asyncio.CancelledError as exc:
                state['context'] = exc.__context__
                state['suppress_context'] = exc.__suppress_context__
                raise
        state['caught'] = scope.cancelled_caught

    task = asyncio.create_task(work())
    try:
        await cleaning.wait()
        state['scope'].cancel()
        release.set()
        await task
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
    assert state['caught']
    assert isinstance(state['context'], RuntimeError)
    assert state['context'].args == ('body failure',)
    assert not state['suppress_context']
    snapshot = await manager.snapshot()
    assert snapshot['spent']['generation'] == 100
    assert snapshot['committed'] == snapshot['spent']


@pytest.mark.asyncio
@pytest.mark.parametrize('sent', [False, True])
async def test_scope_cancelled_during_cleanup_is_not_lost(sent):
    manager = TokenBudgetManager(1000, dict.fromkeys(('generation', 'peer_review', 'synthesis'), 1000), 0, safety_margin=0)
    capability = ModelCapabilities(canonical_model_id='fixture', context_window=1000,
                                   max_output_tokens=500, source='test fixture')
    cleaning, release = asyncio.Event(), asyncio.Event()
    original_finalize = manager._finalize
    state = {}

    async def finalize(reservation):
        cleaning.set()
        await release.wait()
        await original_finalize(reservation)

    manager._finalize = finalize

    async def work():
        with anyio.CancelScope() as scope:
            state['scope'] = scope
            async with manager.attempt('generation', InputEstimate(50, 'fixture'), 50, capability) as reservation:
                if sent:
                    await manager.mark_sent(reservation)
            state['continued'] = True
        state['caught'] = scope.cancelled_caught

    task = asyncio.create_task(work())
    try:
        await cleaning.wait()
        state['scope'].cancel()
        release.set()
        await task
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
    assert state.get('continued') is None
    assert state['caught']
    snapshot = await manager.snapshot()
    assert snapshot['spent']['generation'] == (100 if sent else 0)
    assert snapshot['committed'] == snapshot['spent']
