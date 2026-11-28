import asyncio

import pytest
from sqlalchemy import select

from app.budget import TokenBudgetManager
from app.collective_db import ReviewBatch, PeerReview
from app.peer_review import REVIEW_SYSTEM, SYNTHESIS_SYSTEM
from test_reliability import council, snapshot, assert_terminal


@pytest.mark.asyncio
@pytest.mark.parametrize('stage', ['generation', 'peer_review'])
async def test_local_cancel_does_not_stop_other_dispatches(council, monkeypatch, stage):
    orch, sid = council
    orch.ai.mode = 'success'
    original = orch.ai.generate
    entered, release = asyncio.Event(), asyncio.Event()
    seen, finished = set(), set()

    async def generate(routes, settings, system, prompt, output):
        current = 'peer_review' if system == REVIEW_SYSTEM else 'synthesis' if system == SYNTHESIS_SYSTEM else 'generation'
        provider = routes[0].provider
        if current == stage:
            seen.add(provider)
            if len(seen) == 4:
                entered.set()
            await release.wait()
            if provider == 'groq':
                raise asyncio.CancelledError
        result = await original(routes, settings, system, prompt, output)
        if current == stage:
            finished.add(provider)
        return result

    monkeypatch.setattr(orch.ai, 'generate', generate)
    task = asyncio.create_task(orch.run(sid))
    async with asyncio.timeout(3):
        await entered.wait()
        release.set()
        await task
    row, experts, result = await snapshot(orch, sid)
    assert len(finished) == 3
    assert row.status == 'partial'
    assert sum(e.status == 'succeeded' for e in experts) == (3 if stage == 'generation' else 4)
    async with orch.sessions() as db:
        batches = list((await db.scalars(select(ReviewBatch).where(ReviewBatch.session_id == sid))).all())
        reviews = list((await db.scalars(select(PeerReview).where(PeerReview.session_id == sid))).all())
    if stage == 'peer_review':
        assert sum(b.error_code == 'cancelled' for b in batches) == 1
        assert any(r.status == 'succeeded' for r in reviews)
    assert_terminal(orch, row, experts, result)


@pytest.mark.asyncio
async def test_local_synthesis_cancel_is_partial(council, monkeypatch):
    orch, sid = council
    orch.ai.mode = 'success'
    original = orch.ai.generate

    async def generate(routes, settings, system, prompt, output):
        if system == SYNTHESIS_SYSTEM:
            raise asyncio.CancelledError
        return await original(routes, settings, system, prompt, output)

    monkeypatch.setattr(orch.ai, 'generate', generate)
    await orch.run(sid)
    row, experts, result = await snapshot(orch, sid)
    assert row.status == 'partial'
    assert result.synthesis_status == 'failed'
    assert result.error_code == 'cancelled'
    assert not result.final_text
    assert_terminal(orch, row, experts, result)


@pytest.mark.asyncio
@pytest.mark.parametrize('stage', ['generation', 'peer_review', 'synthesis'])
async def test_received_result_survives_local_accounting_cancel(council, monkeypatch, stage):
    orch, sid = council
    orch.ai.mode = 'success'
    original = TokenBudgetManager.settle
    cancelled = False

    async def settle(self, reservation, actual_tokens=None):
        nonlocal cancelled
        current_stage = self._entry(reservation)[0]
        if current_stage == stage and not cancelled:
            cancelled = True
            raise asyncio.CancelledError
        await original(self, reservation, actual_tokens)

    monkeypatch.setattr(TokenBudgetManager, 'settle', settle)
    await orch.run(sid)
    row, experts, result = await snapshot(orch, sid)
    assert cancelled and row.status == 'partial'
    assert all(e.status == 'succeeded' and e.text for e in experts)
    async with orch.sessions() as db:
        batches = list((await db.scalars(select(ReviewBatch).where(ReviewBatch.session_id == sid))).all())
        reviews = list((await db.scalars(select(PeerReview).where(PeerReview.session_id == sid))).all())
    if stage == 'peer_review':
        assert all(b.status == 'succeeded' for b in batches)
        assert sum(r.status == 'succeeded' for r in reviews) == 12
    if stage == 'synthesis':
        assert result.synthesis_status == 'succeeded' and result.final_text
        assert result.error_code == 'cancelled'
    assert_terminal(orch, row, experts, result)


@pytest.mark.asyncio
@pytest.mark.parametrize('stage', ['generation', 'peer_review'])
async def test_owner_cancel_drains_all_children(council, monkeypatch, stage):
    orch, sid = council
    orch.ai.mode = 'success'
    original = orch.ai.generate
    entered = asyncio.Event()
    seen, stopped = set(), set()

    async def generate(routes, settings, system, prompt, output):
        current = 'peer_review' if system == REVIEW_SYSTEM else 'synthesis' if system == SYNTHESIS_SYSTEM else 'generation'
        if current == stage:
            provider = routes[0].provider
            seen.add(provider)
            if len(seen) == 4:
                entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.add(provider)
        return await original(routes, settings, system, prompt, output)

    monkeypatch.setattr(orch.ai, 'generate', generate)
    task = asyncio.create_task(orch.run(sid))
    async with asyncio.timeout(3):
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert stopped == seen and len(stopped) == 4
    row, experts, result = await snapshot(orch, sid)
    assert row.status == 'interrupted'
    assert_terminal(orch, row, experts, result)
