import asyncio
import logging

import pytest
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.ai import AIResult
from test_reliability import council, snapshot, assert_terminal


@pytest.mark.asyncio
async def test_database_error_not_hidden_by_council_deadline(council, monkeypatch, caplog):
    orch, sid = council
    orch.s.council_budget = 0.8
    original = AsyncSession.execute
    failure = SQLAlchemyError("original expert database failure")
    blocked_tasks = []
    stopped_tasks = []

    async def generate(routes, settings, system, prompt, max_tokens):
        blocked_tasks.append(asyncio.current_task())
        orch.ai.entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped_tasks.append(asyncio.current_task())

    async def execute(db, *args, **kwargs):
        if asyncio.current_task().get_name() == f"{sid}-groq_expert":
            # Fail a real DB boundary only once a sibling is blocked in AI work.
            await orch.ai.entered.wait()
            raise failure
        return await original(db, *args, **kwargs)

    monkeypatch.setattr(orch.ai, "generate", generate)
    monkeypatch.setattr(AsyncSession, "execute", execute)
    with caplog.at_level(logging.ERROR, logger="council"):
        async with asyncio.timeout(3):
            await orch.run(sid)

    row, experts, judge = await snapshot(orch, sid)
    assert row.error_code == "internal_error"
    assert row.status == "failed"
    assert any(record.exc_info and record.exc_info[1] is failure
               for record in caplog.records)
    assert blocked_tasks
    assert set(stopped_tasks) == set(blocked_tasks)
    assert all(task.done() for task in blocked_tasks)
    assert all(child.error_code == 'internal_error' for child in [*experts, judge])
    assert_terminal(orch, row, experts, judge)


@pytest.mark.asyncio
async def test_self_cancel_does_not_cancel_blocked_siblings(council, monkeypatch):
    orch, sid = council
    cancelled = asyncio.Event()
    sibling_entered = asyncio.Event()
    release = asyncio.Event()
    siblings = []

    async def generate(routes, settings, system, prompt, max_tokens):
        provider = routes[0].provider
        if max_tokens == 512 and provider == "groq":
            cancelled.set()
            raise asyncio.CancelledError
        if max_tokens == 512:
            siblings.append(asyncio.current_task())
            sibling_entered.set()
            await release.wait()
        return AIResult("saved-" + provider, provider, routes[0].model)

    monkeypatch.setattr(orch.ai, "generate", generate)
    task = asyncio.create_task(orch.run(sid), name=f"{sid}-owner")
    try:
        async with asyncio.timeout(3):
            await cancelled.wait()
            await sibling_entered.wait()
            await asyncio.sleep(0)
            assert not task.done()
            assert all(not child.done() for child in siblings)
            release.set()
            await task
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    row, experts, judge = await snapshot(orch, sid)
    assert row.status == "partial"
    assert row.error_code == 'insufficient_coverage'
    failed = next(e for e in experts if e.expert_slot == "groq_expert")
    assert failed.error_code == "cancelled"
    assert sum(e.status == 'succeeded' for e in experts) == 3
    assert judge.synthesis_status == 'skipped'  # Equal remaining scores cannot invent a winner.
    assert_terminal(orch, row, experts, judge)
