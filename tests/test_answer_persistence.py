import asyncio

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.ai import AIResult
from app.collective_db import CollectiveResult as JudgeResponse
from app.peer_review import SYNTHESIS_SYSTEM
from test_reliability import council, snapshot, assert_terminal


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["expert", "judge"])
@pytest.mark.parametrize("stop", ["cancel", "repeat_cancel", "deadline"])
@pytest.mark.parametrize("boundary", ["read", "commit"])
async def test_received_answer_survives_cancellation(council, monkeypatch, phase, stop, boundary):
    orch, sid = council
    orch.ai.mode = "experts" if phase == "expert" else "success"
    # Allow the real four-generation/review SQLite setup to reach the target.
    # The barrier still holds the received answer past the real council deadline.
    orch.s.council_budget = 3 if stop == 'deadline' else 5
    received = False
    blocked = False
    entered, release = asyncio.Event(), asyncio.Event()
    original_generate = orch.ai.generate
    original_execute = AsyncSession.execute
    original_get = AsyncSession.get
    original_finish = orch._finish
    original_commit = AsyncSession.commit
    finish_raced = False

    async def generate(routes, settings, system, prompt, max_tokens):
        nonlocal received
        result = await original_generate(routes, settings, system, prompt, max_tokens)
        target = system == SYNTHESIS_SYSTEM if phase == 'judge' else (max_tokens == 512 and routes[0].provider == 'groq')
        if target:
            received = True
            result.text = '  received answer  '
            result.actual_provider, result.actual_model = 'actual-provider', 'actual-model'
            return result
        return result

    async def barrier():
        nonlocal blocked
        if received and not blocked:
            blocked = True
            entered.set()
            await release.wait()

    async def execute(db, statement, *args, **kwargs):
        if boundary == "read" and phase == "expert" and "expert_responses.expert_slot =" in str(statement):
            await barrier()
        return await original_execute(db, statement, *args, **kwargs)

    async def get(db, entity, *args, **kwargs):
        if boundary == "read" and phase == "judge" and entity is JudgeResponse:
            await barrier()
        return await original_get(db, entity, *args, **kwargs)

    async def commit(db):
        if boundary == "commit" and any(
            (getattr(row, 'text', None) or getattr(row, 'final_text', None)) == 'received answer' for row in db.dirty
        ):
            await barrier()
        return await original_commit(db)

    async def finish(*args):
        nonlocal finish_raced
        finish_raced |= blocked and not release.is_set()
        await original_finish(*args)

    monkeypatch.setattr(orch.ai, "generate", generate)
    monkeypatch.setattr(AsyncSession, "execute", execute)
    monkeypatch.setattr(AsyncSession, "get", get)
    monkeypatch.setattr(AsyncSession, "commit", commit)
    monkeypatch.setattr(orch, "_finish", finish)
    task = asyncio.create_task(orch.run(sid))
    try:
        async with asyncio.timeout(2):
            await entered.wait()
        if stop == "deadline":
            await asyncio.sleep(3.1)
        else:
            task.cancel()
            await asyncio.sleep(0.02)
            if stop == "repeat_cancel":
                task.cancel()
                await asyncio.sleep(0.02)
        release.set()
        if stop == "deadline":
            await asyncio.wait_for(task, 2)
        else:
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 2)
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    row, experts, judge = await snapshot(orch, sid)
    answer = judge if phase == "judge" else next(e for e in experts if e.expert_slot == "groq_expert")
    assert (answer.final_text if phase=='judge' else answer.text) == 'received answer'
    assert answer.actual_provider == 'actual-provider'
    assert answer.actual_model == 'actual-model'
    assert (answer.synthesis_status if phase=='judge' else answer.status) == 'succeeded'
    assert (answer.completed_at if phase=='judge' else answer.finished_at) is not None
    if phase=='expert':assert answer.duration_ms >= 0
    assert not finish_raced
    assert row.status == ("partial" if stop == "deadline" else "interrupted")
    if stop == "deadline":
        assert row.error_code == "deadline_exceeded"
    assert_terminal(orch, row, experts, judge)


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["expert", "judge"])
async def test_answer_persistence_timeout_is_drained(council, monkeypatch, phase):
    orch, sid = council
    orch.ai.mode = "success"
    # Time out only the targeted write, not preceding real SQLite transactions.
    orch.persistence_timeout = 2
    original_commit = AsyncSession.commit
    entered, stopped = asyncio.Event(), asyncio.Event()
    original_finish = orch._finish

    async def commit(db):
        target = next((row for row in db.dirty
                       if (getattr(row, 'synthesis_status', None) == 'succeeded' if phase=='judge'
                           else getattr(row, 'status', None) == 'succeeded')
                       and (isinstance(row, JudgeResponse) if phase == 'judge'
                            else getattr(row, 'expert_slot', None) == 'groq_expert')), None)
        if target is not None:
            entered.set()
            try:
                async with asyncio.timeout(0.05):
                    await asyncio.Event().wait()
            finally:
                stopped.set()
        await original_commit(db)

    async def finish(*args):
        assert stopped.is_set()
        await original_finish(*args)

    monkeypatch.setattr(AsyncSession, "commit", commit)
    monkeypatch.setattr(orch, "_finish", finish)
    await asyncio.wait_for(orch.run(sid), 2)
    assert entered.is_set() and stopped.is_set()
    row, experts, judge = await snapshot(orch, sid)
    answer = judge if phase == "judge" else next(e for e in experts if e.expert_slot == "groq_expert")
    assert (answer.synthesis_status if phase=='judge' else answer.status) == 'failed'
    assert (answer.final_text if phase=='judge' else answer.text) is None
    assert_terminal(orch, row, experts, judge)
