import logging

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine

from app.config import Settings
from app.db import CouncilSession, ExpertResponse, JudgeResponse
from app.main import create_app
from app.orchestrator import Orchestrator


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_count", [1, 2])
async def test_shutdown_continues_after_finalization_failure(
    tmp_path, monkeypatch, caplog, failure_count
):
    class AI:
        closed = False

        async def close(self):
            self.closed = True

    ai = AI()
    settings = Settings(
        _env_file=None, database_url=f"sqlite+aiosqlite:///{tmp_path}/shutdown.db"
    )
    app = create_app(settings, ai_client=ai)
    calls, failures, disposed = [], [], []
    original_settle = Orchestrator._settle
    original_dispose = AsyncEngine.dispose

    async def settle(self, sid, *args):
        calls.append(sid)
        if len(calls) <= failure_count:
            error = RuntimeError(f"finalization unavailable: {sid}")
            failures.append(error)
            raise error
        await original_settle(self, sid, *args)

    async def dispose(self, *args, **kwargs):
        try:
            await original_dispose(self, *args, **kwargs)
        finally:
            disposed.append(self)

    monkeypatch.setattr(Orchestrator, "_settle", settle)
    monkeypatch.setattr(AsyncEngine, "dispose", dispose)
    with caplog.at_level(logging.ERROR), pytest.raises(Exception) as caught:
        async with app.router.lifespan_context(app):
            async with app.state.sessions() as db:
                for sid in ("first", "second"):
                    db.add(CouncilSession(id=sid, question="Q", min_success=2,
                                          status="running", phase="experts"))
                    db.add(ExpertResponse(session_id=sid, expert_slot="test",
                                          requested_provider="test", requested_model="test",
                                          status="running"))
                    db.add(JudgeResponse(session_id=sid, requested_provider="test",
                                         requested_model="test", status="pending"))
                await db.commit()

    assert len(calls) == 2
    assert set(calls) == {"first", "second"}
    assert isinstance(caught.value, ExceptionGroup)
    assert caught.value.exceptions == tuple(failures)
    for error in failures:
        assert any(record.exc_info and record.exc_info[1] is error
                   and calls[failures.index(error)] in record.getMessage()
                   for record in caplog.records)
    assert ai.closed
    assert disposed == [app.state.engine]
    assert not app.state.ready
    assert not app.state.manager.tasks
    # A disposed engine can reconnect; inspect the actual committed states.
    try:
        async with app.state.sessions() as db:
            for index, sid in enumerate(calls):
                row = await db.get(CouncilSession, sid)
                expert = (await db.execute(
                    select(ExpertResponse).where(
                        ExpertResponse.session_id == sid
                    )
                )).scalar_one()
                judge = await db.get(JudgeResponse, sid)
                if index < failure_count:
                    assert (row.status, expert.status, judge.status) == (
                        "running", "running", "pending"
                    )
                else:
                    assert (row.status, row.phase, row.error_code) == (
                        "interrupted", "finished", "process_interrupted"
                    )
                    assert (expert.status, judge.status) == ("failed", "skipped")
                    assert expert.error_code == judge.error_code == "process_interrupted"
    finally:
        await app.state.engine.dispose()
