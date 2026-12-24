import asyncio
import logging
import time

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select
from sqlalchemy.exc import OperationalError

from app.config import Settings
from app.db import CouncilSession, ExpertResponse, JudgeResponse
from app.main import TaskManager, create_app
from app.orchestrator import Orchestrator
from collective_fakes import configured
from test_reliability import council, snapshot, assert_terminal


@pytest.mark.asyncio
async def test_failed_failure_write_is_not_discarded(council, monkeypatch):
    orch, sid = council
    orch.ai.mode = "all_fail"

    async def broken(*args):
        raise OperationalError("test", {}, Exception("storage unavailable"))

    monkeypatch.setattr(orch, "_expert_fail", broken)
    await orch.run(sid)
    row, experts, judge = await snapshot(orch, sid)
    assert row.status == "failed"
    assert row.error_code == "internal_error"
    assert_terminal(orch, row, experts, judge)


@pytest.mark.asyncio
async def test_finalization_failure_is_logged(caplog):
    manager = TaskManager(1)

    async def broken():
        raise RuntimeError("finalization failed")

    with caplog.at_level(logging.ERROR, logger="tasks"):
        manager.register("test", broken())
        await asyncio.sleep(0)
        await asyncio.sleep(0)
    assert "council task failed session=test" in caplog.text
    assert "finalization failed" in caplog.text
    assert not manager.tasks


@pytest.mark.asyncio
@pytest.mark.parametrize("reject", ["shutdown", "cancel"])
async def test_registration_failure_settles_committed_session(tmp_path, monkeypatch, reject):
    settings = configured(database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db")
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        original = app.state.manager.register

        def register(sid, coro):
            if reject == "cancel":
                coro.close()
                raise asyncio.CancelledError
            app.state.manager.stopping = True
            original(sid, coro)

        monkeypatch.setattr(app.state.manager, "register", register)
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1:8000") as c:
            if reject == "cancel":
                # Exercise cancellation propagation at the endpoint boundary;
                # BaseHTTPMiddleware translates a self-cancelled child to No response returned.
                from fastapi import Response
                from app.schemas import CouncilIn
                endpoint = next(r.endpoint for r in app.routes
                                if getattr(r, "path", None) == "/api/council"
                                and "POST" in getattr(r, "methods", set()))
                with pytest.raises(asyncio.CancelledError):
                    await endpoint(CouncilIn(question="Q"), Response())
            else:
                response = await c.post("/api/council", json={"question": "Q"})
                assert response.status_code == 503
        async with app.state.sessions() as db:
            row = (await db.scalars(select(CouncilSession))).one()
            assert row.status == ("interrupted" if reject == "cancel" else "failed")
            experts = list((await db.scalars(select(ExpertResponse))).all())
            from app.collective_db import CollectiveResult, PeerReview
            result = await db.get(CollectiveResult,row.id)
            assert all(x.status == 'skipped' for x in experts)
            assert result.synthesis_status == 'skipped'
            assert all(x.status=='skipped' for x in (await db.scalars(select(PeerReview))).all())
            assert await db.get(JudgeResponse,row.id) is None
        assert app.state.manager.reserved == 0
        assert not app.state.manager.tasks


@pytest.mark.asyncio
async def test_shutdown_cancels_task_before_first_step(tmp_path):
    settings = Settings(_env_file=None, database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
                        shutdown_grace=0)
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        async with app.state.sessions() as db:
            db.add(CouncilSession(id="not-started", question="Q", min_success=2))
            db.add(ExpertResponse(session_id="not-started", expert_slot="test",
                                  requested_provider="test", requested_model="test"))
            db.add(JudgeResponse(session_id="not-started", requested_provider="test",
                                 requested_model="test", status="pending"))
            await db.commit()
        orch = Orchestrator(settings, app.state.sessions, app.state.ai, app.state.ai_sem)
        app.state.manager.register("not-started", orch.run("not-started"))
        app.state.manager.tasks["not-started"].cancel()
    async with app.state.sessions() as db:
        row = await db.get(CouncilSession, "not-started")
        assert row.status == "interrupted"
        assert (await db.get(JudgeResponse, row.id)).status == "skipped"
    await app.state.engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["experts", "judge"])
async def test_deadline_without_results_or_during_judge(
    council, phase, monkeypatch
):
    orch, sid = council
    orch.s.council_budget = 1.0 if phase == "judge" else 0.3
    orch.ai.mode = phase
    if phase == "experts":
        orch.sem = asyncio.Semaphore(0)
        await orch.run(sid)
    else:
        loop = asyncio.get_running_loop()
        original_loop_time = loop.time
        start_time = original_loop_time()
        clock = {"now": start_time}
        monkeypatch.setattr(loop, "time", lambda: clock["now"])

        async def advance_clock_after_judge_entered():
            await orch.ai.judge_entered.wait()
            clock["now"] += orch.s.council_budget + 1.0

        advancer = asyncio.create_task(advance_clock_after_judge_entered())
        try:
            await orch.run(sid)
        finally:
            advancer.cancel()
            await asyncio.gather(advancer, return_exceptions=True)
            monkeypatch.setattr(loop, "time", original_loop_time)
        assert clock["now"] > start_time
    if phase == "judge":
        assert orch.ai.judge_entered.is_set(), "Deadline must occur during synthesis"
    row, experts, judge = await snapshot(orch, sid)
    assert row.error_code == "deadline_exceeded"
    assert row.status == ("failed" if phase == "experts" else "partial")
    assert_terminal(orch, row, experts, judge)


@pytest.mark.asyncio
async def test_repeated_cancel_during_finalization(council, monkeypatch):
    orch, sid = council
    original = orch._finish
    entered, release = asyncio.Event(), asyncio.Event()

    async def delayed(*args):
        entered.set()
        await release.wait()
        await original(*args)

    monkeypatch.setattr(orch, "_finish", delayed)
    task = asyncio.create_task(orch.run(sid))
    await orch.ai.entered.wait()
    task.cancel()
    await entered.wait()
    task.cancel()
    await asyncio.sleep(0)
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    row, experts, judge = await snapshot(orch, sid)
    assert row.status == "interrupted"
    assert_terminal(orch, row, experts, judge)


@pytest.mark.asyncio
async def test_terminal_session_is_not_restarted(council):
    orch, sid = council
    orch.ai.mode = "success"
    await orch.run(sid)
    row, _, _ = await snapshot(orch, sid)
    calls = list(orch.ai.calls)
    await orch.run(sid)
    after, experts, judge = await snapshot(orch, sid)
    assert after.finished_at == row.finished_at
    assert orch.ai.calls == calls
    assert_terminal(orch, after, experts, judge)


@pytest.mark.asyncio
async def test_no_routes(council, monkeypatch):
    orch, sid = council
    monkeypatch.setattr(Settings, "available_routes", lambda self, slot: ())
    await orch.run(sid)
    row, experts, judge = await snapshot(orch, sid)
    assert row.status == "failed"
    assert all(e.error_code == "route_evidence_unavailable" for e in experts)
    assert not orch.ai.calls
    assert_terminal(orch, row, experts, judge)


@pytest.mark.asyncio
async def test_expert_setup_failure(council, monkeypatch):
    from sqlalchemy.ext.asyncio import AsyncSession
    orch, sid = council
    original = AsyncSession.execute
    orch.ai.mode = "success"
    failed = False

    async def execute(self, statement, *args, **kwargs):
        nonlocal failed
        if not failed and "expert_responses.expert_slot =" in str(statement):
            failed = True
            raise OperationalError("test", {}, Exception("setup failed"))
        return await original(self, statement, *args, **kwargs)

    monkeypatch.setattr(AsyncSession, "execute", execute)
    await orch.run(sid)
    row, experts, judge = await snapshot(orch, sid)
    assert failed
    assert row.error_code == "internal_error"
    assert_terminal(orch, row, experts, judge)


@pytest.mark.asyncio
async def test_expired_budget_does_not_start_ai(council):
    orch, sid = council
    orch.s.expert_budget = 0
    await orch.run(sid)
    row, experts, judge = await snapshot(orch, sid)
    assert row.status == "failed"
    assert not orch.ai.calls
    assert judge.completed_at is not None
    assert_terminal(orch, row, experts, judge)


@pytest.mark.asyncio
async def test_await_owned_drains_after_repeated_cancellation():
    started, release, heartbeat = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def owned():
        started.set()
        await release.wait()

    async def beat():
        # Five yields are enough to prove the drain loop is not a tight spin.
        for _ in range(5):
            await asyncio.sleep(0)
        heartbeat.set()

    owned_task = asyncio.create_task(owned(), name="owned-test")
    drain = asyncio.create_task(Orchestrator._await_owned(owned_task), name="drain-test")
    await started.wait()
    beat_task = asyncio.create_task(beat(), name="beat-test")
    for _ in range(3):
        drain.cancel()
        await asyncio.sleep(0)
    async with asyncio.timeout(1):
        await heartbeat.wait()
    assert not drain.done()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await drain
    assert owned_task.done() and not owned_task.cancelled()
    await asyncio.gather(beat_task, return_exceptions=True)
