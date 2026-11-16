import asyncio
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
import pytest_asyncio
from sqlalchemy import select

from app.ai import AIResult, AIError
from app.config import Settings
from app.db import (init_db, CouncilSession, ExpertResponse, JudgeResponse,
                    elapsed_ms, utcnow)
from app.main import create_app
from app.orchestrator import Orchestrator


class ControlledAI:
    def __init__(self):
        self.calls = []
        self.active = 0
        self.entered = asyncio.Event()
        self.judge_entered = asyncio.Event()
        self.release = asyncio.Event()
        self.mode = "experts"

    async def generate(self, routes, settings, system, prompt, max_tokens):
        name = routes[0].provider
        self.calls.append((name, max_tokens))
        self.active += 1
        try:
            if max_tokens == 1024:
                self.judge_entered.set()
                if self.mode == "judge_error":
                    raise RuntimeError("judge bug")
                if self.mode == "judge":
                    await self.release.wait()
            elif name != "groq" and self.mode == "experts":
                self.entered.set()
                await self.release.wait()
            elif name == "groq" and self.mode == "self_cancel":
                raise asyncio.CancelledError
            elif self.mode == "all_fail":
                raise AIError("provider_unavailable", "test failure")
            return AIResult("saved-" + name, name, routes[0].model)
        finally:
            self.active -= 1

    async def close(self):
        pass


@pytest_asyncio.fixture
async def council(tmp_path):
    s = Settings(_env_file=None,
                 database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
                 groq_api_key="test", openrouter_api_key="test",
                 cloudflare_api_token="test", cloudflare_account_id="test",
                 zai_api_key="test", council_budget=5)
    engine, sessions = await init_db(s.database_url)
    sid = str(uuid4())
    async with sessions() as db:
        db.add(CouncilSession(id=sid, question="Q", min_success=2))
        for slot in s.experts:
            db.add(ExpertResponse(session_id=sid, expert_slot=slot.name,
                                 requested_provider=slot.provider,
                                 requested_model=slot.model))
        db.add(JudgeResponse(session_id=sid, requested_provider=s.judge.provider,
                             requested_model=s.judge.model, status="pending"))
        await db.commit()
    ai = ControlledAI()
    orch = Orchestrator(s, sessions, ai, asyncio.Semaphore(3))
    yield orch, sid
    await engine.dispose()


async def snapshot(orch, sid):
    async with orch.sessions() as db:
        row = await db.get(CouncilSession, sid)
        experts = list((await db.execute(select(ExpertResponse).where(
            ExpertResponse.session_id == sid))).scalars())
        judge = await db.get(JudgeResponse, sid)
        return row, experts, judge


async def saved_expert(orch, sid):
    async with asyncio.timeout(2):
        while True:
            _, experts, _ = await snapshot(orch, sid)
            if any(e.status == "succeeded" for e in experts):
                return
            await asyncio.sleep(0.005)


def assert_terminal(orch, row, experts, judge):
    assert row.status in {"completed", "partial", "failed", "interrupted"}
    assert all(e.status in {"succeeded", "failed", "skipped"} for e in [*experts, judge])
    assert orch.ai.active == 0
    assert row.duration_ms >= 0
    assert not [t for t in asyncio.all_tasks()
                if t is not asyncio.current_task() and t.get_name().startswith(row.id)
                and not t.done()]


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["experts", "judge"])
async def test_session_cancel_preserves_answers(council, phase):
    orch, sid = council
    orch.ai.mode = phase
    task = asyncio.create_task(orch.run(sid))
    if phase == "experts":
        await orch.ai.entered.wait()
        await saved_expert(orch, sid)
    else:
        await orch.ai.judge_entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    row, experts, judge = await snapshot(orch, sid)
    assert row.status == "interrupted"
    assert any(e.text == "saved-groq" and e.status == "succeeded" for e in experts)
    assert_terminal(orch, row, experts, judge)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode, expected", [("self_cancel", "partial"),
                                            ("all_fail", "failed"),
                                            ("judge_error", "partial"),
                                            ("success", "completed")])
async def test_outcomes_and_child_cancellation(council, mode, expected):
    orch, sid = council
    orch.ai.mode = mode
    await orch.run(sid)
    row, experts, judge = await snapshot(orch, sid)
    assert row.status == expected
    assert_terminal(orch, row, experts, judge)
    if mode == "self_cancel":
        assert next(e for e in experts if e.expert_slot == "groq_expert").error_code == "cancelled"
    if mode == "judge_error":
        assert judge.error_code == "internal_error"


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["experts", "judge", "semaphore"])
async def test_stage_timeouts(council, phase):
    orch, sid = council
    orch.s.expert_budget = 0.1
    orch.s.judge_budget = 0.1
    orch.ai.mode = "judge" if phase == "judge" else "experts"
    if phase == "semaphore":
        orch.sem = asyncio.Semaphore(0)
    await orch.run(sid)
    row, experts, judge = await snapshot(orch, sid)
    assert row.status == ("failed" if phase == "semaphore" else "partial")
    assert_terminal(orch, row, experts, judge)
    if phase == "judge":
        assert judge.error_code == "timeout"
    else:
        assert any(e.error_code == "timeout" for e in experts)
    if phase == "semaphore":
        assert not orch.ai.calls


@pytest.mark.asyncio
async def test_council_deadline_preserves_saved_answer(council):
    orch, sid = council
    orch.s.council_budget = 0.4
    task = asyncio.create_task(orch.run(sid))
    await saved_expert(orch, sid)
    await task
    row, experts, judge = await snapshot(orch, sid)
    assert row.status == "partial"
    assert row.error_code == "deadline_exceeded"
    assert any(e.status == "succeeded" and e.text for e in experts)
    assert not any(tokens == 1024 for _, tokens in orch.ai.calls)
    assert_terminal(orch, row, experts, judge)


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["groq_expert", "judge"])
async def test_route_lookup_exception(council, monkeypatch, target):
    orch, sid = council
    orch.ai.mode = "success"
    original = Settings.available_routes

    def broken(self, slot):
        if slot.name == target:
            raise ValueError("broken routing")
        return original(self, slot)

    monkeypatch.setattr(Settings, "available_routes", broken)
    await orch.run(sid)
    row, experts, judge = await snapshot(orch, sid)
    assert row.status == "partial"
    failed = judge if target == "judge" else next(e for e in experts if e.expert_slot == target)
    assert failed.error_code == "internal_error"
    assert_terminal(orch, row, experts, judge)


@pytest.mark.asyncio
async def test_pending_and_naive_running_children_settled(council):
    orch, sid = council
    async with orch.sessions() as db:
        judge = await db.get(JudgeResponse, sid)
        judge.status = "running"
        judge.started_at = datetime.now(timezone.utc) - timedelta(seconds=1)
        await db.commit()
    await orch._settle(sid, "interrupted", "process_interrupted", "Stopped", 0)
    row, experts, judge = await snapshot(orch, sid)
    assert all(e.status == "skipped" for e in experts)
    assert judge.status == "failed"
    assert judge.duration_ms >= 1000
    assert_terminal(orch, row, experts, judge)


@pytest.mark.parametrize("aware_start, aware_finish", [(False, True), (True, False), (True, True), (False, False)])
def test_sqlite_elapsed(aware_start, aware_finish):
    start = datetime(2026, 1, 1, tzinfo=timezone.utc if aware_start else None)
    end = datetime(2026, 1, 1, 0, 0, 1, tzinfo=timezone.utc if aware_finish else None)
    assert elapsed_ms(start, end) == 1000


@pytest.mark.asyncio
async def test_restart_recovers_children_preserves_terminal(council):
    orch, sid = council
    async with orch.sessions() as db:
        row = await db.get(CouncilSession, sid)
        row.status = "running"
        row.started_at = utcnow()
        ex = (await db.execute(select(ExpertResponse).where(ExpertResponse.session_id == sid))).scalars().first()
        ex.status = "succeeded"
        ex.text = "persisted answer"
        judge = await db.get(JudgeResponse, sid)
        judge.status = "running"
        judge.started_at = utcnow()
        await db.commit()
    app = create_app(orch.s, orch.ai)
    async with app.router.lifespan_context(app):
        row, experts, judge = await snapshot(orch, sid)
        assert row.status == "interrupted"
        assert any(e.text == "persisted answer" and e.status == "succeeded" for e in experts)
        assert_terminal(orch, row, experts, judge)
    async with app.router.lifespan_context(app):
        row2, _, _ = await snapshot(orch, sid)
        assert row2.finished_at == row.finished_at
