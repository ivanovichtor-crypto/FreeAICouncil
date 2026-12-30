import asyncio

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select

from app.ai import AIResult
from app.config import MODEL_DEEPSEEK, MODEL_GLM
from app.db import CouncilSession, ExpertResponse
from app.main import create_app
from app.peer_review import REVIEW_SYSTEM, SYNTHESIS_SYSTEM
from collective_fakes import CollectiveFake, configured


async def terminal(client, sid):
    for _ in range(300):
        data = (await client.get("/api/council/" + sid)).json()
        if data["status"] in {"completed", "partial", "failed", "interrupted"}:
            return data
        await asyncio.sleep(0.01)
    raise AssertionError("council did not finish")


class ParallelFake(CollectiveFake):
    def __init__(self):
        super().__init__()
        self.four_entered = asyncio.Event()
        self.parallel_release = asyncio.Event()

    async def generate(self, model, system, prompt, max_tokens):
        if system not in (REVIEW_SYSTEM, SYNTHESIS_SYSTEM):
            self.calls.append(dict(model=model, max_tokens=max_tokens,
                                   prompt=prompt, stage="generation"))
            self.active += 1
            try:
                if self.active == 4:
                    self.four_entered.set()
                await self.parallel_release.wait()
                return AIResult(
                    f"answer-{model}", "tooken", model,
                    requested_provider="tooken", requested_model=model,
                    actual_provider="tooken", actual_model=model,
                    identity_source="fixed_tooken_model", canonical_model_id=model,
                    identity_confirmed=True, prompt_tokens=10,
                    completion_tokens=20, total_tokens=30,
                    usage_source="provider_response", http_status=200,
                )
            finally:
                self.active -= 1
        return await super().generate(model, system, prompt, max_tokens)


@pytest_asyncio.fixture
async def app_client(tmp_path):
    settings = configured(database_url=f"sqlite+aiosqlite:///{tmp_path}/life.db",
                          council_budget=5, shutdown_grace=0.05)
    fake = CollectiveFake()
    app = create_app(settings, fake)
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app),
                               base_url="http://127.0.0.1:8000") as client:
            yield app, client, fake


@pytest.mark.asyncio
async def test_four_generation_calls_run_in_parallel(app_client):
    app, client, fake = app_client
    parallel = ParallelFake()
    app.state.ai = parallel
    response = await client.post("/api/council", json={"question": "Q"})
    try:
        await asyncio.wait_for(parallel.four_entered.wait(), 2)
    finally:
        parallel.parallel_release.set()
    await terminal(client, response.json()["session_id"])
    assert parallel.active == 0
    assert sum(call["stage"] == "generation" for call in parallel.calls) == 4


@pytest.mark.asyncio
async def test_cancelling_owner_preserves_other_answers_and_records_interruption(app_client):
    app, client, fake = app_client
    fake.block_model = MODEL_GLM
    response = await client.post("/api/council", json={"question": "Q"})
    sid = response.json()["session_id"]
    await asyncio.wait_for(fake.entered.wait(), 2)
    for _ in range(200):
        async with app.state.sessions() as db:
            saved = await db.scalar(select(ExpertResponse).where(
                ExpertResponse.session_id == sid,
                ExpertResponse.status == "succeeded"))
            count = len(list((await db.scalars(select(ExpertResponse).where(
                ExpertResponse.session_id == sid,
                ExpertResponse.status == "succeeded"))).all()))
        if count == 3:
            break
        await asyncio.sleep(0.01)
    app.state.manager.tasks[sid].cancel()
    for _ in range(200):
        async with app.state.sessions() as db:
            row = await db.get(CouncilSession, sid)
            if row.status in {"interrupted", "failed", "partial", "completed"}:
                break
        await asyncio.sleep(0.01)
    assert row.status == "interrupted"
    async with app.state.sessions() as db:
        experts = list((await db.scalars(select(ExpertResponse).where(
            ExpertResponse.session_id == sid))).all())
    assert len(experts) == 4
    assert sum(e.status == "succeeded" for e in experts) == 3
    blocked = next(e for e in experts if e.expert_slot == "expert_d")
    assert blocked.status == "failed"
    assert blocked.error_code == "process_interrupted"


@pytest.mark.asyncio
async def test_shutdown_cancels_blocked_council_and_finalizes_it(app_client):
    app, client, fake = app_client
    fake.block_model = MODEL_DEEPSEEK
    response = await client.post("/api/council", json={"question": "Q"})
    sid = response.json()["session_id"]
    await asyncio.wait_for(fake.entered.wait(), 2)
    await app.state.manager.stop(0)
    async with app.state.sessions() as db:
        row = await db.get(CouncilSession, sid)
        assert row.status == "interrupted"
        assert row.error_code == "process_interrupted"
    assert not app.state.manager.pending_tasks()
    fake.release.set()
    await asyncio.sleep(0)
    assert fake.active == 0
