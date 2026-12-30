import asyncio
from contextlib import asynccontextmanager

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import func, select

from app.db import CouncilSession
from app.main import create_app
from collective_fakes import CollectiveFake, configured


@asynccontextmanager
async def app_client(tmp_path, base_url):
    settings = configured(
        database_url=f"sqlite+aiosqlite:///{tmp_path}/origin.db",
        max_active_councils=8,
        shutdown_grace=0.05,
    )
    fake = CollectiveFake()
    app = create_app(settings, fake)
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app),
                               base_url=base_url) as client:
            yield app, client, fake


async def wait_terminal(client, sid):
    for _ in range(300):
        data = (await client.get("/api/council/" + sid)).json()
        if data["status"] in {"completed", "partial", "failed", "interrupted"}:
            return data
        await asyncio.sleep(0.01)
    raise AssertionError("council did not finish")


@pytest.mark.asyncio
@pytest.mark.parametrize("base_url,origin", [
    ("http://127.0.0.1:8000", "http://127.0.0.1:8000"),
    ("http://127.0.0.1:8001", "http://127.0.0.1:8001"),
    ("http://127.0.0.1:9000", "http://127.0.0.1:9000"),
    ("http://localhost:8001", "http://localhost:8001"),
])
async def test_same_origin_council_creation_is_allowed(tmp_path, base_url, origin):
    async with app_client(tmp_path, base_url) as (app, client, fake):
        response = await client.post("/api/council", json={"question": "Q"},
                                     headers={"Origin": origin})
        assert response.status_code == 202, response.text
        sid = response.json()["session_id"]
        assert response.headers["location"] == f"/api/council/{sid}"


@pytest.mark.asyncio
@pytest.mark.parametrize("origin", [
    "http://127.0.0.1:8000",
    "https://evil.example",
    "https://127.0.0.1:8001",
    "http://localhost:8001",
    "http://127.0.0.1:8001.evil.example",
    "null",
])
async def test_cross_origin_council_creation_is_rejected_without_side_effects(tmp_path, origin):
    async with app_client(tmp_path, "http://127.0.0.1:8001") as (app, client, fake):
        response = await client.post("/api/council", json={"question": "Q"},
                                     headers={"Origin": origin})
        assert response.status_code == 403
        assert response.json()["error"]["code"] == "cross_origin_denied"
        assert fake.calls == []
        async with app.state.sessions() as db:
            count = await db.scalar(select(func.count()).select_from(CouncilSession))
        assert count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["POST", "PUT", "PATCH", "DELETE"])
async def test_unsafe_methods_keep_origin_gate(tmp_path, method):
    async with app_client(tmp_path, "http://127.0.0.1:8001") as (app, client, fake):
        denied = await client.request(method, "/api/__origin_probe__",
                                      headers={"Origin": "http://127.0.0.1:8000"})
        assert denied.status_code == 403
        assert denied.json()["error"]["code"] == "cross_origin_denied"
        allowed = await client.request(method, "/api/__origin_probe__",
                                       headers={"Origin": "http://127.0.0.1:8001"})
        assert allowed.status_code == 404


@pytest.mark.asyncio
async def test_council_retry_post_uses_the_same_dynamic_origin_check(tmp_path):
    origin = "http://127.0.0.1:8001"
    async with app_client(tmp_path, "http://127.0.0.1:8001") as (app, client, fake):
        created = await client.post("/api/council", json={"question": "Q"},
                                    headers={"Origin": origin})
        assert created.status_code == 202, created.text
        first = created.json()["session_id"]
        assert (await wait_terminal(client, first))["status"] == "completed"

        denied = await client.post(f"/api/council/{first}/retry",
                                   headers={"Origin": "http://127.0.0.1:8000"})
        assert denied.status_code == 403
        assert denied.json()["error"]["code"] == "cross_origin_denied"

        allowed = await client.post(f"/api/council/{first}/retry",
                                    headers={"Origin": origin})
        assert allowed.status_code == 202, allowed.text
        second = allowed.json()["session_id"]
        assert second != first
        retried = await wait_terminal(client, second)
        assert retried["retry_of_session_id"] == first
