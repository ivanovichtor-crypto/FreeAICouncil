import logging

import pytest
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

import app.db as db_module
import app.main as main_module
from app.config import Settings


def settings(tmp_path):
    return Settings(_env_file=None,
                    database_url=f"sqlite+aiosqlite:///{tmp_path}/startup.db")


@pytest.mark.asyncio
@pytest.mark.parametrize("cleanup_fails", [False, True])
async def test_recovery_failure_closes_created_resources(
    tmp_path, monkeypatch, caplog, cleanup_fails
):
    original_error = RuntimeError("recovery failed")
    ai_error = RuntimeError("AI cleanup failed")
    engine_error = RuntimeError("engine cleanup failed")
    closed, disposed = [], []
    original_dispose = AsyncEngine.dispose

    class AI:
        async def close(self):
            closed.append(self)
            if cleanup_fails:
                raise ai_error

    async def recovery(*args, **kwargs):
        raise original_error

    async def dispose(self, *args, **kwargs):
        await original_dispose(self, *args, **kwargs)
        disposed.append(self)
        if cleanup_fails:
            raise engine_error

    ai = AI()
    app = main_module.create_app(settings(tmp_path), ai_client=ai)
    monkeypatch.setattr(AsyncSession, "execute", recovery)
    monkeypatch.setattr(AsyncEngine, "dispose", dispose)
    with caplog.at_level(logging.ERROR), pytest.raises(RuntimeError) as caught:
        async with app.router.lifespan_context(app):
            pytest.fail("startup must not succeed")
    assert caught.value is original_error
    assert closed == [ai]
    assert disposed == [app.state.engine]
    assert not app.state.ready
    assert not app.state.manager.tasks
    if cleanup_fails:
        for error in (ai_error, engine_error):
            assert any(r.exc_info and r.exc_info[1] is error for r in caplog.records)


@pytest.mark.asyncio
@pytest.mark.parametrize("cleanup_fails", [False, True])
async def test_create_all_failure_disposes_unreturned_engine(
    tmp_path, monkeypatch, caplog, cleanup_fails
):
    original_error = RuntimeError("create_all failed")
    cleanup_error = RuntimeError("dispose failed")
    created, disposed, clients = [], [], []
    original_create = db_module.create_async_engine
    original_dispose = AsyncEngine.dispose

    def create(*args, **kwargs):
        engine = original_create(*args, **kwargs)
        created.append(engine)
        return engine

    def create_all(*args, **kwargs):
        raise original_error

    async def dispose(self, *args, **kwargs):
        await original_dispose(self, *args, **kwargs)
        disposed.append(self)
        if cleanup_fails:
            raise cleanup_error

    def client():
        clients.append(True)
        pytest.fail("AI client must not be created after init_db failure")

    monkeypatch.setattr(db_module, "create_async_engine", create)
    monkeypatch.setattr(db_module.Base.metadata, "create_all", create_all)
    monkeypatch.setattr(AsyncEngine, "dispose", dispose)
    monkeypatch.setattr(main_module, "FreeLMClient", client)
    app = main_module.create_app(settings(tmp_path))
    with caplog.at_level(logging.ERROR), pytest.raises(RuntimeError) as caught:
        async with app.router.lifespan_context(app):
            pytest.fail("startup must not succeed")
    assert caught.value is original_error
    assert len(created) == 1
    assert disposed == created
    assert not clients
    assert not app.state.ready
    if cleanup_fails:
        assert any(r.exc_info and r.exc_info[1] is cleanup_error for r in caplog.records)


@pytest.mark.asyncio
async def test_client_constructor_failure_disposes_engine(tmp_path, monkeypatch):
    original_error = RuntimeError("AI constructor failed")
    disposed = []
    original_dispose = AsyncEngine.dispose

    def client():
        raise original_error

    async def dispose(self, *args, **kwargs):
        await original_dispose(self, *args, **kwargs)
        disposed.append(self)

    monkeypatch.setattr(main_module, "FreeLMClient", client)
    monkeypatch.setattr(AsyncEngine, "dispose", dispose)
    app = main_module.create_app(settings(tmp_path))
    with pytest.raises(RuntimeError) as caught:
        async with app.router.lifespan_context(app):
            pytest.fail("startup must not succeed")
    assert caught.value is original_error
    assert disposed == [app.state.engine]
    assert not app.state.ready
