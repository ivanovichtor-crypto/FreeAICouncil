import asyncio
import logging

import pytest
from fastapi import HTTPException, Response
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

import app.main as main_module
from app.config import Settings
from app.db import (CouncilSession, _BACKGROUND_CLOSE_ERRORS,
                    _BACKGROUND_CLOSE_REPORTED_TASKS, _BACKGROUND_CLOSES,
                    _background_close_done, drain_background_closes,
                    pending_background_closes)
from app.main import TaskManager, create_app
from app.schemas import CouncilIn
from collective_fakes import CollectiveFake, configured


def add_background_close(task):
    _BACKGROUND_CLOSES.add(task)
    task.add_done_callback(_background_close_done)
    return task


async def cleanup_background_closes():
    tasks = [task for task in list(_BACKGROUND_CLOSES) if not task.done()]
    for task in tasks:
        task.cancel()
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)
    _BACKGROUND_CLOSES.clear()
    await asyncio.sleep(0)
    _BACKGROUND_CLOSE_ERRORS.clear()
    _BACKGROUND_CLOSE_REPORTED_TASKS.clear()


@pytest.mark.asyncio
async def test_shutdown_waits_for_admitted_acceptance_and_rejects_new_work():
    manager = TaskManager(1)
    started, release = asyncio.Event(), asyncio.Event()

    async def acceptance():
        token = manager.admit()
        assert token is not None
        try:
            started.set()
            await release.wait()
        finally:
            manager.finish_acceptance(token)

    task = asyncio.create_task(acceptance(), name='acceptance-paused')
    await started.wait()
    shutdown = asyncio.create_task(manager.stop(5), name='shutdown-paused')
    await asyncio.sleep(0)

    assert manager.stopping
    assert not shutdown.done()
    assert manager.admit() is None
    assert manager.reserved == 1
    assert manager.pending_tasks() == [task]

    release.set()
    await task
    await shutdown
    assert manager.reserved == 0
    assert not manager.pending_tasks()
    assert not manager.tasks
    await manager.stop(0)


@pytest.mark.asyncio
async def test_expired_acceptance_grace_cancels_and_drains(caplog):
    manager = TaskManager(1)
    started = asyncio.Event()

    async def acceptance():
        token = manager.admit()
        assert token is not None
        try:
            started.set()
            await asyncio.Event().wait()
        finally:
            manager.finish_acceptance(token)

    task = asyncio.create_task(acceptance(), name='acceptance-stuck')
    await started.wait()
    with caplog.at_level(logging.WARNING, logger='shutdown'):
        await manager.stop(0)
    assert task.cancelled()
    assert manager.reserved == 0
    assert not manager.pending_tasks()
    assert 'acceptance operation' in caplog.text
    assert 'acceptance-stuck' in caplog.text


@pytest.mark.asyncio
async def test_task_manager_grace_lets_cooperative_council_finish():
    manager = TaskManager(1)
    started, release = asyncio.Event(), asyncio.Event()

    async def council():
        started.set()
        await release.wait()

    manager.register('cooperative', council())
    task = manager.tasks['cooperative']
    shutdown = asyncio.create_task(manager.stop(5), name='shutdown-cooperative')
    await started.wait()
    release.set()
    await shutdown
    assert task.done() and not task.cancelled()
    assert not manager.tasks


@pytest.mark.asyncio
async def test_grace_expiry_does_not_abandon_sqlite_write(tmp_path, monkeypatch):
    settings = configured(
        database_url=f"sqlite+aiosqlite:///{tmp_path}/sqlite-drain.db",
        shutdown_grace=0,
    )
    app = create_app(settings, CollectiveFake())
    entered, release = asyncio.Event(), asyncio.Event()
    original_commit = AsyncSession.commit
    paused = False

    async def commit(self):
        nonlocal paused
        if not paused:
            paused = True
            entered.set()
            await release.wait()
        return await original_commit(self)

    context = app.router.lifespan_context(app)
    await context.__aenter__()
    monkeypatch.setattr(AsyncSession, 'commit', commit)

    async def db_work():
        async with app.state.sessions() as db:
            db.add(CouncilSession(
                id='shutdown-write', question='Q', min_success=2,
            ))
            await db.commit()

    app.state.manager.register('shutdown-write', db_work())
    shutdown = asyncio.create_task(context.__aexit__(None, None, None), name='sqlite-shutdown')
    try:
        await entered.wait()
        await asyncio.sleep(0)
        assert not shutdown.done()
        release.set()
        await shutdown
        async with app.state.sessions() as db:
            row = await db.get(CouncilSession, 'shutdown-write')
            assert row is not None
            assert row.status == 'interrupted'
    finally:
        release.set()
        if not shutdown.done():
            shutdown.cancel()
            await asyncio.gather(shutdown, return_exceptions=True)
        await app.state.engine.dispose()


@pytest.mark.asyncio
async def test_task_manager_grace_expiry_cancels_and_diagnoses(caplog):
    manager = TaskManager(1)
    started, cancelled = asyncio.Event(), asyncio.Event()

    async def council():
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    manager.register('stuck-council', council())
    with caplog.at_level(logging.WARNING, logger='shutdown'):
        await manager.stop(0)
    assert cancelled.is_set()
    assert not manager.tasks
    assert 'active council task' in caplog.text
    assert 'stuck-council' in caplog.text


@pytest.mark.asyncio
async def test_grace_expiry_drains_cancellation_cleanup():
    manager = TaskManager(1)
    started, cleanup_started, release = (
        asyncio.Event(), asyncio.Event(), asyncio.Event()
    )

    async def council():
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cleanup_started.set()
            await release.wait()
            raise

    manager.register('cleanup-council', council())
    task = manager.tasks['cleanup-council']
    shutdown = asyncio.create_task(manager.stop(0), name='shutdown-cleanup')
    await cleanup_started.wait()
    await asyncio.sleep(0)
    assert not shutdown.done()
    release.set()
    await shutdown
    assert task.cancelled()
    assert not manager.tasks


@pytest.mark.asyncio
async def test_background_close_drain_includes_tasks_added_during_drain():
    first_started, first_release = asyncio.Event(), asyncio.Event()
    second_started, second_release = asyncio.Event(), asyncio.Event()

    async def first():
        first_started.set()
        await first_release.wait()

    async def second():
        second_started.set()
        await second_release.wait()

    first_task = add_background_close(asyncio.create_task(first(), name='close-first'))
    errors = []
    try:
        drain = asyncio.create_task(
            drain_background_closes(errors), name='background-close-drain-test'
        )
        await first_started.wait()
        await asyncio.sleep(0)
        drain.cancel()
        await asyncio.sleep(0)
        assert not drain.done()

        second_task = add_background_close(asyncio.create_task(second(), name='close-second'))
        first_release.set()
        await second_started.wait()
        assert not drain.done()
        drain.cancel()
        await asyncio.sleep(0)
        second_release.set()
        with pytest.raises(asyncio.CancelledError):
            await drain
        assert first_task.done() and second_task.done()
        await asyncio.sleep(0)
        assert not pending_background_closes()
        assert not _BACKGROUND_CLOSES
        assert errors == []
    finally:
        await cleanup_background_closes()


@pytest.mark.asyncio
async def test_background_close_errors_are_logged(caplog):
    close_error = RuntimeError('background close failed')

    async def broken():
        raise close_error

    task = add_background_close(asyncio.create_task(broken(), name='close-broken'))
    try:
        errors = []
        with caplog.at_level(logging.WARNING, logger='db'):
            await drain_background_closes(errors)
        await asyncio.sleep(0)
        assert not task.cancelled()
        assert 'background connection close failed' in caplog.text
        assert 'background close failed' in caplog.text
        assert errors == [close_error]
        assert not _BACKGROUND_CLOSES
        assert not _BACKGROUND_CLOSE_ERRORS
        assert task in _BACKGROUND_CLOSE_REPORTED_TASKS
    finally:
        await cleanup_background_closes()


@pytest.mark.asyncio
async def test_lifespan_drains_background_close_and_new_close_task(tmp_path):
    settings = configured(database_url=f"sqlite+aiosqlite:///{tmp_path}/close.db")
    app = create_app(settings, CollectiveFake())
    first_started, first_release = asyncio.Event(), asyncio.Event()
    second_started, second_release = asyncio.Event(), asyncio.Event()

    async def first():
        first_started.set()
        await first_release.wait()

    async def second():
        second_started.set()
        await second_release.wait()

    context = app.router.lifespan_context(app)
    await context.__aenter__()
    first_task = add_background_close(asyncio.create_task(first(), name='lifespan-close-first'))
    shutdown = None
    try:
        shutdown = asyncio.create_task(
            context.__aexit__(None, None, None), name='lifespan-shutdown-close'
        )
        await first_started.wait()
        await asyncio.sleep(0)
        assert not shutdown.done()
        second_task = add_background_close(
            asyncio.create_task(second(), name='lifespan-close-second')
        )
        first_release.set()
        await second_started.wait()
        assert not shutdown.done()
        second_release.set()
        await shutdown
        assert first_task.done() and second_task.done()
        assert not pending_background_closes()
    finally:
        if not first_task.done():
            first_task.cancel()
        if shutdown is not None and not shutdown.done():
            shutdown.cancel()
            await asyncio.gather(shutdown, return_exceptions=True)
        await cleanup_background_closes()
        await app.state.engine.dispose()


@pytest.mark.asyncio
async def test_background_close_error_before_first_drain_fails_shutdown_once(
    tmp_path, monkeypatch
):
    close_error = RuntimeError('background close failed before drain')

    class AI:
        def __init__(self):
            self.closed = False

        async def close(self):
            self.closed = True

    ai = AI()
    app = create_app(Settings(
        _env_file=None,
        database_url=f"sqlite+aiosqlite:///{tmp_path}/close-before-drain.db",
    ), ai_client=ai)
    disposed = []
    original_dispose = AsyncEngine.dispose

    async def dispose(self, *args, **kwargs):
        disposed.append(self)
        return await original_dispose(self, *args, **kwargs)

    monkeypatch.setattr(AsyncEngine, 'dispose', dispose)

    async def broken_close():
        raise close_error

    context = app.router.lifespan_context(app)
    await context.__aenter__()
    task = add_background_close(asyncio.create_task(
        broken_close(), name='close-before-drain'
    ))
    try:
        await asyncio.gather(task, return_exceptions=True)
        await asyncio.sleep(0)
        assert _BACKGROUND_CLOSE_ERRORS.get(task) is close_error

        with pytest.raises(ExceptionGroup) as caught:
            await context.__aexit__(None, None, None)

        assert sum(error is close_error for error in caught.value.exceptions) == 1
        assert ai.closed
        assert disposed == [app.state.engine]
        assert not pending_background_closes()
        assert not _BACKGROUND_CLOSES
        assert not _BACKGROUND_CLOSE_ERRORS
        assert task in _BACKGROUND_CLOSE_REPORTED_TASKS
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await cleanup_background_closes()
        if not disposed:
            await original_dispose(app.state.engine)


@pytest.mark.asyncio
async def test_background_close_error_during_drain_fails_shutdown_once(
    tmp_path, monkeypatch
):
    close_error = RuntimeError('background close failed during drain')

    class AI:
        def __init__(self):
            self.closed = False

        async def close(self):
            self.closed = True

    ai = AI()
    app = create_app(Settings(
        _env_file=None,
        database_url=f"sqlite+aiosqlite:///{tmp_path}/close-during-drain.db",
    ), ai_client=ai)
    disposed = []
    original_dispose = AsyncEngine.dispose

    async def dispose(self, *args, **kwargs):
        disposed.append(self)
        return await original_dispose(self, *args, **kwargs)

    monkeypatch.setattr(AsyncEngine, 'dispose', dispose)
    release = asyncio.Event()

    async def broken_close():
        await release.wait()
        raise close_error

    context = app.router.lifespan_context(app)
    await context.__aenter__()
    task = add_background_close(asyncio.create_task(
        broken_close(), name='close-during-drain'
    ))
    drain_started = asyncio.Event()
    original_drain = main_module.drain_background_closes

    async def drain_wrapper(errors=None):
        drain_started.set()
        return await original_drain(errors)

    monkeypatch.setattr(main_module, 'drain_background_closes', drain_wrapper)
    shutdown = asyncio.create_task(
        context.__aexit__(None, None, None), name='close-during-drain-shutdown'
    )
    try:
        await drain_started.wait()
        await asyncio.sleep(0)
        assert not task.done()
        release.set()

        with pytest.raises(ExceptionGroup) as caught:
            await shutdown

        assert sum(error is close_error for error in caught.value.exceptions) == 1
        assert ai.closed
        assert disposed == [app.state.engine]
        assert not pending_background_closes()
        assert not _BACKGROUND_CLOSES
        assert not _BACKGROUND_CLOSE_ERRORS
        assert task in _BACKGROUND_CLOSE_REPORTED_TASKS
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        if not shutdown.done():
            shutdown.cancel()
            await asyncio.gather(shutdown, return_exceptions=True)
        await cleanup_background_closes()
        if not disposed:
            await original_dispose(app.state.engine)


@pytest.mark.asyncio
async def test_engine_dispose_happens_after_owned_task(tmp_path, monkeypatch):
    settings = configured(database_url=f"sqlite+aiosqlite:///{tmp_path}/order.db")
    app = create_app(settings, CollectiveFake())
    started, release = asyncio.Event(), asyncio.Event()
    disposed = []

    async def active():
        started.set()
        await release.wait()

    context = app.router.lifespan_context(app)
    await context.__aenter__()
    app.state.manager.register('active', active())
    original_dispose = AsyncEngine.dispose

    async def dispose(self, *args, **kwargs):
        disposed.append(self)
        await original_dispose(self, *args, **kwargs)

    monkeypatch.setattr(AsyncEngine, 'dispose', dispose)
    shutdown = asyncio.create_task(context.__aexit__(None, None, None), name='order-shutdown')
    try:
        await started.wait()
        await asyncio.sleep(0)
        assert not shutdown.done()
        assert not disposed
        release.set()
        await shutdown
        assert disposed == [app.state.engine]
        assert not app.state.manager.tasks
    finally:
        release.set()
        if not shutdown.done():
            shutdown.cancel()
            await asyncio.gather(shutdown, return_exceptions=True)
        await original_dispose(app.state.engine)


@pytest.mark.asyncio
async def test_engine_dispose_created_close_task_is_finally_drained(tmp_path, monkeypatch):
    settings = configured(database_url=f"sqlite+aiosqlite:///{tmp_path}/final-close.db")
    app = create_app(settings, CollectiveFake())
    close_started, release = asyncio.Event(), asyncio.Event()

    async def close_body():
        close_started.set()
        await release.wait()

    original_dispose = AsyncEngine.dispose

    async def dispose(self, *args, **kwargs):
        await original_dispose(self, *args, **kwargs)
        add_background_close(asyncio.create_task(close_body(), name='post-dispose-close'))

    monkeypatch.setattr(AsyncEngine, 'dispose', dispose)
    context = app.router.lifespan_context(app)
    await context.__aenter__()
    shutdown = asyncio.create_task(context.__aexit__(None, None, None), name='final-close-shutdown')
    try:
        await close_started.wait()
        await asyncio.sleep(0)
        assert not shutdown.done()
        release.set()
        await shutdown
        assert not pending_background_closes()
    finally:
        release.set()
        if not shutdown.done():
            shutdown.cancel()
            await asyncio.gather(shutdown, return_exceptions=True)
        await cleanup_background_closes()
        await original_dispose(app.state.engine)


@pytest.mark.asyncio
async def test_acceptance_pause_is_waited_for_and_committed_row_is_settled(
    tmp_path, monkeypatch
):
    settings = configured(
        database_url=f"sqlite+aiosqlite:///{tmp_path}/acceptance.db",
        shutdown_grace=5,
    )
    app = create_app(settings, CollectiveFake())
    entered, release = asyncio.Event(), asyncio.Event()
    stopped = asyncio.Event()
    original_commit = AsyncSession.commit
    paused = False

    async def commit(self):
        nonlocal paused
        if not paused:
            paused = True
            entered.set()
            await release.wait()
        return await original_commit(self)

    context = app.router.lifespan_context(app)
    await context.__aenter__()
    monkeypatch.setattr(AsyncSession, 'commit', commit)
    original_stop = app.state.manager.stop

    async def stop(grace):
        stopped.set()
        return await original_stop(grace)

    monkeypatch.setattr(app.state.manager, 'stop', stop)
    endpoint = next(r.endpoint for r in app.routes
                    if getattr(r, 'path', None) == '/api/council'
                    and 'POST' in getattr(r, 'methods', set()))
    request = asyncio.create_task(
        endpoint(CouncilIn(question='Q'), Response()), name='acceptance-request'
    )
    shutdown = None
    try:
        await entered.wait()
        shutdown = asyncio.create_task(
            context.__aexit__(None, None, None), name='lifespan-acceptance'
        )
        await stopped.wait()
        await asyncio.sleep(0)
        assert not shutdown.done()
        assert app.state.manager.reserved == 1
        with pytest.raises(HTTPException) as rejected:
            await endpoint(CouncilIn(question='Q'), Response())
        assert rejected.value.status_code == 503

        release.set()
        with pytest.raises(HTTPException) as failed:
            await request
        assert failed.value.status_code == 503
        await shutdown
        assert app.state.manager.reserved == 0
        assert not app.state.manager.pending_tasks()
        assert not app.state.manager.tasks
        await app.state.manager.stop(0)
        async with app.state.sessions() as db:
            row = (await db.scalars(select(CouncilSession))).one()
            assert row.status == 'failed'
            assert row.error_code == 'storage_or_registration_error'
    finally:
        release.set()
        if not request.done():
            request.cancel()
        await asyncio.gather(request, return_exceptions=True)
        if shutdown is not None and not shutdown.done():
            shutdown.cancel()
            await asyncio.gather(shutdown, return_exceptions=True)
        await app.state.engine.dispose()


@pytest.mark.asyncio
async def test_cancelled_acceptance_is_finalized(tmp_path, monkeypatch):
    settings = configured(
        database_url=f"sqlite+aiosqlite:///{tmp_path}/cancel-acceptance.db",
        shutdown_grace=0,
    )
    app = create_app(settings, CollectiveFake())
    entered, release, stopped = asyncio.Event(), asyncio.Event(), asyncio.Event()
    original_commit = AsyncSession.commit
    paused = False

    async def commit(self):
        nonlocal paused
        if not paused:
            paused = True
            entered.set()
            await release.wait()
        return await original_commit(self)

    context = app.router.lifespan_context(app)
    await context.__aenter__()
    monkeypatch.setattr(AsyncSession, 'commit', commit)
    original_stop = app.state.manager.stop

    async def stop(grace):
        stopped.set()
        return await original_stop(grace)

    monkeypatch.setattr(app.state.manager, 'stop', stop)
    endpoint = next(r.endpoint for r in app.routes
                    if getattr(r, 'path', None) == '/api/council'
                    and 'POST' in getattr(r, 'methods', set()))
    request = asyncio.create_task(
        endpoint(CouncilIn(question='Q'), Response()), name='cancelled-acceptance'
    )
    shutdown = None
    try:
        await entered.wait()
        shutdown = asyncio.create_task(
            context.__aexit__(None, None, None), name='cancel-acceptance-shutdown'
        )
        await stopped.wait()
        for _ in range(20):
            if request.cancelling():
                break
            await asyncio.sleep(0)
        assert request.cancelling()
        assert not shutdown.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await request
        await shutdown
        assert app.state.manager.reserved == 0
        assert not app.state.manager.pending_tasks()
        async with app.state.sessions() as db:
            row = (await db.scalars(select(CouncilSession))).one()
            assert row.status == 'interrupted'
            assert row.error_code == 'process_interrupted'
    finally:
        release.set()
        if not request.done():
            request.cancel()
        await asyncio.gather(request, return_exceptions=True)
        if shutdown is not None and not shutdown.done():
            shutdown.cancel()
            await asyncio.gather(shutdown, return_exceptions=True)
        await app.state.engine.dispose()


@pytest.mark.asyncio
async def test_engine_dispose_is_refused_while_owned_task_remains(tmp_path, monkeypatch):
    settings = configured(database_url=f"sqlite+aiosqlite:///{tmp_path}/pending.db")
    app = create_app(settings, CollectiveFake())
    started, release = asyncio.Event(), asyncio.Event()
    disposed = []

    async def active():
        started.set()
        await release.wait()

    context = app.router.lifespan_context(app)
    await context.__aenter__()
    app.state.manager.register('still-active', active())
    task = app.state.manager.tasks['still-active']
    original_stop = app.state.manager.stop
    original_dispose = AsyncEngine.dispose

    async def stop(grace):
        app.state.manager.stopping = True

    async def dispose(self, *args, **kwargs):
        disposed.append(self)
        await original_dispose(self, *args, **kwargs)

    monkeypatch.setattr(app.state.manager, 'stop', stop)
    monkeypatch.setattr(AsyncEngine, 'dispose', dispose)
    shutdown = asyncio.create_task(context.__aexit__(None, None, None), name='pending-shutdown')
    try:
        await started.wait()
        with pytest.raises(ExceptionGroup) as caught:
            await shutdown
        assert not disposed
        assert any('owned tasks remained' in str(error) for error in caught.value.exceptions)
    finally:
        release.set()
        monkeypatch.setattr(app.state.manager, 'stop', original_stop)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        if not shutdown.done():
            shutdown.cancel()
            await asyncio.gather(shutdown, return_exceptions=True)
        await original_dispose(app.state.engine)


@pytest.mark.asyncio
async def test_ai_close_failure_does_not_skip_engine_dispose(tmp_path, monkeypatch, caplog):
    ai_error = RuntimeError('ai close failed')
    engine_error = RuntimeError('engine dispose failed')
    events = []

    class AI:
        async def close(self):
            events.append('ai')
            raise ai_error

    app = create_app(Settings(
        _env_file=None,
        database_url=f"sqlite+aiosqlite:///{tmp_path}/close-errors.db",
    ), ai_client=AI())
    original_dispose = AsyncEngine.dispose

    async def dispose(self, *args, **kwargs):
        events.append('engine')
        try:
            await original_dispose(self, *args, **kwargs)
        finally:
            raise engine_error

    monkeypatch.setattr(AsyncEngine, 'dispose', dispose)
    with caplog.at_level(logging.ERROR), pytest.raises(ExceptionGroup) as caught:
        async with app.router.lifespan_context(app):
            pass
    assert events == ['ai', 'engine']
    assert caught.value.exceptions == (ai_error, engine_error)
    assert not app.state.ready
    assert not app.state.manager.tasks
    assert not pending_background_closes()


@pytest.mark.asyncio
async def test_cancellation_during_ai_close_still_disposes_engine(tmp_path, monkeypatch):
    entered, release = asyncio.Event(), asyncio.Event()
    ai_closed = []
    disposed = []

    class AI:
        async def close(self):
            entered.set()
            await release.wait()
            ai_closed.append(True)

    app = create_app(Settings(
        _env_file=None,
        database_url=f"sqlite+aiosqlite:///{tmp_path}/cancel-close.db",
    ), ai_client=AI())
    original_dispose = AsyncEngine.dispose

    async def dispose(self, *args, **kwargs):
        disposed.append(self)
        await original_dispose(self, *args, **kwargs)

    monkeypatch.setattr(AsyncEngine, 'dispose', dispose)
    context = app.router.lifespan_context(app)
    await context.__aenter__()
    shutdown = asyncio.create_task(context.__aexit__(None, None, None), name='cancel-close')
    try:
        await entered.wait()
        shutdown.cancel()
        await asyncio.sleep(0)
        shutdown.cancel()
        await asyncio.sleep(0)
        assert not shutdown.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await shutdown
        assert ai_closed
        assert disposed == [app.state.engine]
        assert not app.state.manager.tasks
        assert not pending_background_closes()
    finally:
        release.set()
        if not shutdown.done():
            shutdown.cancel()
            await asyncio.gather(shutdown, return_exceptions=True)
