import asyncio
import contextvars
import anyio
import logging
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from uuid import uuid4
import aiosqlite
from sqlalchemy import (String, Text, DateTime, Integer, Boolean, ForeignKey,
                        Index, CheckConstraint, event)
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.dialects.sqlite.aiosqlite import AsyncAdapt_aiosqlite_connection


def utcnow(): return datetime.now(timezone.utc)


def elapsed_ms(started_at, finished_at):
    """SQLite returns naive UTC even for DateTime(timezone=True)."""
    if started_at is None:
        return None
    def as_utc(value):
        return (value.replace(tzinfo=timezone.utc) if value.tzinfo is None
                else value.astimezone(timezone.utc))
    return max(0, int((as_utc(finished_at) - as_utc(started_at)).total_seconds() * 1000))

class Base(DeclarativeBase): pass

class CouncilSession(Base):
    __tablename__='council_sessions'
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)
    started_at: Mapped[datetime|None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime|None] = mapped_column(DateTime(timezone=True), nullable=True)
    question: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(20), default='pending', index=True)
    phase: Mapped[str] = mapped_column(String(40), default='accepted')
    error_code: Mapped[str|None] = mapped_column(String(80), nullable=True)
    error_message: Mapped[str|None] = mapped_column(String(300), nullable=True)
    duration_ms: Mapped[int|None] = mapped_column(Integer, nullable=True)
    min_success: Mapped[int] = mapped_column(Integer)
    retry_of_session_id: Mapped[str|None] = mapped_column(String(36), nullable=True)
    protocol_version: Mapped[int] = mapped_column(Integer, server_default='1')
    task_type: Mapped[str] = mapped_column(String(80), server_default='general')
    # Explicit allowlisted snapshots can be written by the future protocol only.
    config_snapshot: Mapped[str] = mapped_column(Text, server_default='{}')
    __table_args__ = (
        CheckConstraint('protocol_version IN (1,2)'),
        CheckConstraint('length(trim(task_type))>0'),
    )

class ExpertResponse(Base):
    __tablename__='expert_responses'
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(ForeignKey('council_sessions.id', ondelete='CASCADE'), index=True)
    expert_slot: Mapped[str] = mapped_column(String(50))
    requested_provider: Mapped[str] = mapped_column(String(50))
    requested_model: Mapped[str] = mapped_column(String(150))
    actual_provider: Mapped[str|None] = mapped_column(String(50), nullable=True)
    actual_model: Mapped[str|None] = mapped_column(String(150), nullable=True)
    status: Mapped[str] = mapped_column(String(20), default='pending')
    text: Mapped[str|None] = mapped_column(Text, nullable=True)
    error_code: Mapped[str|None] = mapped_column(String(80), nullable=True)
    error_message: Mapped[str|None] = mapped_column(String(300), nullable=True)
    started_at: Mapped[datetime|None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime|None] = mapped_column(DateTime(timezone=True), nullable=True)
    duration_ms: Mapped[int|None] = mapped_column(Integer, nullable=True)
    truncated: Mapped[bool] = mapped_column(Boolean, default=False)
    finish_reason: Mapped[str|None] = mapped_column(String(80), nullable=True)
    canonical_model_id: Mapped[str|None] = mapped_column(String(200), nullable=True)
    identity_source: Mapped[str|None] = mapped_column(String(300), nullable=True)
    identity_confirmed: Mapped[bool] = mapped_column(Boolean, server_default='0')
    __table_args__=(
        Index('ux_expert_session_slot','session_id','expert_slot', unique=True),
        CheckConstraint("identity_confirmed IN (0,1) AND (identity_confirmed=0 OR "
                        "(canonical_model_id IS NOT NULL AND length(trim(canonical_model_id))>0 "
                        "AND identity_source IS NOT NULL AND length(trim(identity_source))>0))"),
    )

class JudgeResponse(Base):
    __tablename__='judge_responses'
    session_id: Mapped[str] = mapped_column(ForeignKey('council_sessions.id', ondelete='CASCADE'), primary_key=True)
    requested_provider: Mapped[str] = mapped_column(String(50))
    requested_model: Mapped[str] = mapped_column(String(150))
    actual_provider: Mapped[str|None] = mapped_column(String(50), nullable=True)
    actual_model: Mapped[str|None] = mapped_column(String(150), nullable=True)
    status: Mapped[str] = mapped_column(String(20), default='skipped')
    text: Mapped[str|None] = mapped_column(Text, nullable=True)
    error_code: Mapped[str|None] = mapped_column(String(80), nullable=True)
    error_message: Mapped[str|None] = mapped_column(String(300), nullable=True)
    started_at: Mapped[datetime|None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime|None] = mapped_column(DateTime(timezone=True), nullable=True)
    duration_ms: Mapped[int|None] = mapped_column(Integer, nullable=True)
    truncated: Mapped[bool] = mapped_column(Boolean, default=False)

async def _gather_owned(tasks):
    """Wrap a gather future so it can be owned by _drain."""
    return await asyncio.gather(*tasks, return_exceptions=True)


async def _drain(task):
    """Wait for owned work even when the caller is cancelled repeatedly."""
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
            break
        except asyncio.CancelledError:
            cancelled = True
            with anyio.CancelScope(shield=True):
                while not task.done():
                    try:
                        await asyncio.shield(task)
                    except asyncio.CancelledError:
                        cancelled = True
    task.result()
    if cancelled:
        raise asyncio.CancelledError


_DB_CANCELLATION_ALLOWED = contextvars.ContextVar('db_cancellation_allowed', default=False)


@contextmanager
def allow_db_cancellation():
    """Opt a persistence save into observing cancellation at its DB await.

    Ordinary DB work is drained on cancellation so SQLAlchemy cannot invalidate
    a connection while aiosqlite is still using its raw sqlite3 handle.
    """
    token = _DB_CANCELLATION_ALLOWED.set(True)
    try:
        yield
    finally:
        _DB_CANCELLATION_ALLOWED.reset(token)


async def _drain_quietly(task):
    """Wait for a DB operation without replacing the caller's cancellation."""
    while not task.done():
        try:
            await asyncio.shield(task)
            break
        except asyncio.CancelledError:
            with anyio.CancelScope(shield=True):
                while not task.done():
                    try:
                        await asyncio.shield(task)
                    except asyncio.CancelledError:
                        pass
    try:
        task.result()
    except BaseException:
        pass


async def _cancellation_safe_db(operation):
    """Run DB work in an owned task and drain it before propagating cancel.

    Cancelling the SQLAlchemy await directly invalidates the connection while
    the aiosqlite worker may still be inside sqlite3.  That can leave the
    database locked even after every Python connection object reports closed.
    """
    if _DB_CANCELLATION_ALLOWED.get():
        return await operation
    task = asyncio.create_task(operation, name=asyncio.current_task().get_name())
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await _drain_quietly(task)
        raise


_BACKGROUND_CLOSES = set()
_BACKGROUND_CLOSE_ERRORS = {}
_BACKGROUND_CLOSE_REPORTED_TASKS = set()
_original_adapter_close = AsyncAdapt_aiosqlite_connection.close


def pending_background_closes():
    """Return SQLite close tasks that still need to finish."""
    return tuple(task for task in _BACKGROUND_CLOSES if not task.done())


def _remember_background_close_error(task, error):
    """Record one close failure per task, even if callback and drain see it."""
    if task in _BACKGROUND_CLOSE_REPORTED_TASKS:
        return False
    if task in _BACKGROUND_CLOSE_ERRORS:
        return False
    _BACKGROUND_CLOSE_ERRORS[task] = error
    return True


async def drain_background_closes(errors=None):
    """Wait for every app-owned background SQLite close, including new ones.

    The drain is intentionally not bounded by a hard deadline.  Abandoning a
    close that still owns a raw sqlite3 handle would reintroduce the lock
    corruption protected against by the cancellation-safe connection layer.
    If this coroutine is cancelled, it still drains every close task and then
    re-raises cancellation so the caller can finish its other cleanup stages.

    Close failures are transferred to ``errors`` only after every close task
    has been drained.  The registry is cleared after that transfer, never
    before it.  Each task is marked as reported so a late done-callback cannot
    add the same failure twice.
    """
    cancelled = False
    while True:
        tasks = [task for task in tuple(_BACKGROUND_CLOSES) if not task.done()]
        if not tasks:
            # Let completion callbacks remove finished tasks and report their
            # exceptions.  Shield the single yield so repeated cancellation
            # cannot turn this into a busy loop.
            try:
                await asyncio.sleep(0)
            except asyncio.CancelledError:
                cancelled = True
                with anyio.CancelScope(shield=True):
                    await asyncio.sleep(0)
            if not any(not task.done() for task in _BACKGROUND_CLOSES):
                break
            continue
        waiter = asyncio.create_task(
            _gather_owned(tasks),
            name='background-sqlite-close-drain',
        )
        try:
            await _drain(waiter)
        except asyncio.CancelledError:
            cancelled = True
        for task, result in zip(tasks, waiter.result()):
            if not isinstance(result, BaseException):
                continue
            if not isinstance(result, Exception) or _remember_background_close_error(task, result):
                logging.getLogger('db').warning(
                    'background connection close failed during shutdown',
                    exc_info=(type(result), result, result.__traceback__),
                )
    collected = []
    # Transfer first, then clear.  A callback that runs after this point sees
    # the task in the reported set and cannot append a duplicate.
    for task, error in list(_BACKGROUND_CLOSE_ERRORS.items()):
        if task in _BACKGROUND_CLOSE_REPORTED_TASKS:
            continue
        if errors is not None:
            errors.append(error)
        _BACKGROUND_CLOSE_REPORTED_TASKS.add(task)
        collected.append(error)
    _BACKGROUND_CLOSE_ERRORS.clear()
    if cancelled:
        raise asyncio.CancelledError
    return collected


def _background_close_done(task):
    _BACKGROUND_CLOSES.discard(task)
    if task.cancelled():
        logging.getLogger('db').warning('background connection close was cancelled')
        return
    try:
        error = task.exception()
    except BaseException:
        return
    if error is not None:
        recorded = (
            isinstance(error, Exception)
            and _remember_background_close_error(task, error)
        )
        if recorded or not isinstance(error, Exception):
            logging.getLogger('db').warning(
                'background connection close failed',
                exc_info=(type(error), error, error.__traceback__),
            )


def _cancellation_safe_adapter_close(self):
    """Start cleanup when SQLAlchemy invalidates from an already-cancelled task.

    ``await_only`` cannot start a coroutine once the current task has a pending
    cancellation, so the ordinary adapter close would be skipped entirely.
    A background task owns the close instead; the raw sqlite3 handle must not
    be dropped just because its owner is unwinding.
    """
    task = asyncio.current_task()
    if task is not None and task.cancelling():
        close_task = asyncio.create_task(self._connection.close())
        _BACKGROUND_CLOSES.add(close_task)
        close_task.add_done_callback(_background_close_done)
        return
    return _original_adapter_close(self)


AsyncAdapt_aiosqlite_connection.close = _cancellation_safe_adapter_close


class CancellationSafeAiosqliteConnection(aiosqlite.Connection):
    """Close the underlying SQLite handle even if the closer is cancelled.

    SQLAlchemy invalidates a connection when a DB await is cancelled.  The
    invalidation then calls ``close()`` from the already-cancelled task.  A
    plain aiosqlite close drops its reference to the sqlite3 connection in a
    ``finally`` block when that await is cancelled, leaving the raw handle
    open with its write transaction.  Run the real close in its own task and
    drain it before propagating cancellation.
    """

    async def close(self):
        if self._connection is None:
            return
        task = asyncio.create_task(super().close())
        await _drain(task)


class CancellationSafeSession(AsyncSession):
    """Drain DB work and session close before propagating cancellation."""

    async def execute(self, *args, **kwargs):
        return await _cancellation_safe_db(super().execute(*args, **kwargs))

    async def get(self, *args, **kwargs):
        return await _cancellation_safe_db(super().get(*args, **kwargs))

    async def scalar(self, *args, **kwargs):
        return await _cancellation_safe_db(super().scalar(*args, **kwargs))

    async def scalars(self, *args, **kwargs):
        return await _cancellation_safe_db(super().scalars(*args, **kwargs))

    async def commit(self):
        return await _cancellation_safe_db(super().commit())

    async def flush(self, *args, **kwargs):
        return await _cancellation_safe_db(super().flush(*args, **kwargs))

    async def rollback(self):
        return await _cancellation_safe_db(super().rollback())

    async def __aexit__(self, exc_type, exc, tb):
        task = asyncio.create_task(self.close())
        try:
            await _drain(task)
        except asyncio.CancelledError:
            if exc_type is None:
                raise
        return False


async def _cancellation_safe_connect(database, *, iter_chunk_size=64, **kwargs):
    """aiosqlite creator used by SQLAlchemy for cancellation-safe cleanup."""
    if isinstance(database, bytes):
        database = database.decode('utf-8')

    def connector():
        return sqlite3.connect(database, **kwargs)

    connection = CancellationSafeAiosqliteConnection(connector, iter_chunk_size)
    connection.daemon = True
    return await connection


_ADDITIVE_V2_COLUMNS = {
    "expert_responses": {
        "finish_reason": "VARCHAR(80)",
    },
    "collective_results": {
        "finish_reason": "VARCHAR(80)",
        "truncated": "BOOLEAN",
    },
    "model_call_attempts": {
        "response_id": "VARCHAR(200)",
        "finish_reason": "VARCHAR(80)",
        "response_metadata": "TEXT",
    },
}


async def _add_missing_v2_columns(conn):
    """Add diagnostic columns to an existing database without touching rows."""
    def add(sync_conn):
        for table, columns in _ADDITIVE_V2_COLUMNS.items():
            existing = {
                row[1]
                for row in sync_conn.exec_driver_sql(f'PRAGMA table_info("{table}")')
            }
            for name, sql_type in columns.items():
                if name not in existing:
                    sync_conn.exec_driver_sql(
                        f'ALTER TABLE "{table}" ADD COLUMN "{name}" {sql_type}'
                    )
    await conn.run_sync(add)


async def init_db(url):
    engine=create_async_engine(url, connect_args={
        'timeout': 5,
        'async_creator_fn': _cancellation_safe_connect,
    })
    try:
        @event.listens_for(engine.sync_engine, 'connect')
        def _sqlite(dbapi_conn, _):
            cur=dbapi_conn.cursor(); cur.execute('PRAGMA foreign_keys=ON'); cur.execute('PRAGMA synchronous=NORMAL'); cur.close()
        # Register the Protocol v2 tables before creating the current schema.
        from . import collective_db  # noqa: F401
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
            await _add_missing_v2_columns(conn)
        async with engine.connect() as conn:
            await conn.exec_driver_sql('PRAGMA journal_mode=WAL')
        return engine, async_sessionmaker(engine, class_=CancellationSafeSession, expire_on_commit=False)
    except BaseException:
        # Ownership transfers to the caller only after successful initialization.
        try:await engine.dispose()
        except BaseException:
            logging.getLogger('startup').exception('startup cleanup failed resource=dispose')
        raise
