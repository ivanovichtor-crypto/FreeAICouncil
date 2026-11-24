import logging
from datetime import datetime, timezone
from uuid import uuid4
from sqlalchemy import (String, Text, DateTime, Integer, Boolean, ForeignKey,
                        Index, CheckConstraint, event)
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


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

async def init_db(url):
    engine=create_async_engine(url, connect_args={'timeout':5})
    try:
        @event.listens_for(engine.sync_engine, 'connect')
        def _sqlite(dbapi_conn, _):
            cur=dbapi_conn.cursor(); cur.execute('PRAGMA foreign_keys=ON'); cur.execute('PRAGMA synchronous=NORMAL'); cur.close()
        from .migrations import migrate
        async with engine.connect() as conn:
            await migrate(conn)
            await conn.exec_driver_sql('PRAGMA journal_mode=WAL')
        return engine, async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    except BaseException:
        # Ownership transfers to the caller only after successful initialization.
        try:await engine.dispose()
        except BaseException:
            logging.getLogger('startup').exception('startup cleanup failed resource=dispose')
        raise
