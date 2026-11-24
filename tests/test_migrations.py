"""All migrations run only on disposable SQLite files, never the working DB."""
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from sqlalchemy import select

from app.db import init_db, CouncilSession, ExpertResponse, JudgeResponse
from app.collective_db import PeerReview, ReviewBatch, CollectiveResult
from app import migrations

# Exact original column definitions, independent of the upgraded ORM metadata.
LEGACY = """
CREATE TABLE council_sessions (
 id VARCHAR(36) NOT NULL PRIMARY KEY, created_at DATETIME NOT NULL,
 updated_at DATETIME NOT NULL, started_at DATETIME, finished_at DATETIME,
 question TEXT NOT NULL, status VARCHAR(20) NOT NULL, phase VARCHAR(40) NOT NULL,
 error_code VARCHAR(80), error_message VARCHAR(300), duration_ms INTEGER,
 min_success INTEGER NOT NULL, retry_of_session_id VARCHAR(36));
CREATE INDEX ix_council_sessions_created_at ON council_sessions(created_at);
CREATE INDEX ix_council_sessions_status ON council_sessions(status);
CREATE TABLE expert_responses (
 id INTEGER NOT NULL PRIMARY KEY, session_id VARCHAR(36) NOT NULL REFERENCES council_sessions(id) ON DELETE CASCADE,
 expert_slot VARCHAR(50) NOT NULL, requested_provider VARCHAR(50) NOT NULL,
 requested_model VARCHAR(150) NOT NULL, actual_provider VARCHAR(50), actual_model VARCHAR(150),
 status VARCHAR(20) NOT NULL, text TEXT, error_code VARCHAR(80), error_message VARCHAR(300),
 started_at DATETIME, finished_at DATETIME, duration_ms INTEGER, truncated BOOLEAN NOT NULL);
CREATE INDEX ix_expert_responses_session_id ON expert_responses(session_id);
CREATE UNIQUE INDEX ux_expert_session_slot ON expert_responses(session_id,expert_slot);
CREATE TABLE judge_responses (
 session_id VARCHAR(36) NOT NULL PRIMARY KEY REFERENCES council_sessions(id) ON DELETE CASCADE,
 requested_provider VARCHAR(50) NOT NULL, requested_model VARCHAR(150) NOT NULL,
 actual_provider VARCHAR(50), actual_model VARCHAR(150), status VARCHAR(20) NOT NULL,
 text TEXT, error_code VARCHAR(80), error_message VARCHAR(300), started_at DATETIME,
 finished_at DATETIME, duration_ms INTEGER, truncated BOOLEAN NOT NULL);
"""
STAMP = '2026-01-02 03:04:05.123456'


def legacy(path, wal=False):
    conn = sqlite3.connect(path)
    conn.execute('PRAGMA foreign_keys=ON')
    if wal:
        conn.execute('PRAGMA journal_mode=WAL')
        conn.execute('PRAGMA wal_autocheckpoint=0')
    conn.executescript(LEGACY)
    conn.execute('INSERT INTO council_sessions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)',
                 ('s', STAMP, STAMP, STAMP, STAMP, 'original question', 'partial',
                  'finished', 'old_error', 'old message', 1200, 2, None))
    for slot in 'ABCD':
        conn.execute('INSERT INTO expert_responses VALUES (NULL,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                     ('s', slot, 'requested', 'model', 'actual', 'actual-model',
                      'succeeded', 'original code ' + slot, None, None, STAMP, STAMP, 100, 0))
    conn.execute('INSERT INTO judge_responses VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)',
                 ('s', 'requested', 'judge', 'actual', 'judge-actual', 'succeeded',
                  'original verdict', None, None, STAMP, STAMP, 200, 0))
    conn.commit()
    return conn


def snapshot(conn):
    return {table: conn.execute(f'SELECT * FROM {table} ORDER BY 1').fetchall()
            for table in ('council_sessions', 'expert_responses', 'judge_responses')}


async def upgrade(path):
    engine, sessions = await init_db(f'sqlite+aiosqlite:///{path}')
    return engine, sessions


@pytest.mark.asyncio
async def test_legacy_history_and_idempotence(tmp_path):
    path = tmp_path / 'old.db'
    with closing(legacy(path)) as conn:
        before = snapshot(conn)
    engine, sessions = await upgrade(path)
    try:
        async with sessions() as db:
            session = await db.get(CouncilSession, 's')
            assert (session.protocol_version, session.task_type, session.config_snapshot) == (1, 'general', '{}')
            assert session.created_at.isoformat(' ') == STAMP
            assert session.status == 'partial'
            experts = (await db.scalars(select(ExpertResponse))).all()
            assert len(experts) == 4
            assert all(not e.identity_confirmed and e.canonical_model_id is None for e in experts)
            assert (await db.get(JudgeResponse, 's')).text == 'original verdict'
        with sqlite3.connect(path) as conn:
            after = snapshot(conn)
            assert [r[:-3] for r in after['council_sessions']] == before['council_sessions']
            assert [r[:-3] for r in after['expert_responses']] == before['expert_responses']
            assert after['judge_responses'] == before['judge_responses']
            assert conn.execute('PRAGMA foreign_key_check').fetchall() == []
            assert conn.execute('SELECT count(*) FROM peer_reviews').fetchone() == (0,)
    finally:
        await engine.dispose()
    backups = list(tmp_path.glob('*.bak'))
    assert len(backups) == 1
    engine, _ = await upgrade(path)
    await engine.dispose()
    assert list(tmp_path.glob('*.bak')) == backups
    with sqlite3.connect(path) as conn:
        assert snapshot(conn) == after
        assert conn.execute('PRAGMA user_version').fetchone() == (migrations.SCHEMA_VERSION,)


@pytest.mark.asyncio
async def test_new_database_and_partial_storage(tmp_path):
    path = tmp_path / 'new.db'
    engine, sessions = await upgrade(path)
    try:
        async with sessions() as db:
            db.add(CouncilSession(id='new', question='q', min_success=2, protocol_version=2))
            await db.commit()
            for slot in 'ABCD':
                db.add(ExpertResponse(session_id='new', expert_slot=slot,
                                      requested_provider='p', requested_model='m'))
            await db.commit()
            db.add(ReviewBatch(session_id='new', reviewer_slot='A'))
            for reviewer in 'ABCD':
                for target in 'ABCD':
                    if reviewer != target:
                        db.add(PeerReview(session_id='new', reviewer_slot=reviewer, target_slot=target))
            db.add(CollectiveResult(session_id='new', selection_reason='unresolved_capability_tie'))
            await db.commit()
            rows = (await db.scalars(select(PeerReview))).all()
            assert len(rows) == 12
            assert all(r.score is None and r.correctness is None for r in rows)
            assert (await db.get(CollectiveResult, 'new')).winner_slot is None
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_ddl_failure_rolls_back_and_keeps_backup(tmp_path, monkeypatch):
    path = tmp_path / 'failure.db'
    with closing(legacy(path)) as conn:
        before = snapshot(conn)
        schema = conn.execute("SELECT sql FROM sqlite_master ORDER BY name").fetchall()
    original = migrations._upgrade

    def broken(connection):
        original(connection)
        connection.exec_driver_sql('CREATE TABLE must_rollback (id INTEGER)')
        connection.exec_driver_sql('INVALID DDL')

    monkeypatch.setattr(migrations, '_upgrade', broken)
    with pytest.raises(Exception, match='INVALID'):
        await upgrade(path)
    with sqlite3.connect(path) as conn:
        assert snapshot(conn) == before
        assert conn.execute("SELECT sql FROM sqlite_master ORDER BY name").fetchall() == schema
        assert conn.execute('PRAGMA user_version').fetchone() == (0,)
        assert conn.execute('PRAGMA integrity_check').fetchone() == ('ok',)
    assert len(list(tmp_path.glob('*.bak'))) == 1


@pytest.mark.asyncio
async def test_unknown_future_version_blocks_startup_without_changes(tmp_path):
    path = tmp_path / 'future.db'
    with closing(legacy(path)) as conn:
        conn.execute('PRAGMA user_version=99')
    before = path.read_bytes()
    with pytest.raises(migrations.MigrationError, match='newer.*startup blocked'):
        await upgrade(path)
    assert path.read_bytes() == before
    assert not list(tmp_path.glob('*.bak'))


@pytest.mark.asyncio
async def test_wal_backup_contains_committed_history(tmp_path):
    path = tmp_path / 'wal.db'
    writer = legacy(path, wal=True)
    try:
        writer.execute("UPDATE expert_responses SET text='committed in WAL' WHERE expert_slot='A'")
        writer.commit()
        assert Path(str(path) + '-wal').stat().st_size > 0
        before = snapshot(writer)
        engine, _ = await upgrade(path)
        await engine.dispose()
        backup, = tmp_path.glob('*.bak')
        with sqlite3.connect(backup) as conn:
            assert snapshot(conn) == before
            assert conn.execute('PRAGMA user_version').fetchone() == (0,)
            assert conn.execute('PRAGMA integrity_check').fetchone() == ('ok',)
    finally:
        writer.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('change', [
    "reviewer_slot='A', target_slot='A'",
    "target_slot='missing'", "session_id='missing'", "status='invented'",
    'correctness=101', 'reasoning=-1', 'completeness=0.5',
    'instruction_adherence=101', 'score=-1', "status='succeeded'",
])
async def test_peer_checks_and_foreign_keys(tmp_path, change):
    path = tmp_path / 'checks.db'
    legacy(path).close()
    engine, _ = await upgrade(path)
    await engine.dispose()
    with sqlite3.connect(path) as conn:
        conn.execute('PRAGMA foreign_keys=ON')
        conn.execute("INSERT INTO peer_reviews(session_id,reviewer_slot,target_slot,status,created_at,updated_at) VALUES ('s','A','B','pending',?,?)", (STAMP, STAMP))
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(f'UPDATE peer_reviews SET {change}')


@pytest.mark.asyncio
async def test_unique_constraints(tmp_path):
    path = tmp_path / 'unique.db'
    legacy(path).close()
    engine, _ = await upgrade(path)
    await engine.dispose()
    with sqlite3.connect(path) as conn:
        conn.execute('PRAGMA foreign_keys=ON')
        for sql, params in [
            ("INSERT INTO review_batches(session_id,reviewer_slot) VALUES ('s','A')", ()),
            ("INSERT INTO peer_reviews(session_id,reviewer_slot,target_slot,created_at,updated_at) VALUES ('s','A','B',?,?)", (STAMP, STAMP)),
            ("INSERT INTO collective_results(session_id,created_at,updated_at) VALUES ('s',?,?)", (STAMP, STAMP)),
        ]:
            conn.execute(sql, params)
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(sql, params)

