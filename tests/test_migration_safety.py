"""Failure boundaries and identity constraints for stage 2 storage."""
import sqlite3
from contextlib import closing

import pytest

from app import migrations
from app.config import Settings
from app.db import init_db
from app.main import create_app
from test_migrations import legacy, snapshot, STAMP


@pytest.mark.asyncio
async def test_negative_version_is_rejected(tmp_path):
    path = tmp_path / 'negative.db'
    with closing(legacy(path)) as db:
        db.execute('PRAGMA user_version=-1')
    before = path.read_bytes()
    with pytest.raises(migrations.MigrationError, match='Unsupported'):
        await init_db(f'sqlite+aiosqlite:///{path}')
    assert path.read_bytes() == before


@pytest.mark.asyncio
async def test_incompatible_legacy_columns_do_not_get_version_stamp(tmp_path):
    path = tmp_path / 'incompatible.db'
    with closing(legacy(path)) as db:
        db.execute('ALTER TABLE council_sessions DROP COLUMN question')
        db.commit()
        schema = db.execute('SELECT sql FROM sqlite_master ORDER BY name').fetchall()
    with pytest.raises(migrations.MigrationError, match='missing required columns'):
        await init_db(f'sqlite+aiosqlite:///{path}')
    with closing(sqlite3.connect(path)) as db:
        assert db.execute('PRAGMA user_version').fetchone() == (0,)
        assert db.execute('SELECT sql FROM sqlite_master ORDER BY name').fetchall() == schema


@pytest.mark.asyncio
async def test_backup_failure_prevents_any_ddl(tmp_path, monkeypatch):
    path = tmp_path / 'backup_failure.db'
    with closing(legacy(path)) as db:
        before = snapshot(db)
        schema = db.execute('SELECT sql FROM sqlite_master ORDER BY name').fetchall()

    def fail_backup(database):
        raise OSError('backup unavailable')

    monkeypatch.setattr(migrations, '_backup', fail_backup)
    with pytest.raises(OSError, match='backup unavailable'):
        await init_db(f'sqlite+aiosqlite:///{path}')
    with closing(sqlite3.connect(path)) as db:
        assert snapshot(db) == before
        assert db.execute('SELECT sql FROM sqlite_master ORDER BY name').fetchall() == schema
        assert db.execute('PRAGMA user_version').fetchone() == (0,)


@pytest.mark.asyncio
async def test_future_version_never_reaches_ready_or_ai_constructor(tmp_path, monkeypatch):
    path = tmp_path / 'future.db'
    with closing(legacy(path)) as db:
        db.execute('PRAGMA user_version=99')

    def no_ai():
        pytest.fail('AI must not be constructed before successful migration')

    monkeypatch.setattr('app.main.FreeLMClient', no_ai)
    app = create_app(Settings(_env_file=None, database_url=f'sqlite+aiosqlite:///{path}'))
    with pytest.raises(migrations.MigrationError):
        async with app.router.lifespan_context(app):
            pytest.fail('startup must not succeed')
    assert not app.state.ready


@pytest.mark.asyncio
@pytest.mark.parametrize('table,columns,values', [
    ('review_batches', 'session_id,reviewer_slot,status', "'s','A','unknown'"),
    ('review_batches', 'session_id,reviewer_slot,identity_confirmed', "'s','A',1"),
    ('review_batches', 'session_id,reviewer_slot', "'s','unknown'"),
    ('collective_results', 'session_id,status', "'s','unknown'"),
    ('collective_results', 'session_id,synthesis_status', "'s','unknown'"),
    ('collective_results', 'session_id,winner_slot', "'s','unknown'"),
    ('collective_results', 'session_id,identity_confirmed', "'s',1"),
])
async def test_batch_and_result_constraints(tmp_path, table, columns, values):
    path = tmp_path / 'constraints.db'
    legacy(path).close()
    engine, _ = await init_db(f'sqlite+aiosqlite:///{path}')
    await engine.dispose()
    with closing(sqlite3.connect(path)) as db:
        db.execute('PRAGMA foreign_keys=ON')
        if table == 'collective_results':
            columns += ',created_at,updated_at'
            values += f",'{STAMP}','{STAMP}'"
        with pytest.raises(sqlite3.IntegrityError):
            db.execute(f'INSERT INTO {table}({columns}) VALUES ({values})')
