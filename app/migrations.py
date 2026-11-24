"""Versioned SQLite startup migration. Never run against a live multi-worker app.

Version 0 is the original unversioned schema (or an empty database); version 1
adds storage for protocol 2. Schema version and session protocol are distinct.
Backups are retained beside the database, including when migration rolls back.
"""
import asyncio
from contextlib import closing
import sqlite3
import time
from pathlib import Path
from uuid import uuid4

from sqlalchemy import inspect, text

SCHEMA_VERSION = 1


class MigrationError(RuntimeError):
    pass


def _backup(database: str) -> Path:
    source_path = Path(database)
    destination = source_path.with_name(source_path.name + f'.pre-v1-{uuid4().hex}.bak')
    # backup includes committed WAL pages. The caller holds a RESERVED write
    # lock on another connection, so no writer can race the snapshot and DDL.
    deadline = time.monotonic() + 60

    def progress(status, remaining, total):
        if time.monotonic() > deadline:
            raise MigrationError('SQLite backup exceeded 60 seconds; migration refused')

    with closing(sqlite3.connect(source_path.as_uri() + '?mode=ro', uri=True, timeout=5)) as source:
        with closing(sqlite3.connect(destination)) as target:
            source.backup(target, pages=256, progress=progress, sleep=0.05)
    return destination


def _upgrade(connection):
    from .db import Base
    from . import collective_db  # register storage models, not execution rules

    tables = set(connection.exec_driver_sql(
        "SELECT name FROM sqlite_master WHERE type='table'").scalars())
    legacy = {'council_sessions', 'expert_responses', 'judge_responses'}
    if tables and not legacy.issubset(tables):
        raise MigrationError('Unrecognized legacy SQLite schema; migration refused')
    if legacy.issubset(tables):
        added_columns = {
            'council_sessions': {'protocol_version', 'task_type', 'config_snapshot'},
            'expert_responses': {'canonical_model_id', 'identity_source', 'identity_confirmed'},
            'judge_responses': set(),
        }
        inspector = inspect(connection)
        for table in legacy:
            required = set(Base.metadata.tables[table].columns.keys()) - added_columns[table]
            actual = {column['name'] for column in inspector.get_columns(table)}
            if not required.issubset(actual):
                raise MigrationError(f'Incompatible legacy table {table}: missing required columns')
            if actual & added_columns[table]:
                raise MigrationError(f'Unversioned upgraded table {table}; migration refused')
        additions = {
            'council_sessions': (
                "protocol_version INTEGER NOT NULL DEFAULT 1 CHECK(protocol_version IN (1,2))",
                "task_type VARCHAR(80) NOT NULL DEFAULT 'general' CHECK(length(trim(task_type))>0)",
                "config_snapshot TEXT NOT NULL DEFAULT '{}'",
            ),
            'expert_responses': (
                'canonical_model_id VARCHAR(200)',
                'identity_source VARCHAR(300)',
                'identity_confirmed BOOLEAN NOT NULL DEFAULT 0 CHECK(identity_confirmed IN (0,1) '
                'AND (identity_confirmed=0 OR (canonical_model_id IS NOT NULL '
                'AND length(trim(canonical_model_id))>0 AND identity_source IS NOT NULL '
                'AND length(trim(identity_source))>0)))',
            ),
        }
        for table, definitions in additions.items():
            for definition in definitions:
                connection.exec_driver_sql(f'ALTER TABLE {table} ADD COLUMN {definition}')
    Base.metadata.create_all(connection)


async def migrate(connection):
    """Migrate on an exclusively owned startup connection, before recovery.

    Explicit BEGIN is required: sqlite3 legacy transaction mode does not start
    transactions for DDL. In-memory databases have no on-disk history to back up.
    """
    version = await connection.scalar(text('PRAGMA user_version'))
    if version > SCHEMA_VERSION:
        raise MigrationError(f'SQLite schema version {version} is newer than supported {SCHEMA_VERSION}; startup blocked')
    if version < 0:
        raise MigrationError(f'Unsupported SQLite schema version {version}; startup blocked')
    if version == SCHEMA_VERSION:
        await connection.rollback()
        return None
    await connection.rollback()
    await connection.exec_driver_sql('BEGIN IMMEDIATE')
    backup = None
    try:
        # Recheck after obtaining the writer lock (another startup may have won).
        version = await connection.scalar(text('PRAGMA user_version'))
        if version > SCHEMA_VERSION:
            raise MigrationError('SQLite schema became newer than supported; startup blocked')
        if version < 0:
            raise MigrationError(f'Unsupported SQLite schema version {version}; startup blocked')
        if version == SCHEMA_VERSION:
            await connection.rollback()
            return None
        databases = (await connection.exec_driver_sql('PRAGMA database_list')).all()
        database = next(row[2] for row in databases if row[1] == 'main')
        if database:
            # Await the worker even on cancellation before releasing the lock.
            task = asyncio.create_task(asyncio.to_thread(_backup, database))
            cancelled = False
            while not task.done():
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    cancelled = True
            backup = task.result()
            if cancelled:
                raise asyncio.CancelledError
        await connection.run_sync(_upgrade)
        if (await connection.exec_driver_sql('PRAGMA foreign_key_check')).first():
            raise MigrationError('SQLite foreign key integrity check failed')
        await connection.exec_driver_sql(f'PRAGMA user_version={SCHEMA_VERSION}')
        await connection.commit()
        return backup
    except BaseException:
        await connection.rollback()
        raise
