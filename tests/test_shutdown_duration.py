from datetime import timedelta

import pytest

from app.config import Settings
from app.db import CouncilSession, elapsed_ms, utcnow
from app.main import create_app


@pytest.mark.asyncio
@pytest.mark.parametrize("age", [60, None, -60], ids=["minute", "not-started", "future"])
async def test_shutdown_duration_uses_saved_timestamps(tmp_path, age):
    settings = Settings(_env_file=None,
                        database_url=f"sqlite+aiosqlite:///{tmp_path}/duration.db")
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        async with app.state.sessions() as db:
            db.add(CouncilSession(
                id="unfinished", question="Q", min_success=2,
                status="pending" if age is None else "running",
                started_at=None if age is None else utcnow() - timedelta(seconds=age),
            ))
            await db.commit()
    try:
        async with app.state.sessions() as db:
            row = await db.get(CouncilSession, "unfinished")
            assert row.status == "interrupted"
            assert row.finished_at is not None
            # Same helper and persisted SQLite dates as startup recovery.
            assert row.duration_ms == elapsed_ms(row.started_at, row.finished_at)
            if age == 60:
                assert 60_000 <= row.duration_ms < 65_000
            elif age is None:
                assert row.duration_ms is None
            else:
                assert row.duration_ms == 0
    finally:
        await app.state.engine.dispose()
