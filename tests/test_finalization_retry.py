import asyncio
import logging

import pytest
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession

from app.main import TaskManager
from test_reliability import council, snapshot, saved_expert, assert_terminal


@pytest.mark.asyncio
@pytest.mark.parametrize("cause", ["cancel", "deadline", "internal", "success", "all_fail", "judge_error"])
async def test_finalization_recovers_after_database_returns(council, monkeypatch, caplog, cause):
    orch, sid = council
    if cause == "deadline":
        orch.s.council_budget = 1.0
    if cause == "all_fail":
        from app.ai import AIError
        generate = orch.ai.generate

        async def fail_remaining(routes, *args):
            result = await generate(routes, *args)
            if routes[0].provider != "groq":
                raise AIError("provider_unavailable", "original provider failure")
            return result

        monkeypatch.setattr(orch.ai, "generate", fail_remaining)
    manager = TaskManager(1)
    failed, recovered = asyncio.Event(), asyncio.Event()
    original_commit = AsyncSession.commit
    attempts = 0

    async def commit(db):
        nonlocal attempts
        # Fail the actual terminal transaction, not AI calls or answer writes.
        if any(getattr(row, "phase", None) == "finished" for row in db.dirty):
            attempts += 1
            if not recovered.is_set():
                failed.set()
                raise OperationalError("test", {}, Exception("temporary SQLite outage"))
        await original_commit(db)

    with caplog.at_level(logging.WARNING):
        manager.register(sid, orch.run(sid))
        task = manager.tasks[sid]
        try:
            await saved_expert(orch, sid)
            monkeypatch.setattr(AsyncSession, "commit", commit)
            if cause == "cancel":
                task.cancel()
            elif cause == "internal":
                def broken(*args):
                    raise RuntimeError("original processing failure")
                monkeypatch.setattr(orch, "_synthesis_input", broken)
                orch.ai.release.set()
            elif cause in {"success", "all_fail", "judge_error"}:
                orch.ai.mode = cause
                orch.ai.release.set()
            async with asyncio.timeout(2):
                await failed.wait()
            await asyncio.sleep(0.02)
            assert sid in manager.tasks, "Finalization lost its owner before DB recovery"
            if cause == "cancel":
                task.cancel()  # Retry ownership must also survive repeated cancellation.
            recovered.set()
            if cause == "cancel":
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                await task
            await asyncio.sleep(0)
        finally:
            recovered.set()
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    row, experts, judge = await snapshot(orch, sid)
    assert attempts >= 2
    assert row.status == {"cancel": "interrupted", "success": "completed"}.get(cause, "partial")
    assert row.error_code == {"cancel": "process_interrupted", "deadline": "deadline_exceeded",
                              "internal": "internal_error", "success": None,
                              "all_fail": "insufficient_coverage", "judge_error": "internal_error"}[cause]
    assert row.error_message == {"cancel": "Execution stopped", "deadline": "Council time budget exceeded",
                                 "internal": "Council processing failed", "success": None,
                                 "all_fail": "No independently established winner",
                                 "judge_error": "Council processing failed"}[cause]
    assert any(e.status == "succeeded" and e.text == "saved-groq" and e.actual_provider == "groq"
               and e.actual_model for e in experts)
    assert_terminal(orch, row, experts, judge)
    assert not manager.tasks
    assert "temporary SQLite outage" in caplog.text
    if cause == "internal":
        assert "original processing failure" in caplog.text


@pytest.mark.asyncio
async def test_top_level_finalization_failure_keeps_owner_boundary(council, monkeypatch):
    orch, sid = council
    orch.finalization_retry_delay = 0
    calls = []
    error = OperationalError("test", {}, Exception("top-level unavailable"))

    async def broken_run(*args):
        raise RuntimeError("processing failed")

    async def broken_finish(sid, status, code, msg, start):
        calls.append((status, code))
        raise error

    monkeypatch.setattr(orch, "_run", broken_run)
    monkeypatch.setattr(orch, "_finish", broken_finish)
    with pytest.raises(OperationalError) as caught:
        await orch.run(sid)
    assert caught.value is error
    assert calls == [(None, "internal_error")] * orch.finalization_attempts


@pytest.mark.asyncio
async def test_top_level_cancel_finalization_failure_keeps_owner_boundary(council, monkeypatch):
    orch, sid = council
    orch.finalization_retry_delay = 0
    calls = []
    error = OperationalError("test", {}, Exception("cancel finalization unavailable"))

    async def cancelled_run(*args):
        raise asyncio.CancelledError

    async def broken_finish(sid, status, code, msg, start):
        calls.append((status, code))
        raise error

    monkeypatch.setattr(orch, "_run", cancelled_run)
    monkeypatch.setattr(orch, "_finish", broken_finish)
    with pytest.raises(OperationalError) as caught:
        await orch.run(sid)
    assert caught.value is error
    assert calls == [("interrupted", "process_interrupted")] * orch.finalization_attempts


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["operational", "timeout", "programming"])
async def test_finalization_retries_are_bounded(council, monkeypatch, caplog, failure):
    orch, sid = council
    orch.finalization_retry_delay = 0
    calls = 0
    original = OperationalError("test", {}, Exception("first storage error"))

    async def broken(*args):
        nonlocal calls
        calls += 1
        if failure == "programming":
            raise ValueError("not retryable")
        if failure == "timeout":
            raise TimeoutError("write timed out")
        raise original

    monkeypatch.setattr(orch, "_finish", broken)
    expected = {"operational": OperationalError, "timeout": TimeoutError, "programming": ValueError}[failure]
    with caplog.at_level(logging.WARNING), pytest.raises(expected) as error:
        async with asyncio.timeout(1):
            await orch._settle(sid, "interrupted", "process_interrupted", "Execution stopped", 0)
    assert calls == (1 if failure == "programming" else orch.finalization_attempts)
    if failure == "operational":
        assert error.value is original
        assert "first storage error" in caplog.text
        assert "cause=process_interrupted" in caplog.text
    assert not [t for t in asyncio.all_tasks() if t.get_name() == f"{sid}-finalize"]


@pytest.mark.asyncio
async def test_finalization_total_time_is_bounded(council, monkeypatch):
    orch, sid = council
    orch.finalization_timeout = 0.05
    orch.finalization_retry_delay = 1
    exited = asyncio.Event()

    async def blocked(*args):
        try:
            await asyncio.Event().wait()
        finally:
            exited.set()

    monkeypatch.setattr(orch, "_finish", blocked)
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(1):
            await orch._settle(sid, "interrupted", "process_interrupted", "Execution stopped", 0)
    assert exited.is_set()
    assert not [t for t in asyncio.all_tasks() if t.get_name() == f"{sid}-finalize"]
