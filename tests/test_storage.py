import asyncio
import json
import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest
from sqlalchemy import inspect, select

from app.ai import AIError, TookenClient
from app.collective_ai import CollectiveAI
from app.collective_db import ModelCallAttempt
from app.collective_store import record_attempt, update
from app.config import MODEL_DEEPSEEK
from app.db import CouncilSession, ExpertResponse, init_db
from collective_fakes import configured


@pytest.mark.asyncio
async def test_fresh_database_is_repeatably_initialized_with_attempt_journal(tmp_path):
    url = f"sqlite+aiosqlite:///{tmp_path}/fresh.db"
    for _ in range(2):
        engine, sessions = await init_db(url)
        try:
            async with engine.connect() as connection:
                tables = await connection.run_sync(
                    lambda sync: inspect(sync).get_table_names())
                expert_columns = await connection.run_sync(
                    lambda sync: {c["name"] for c in inspect(sync).get_columns(
                        "expert_responses")})
                result_columns = await connection.run_sync(
                    lambda sync: {c["name"] for c in inspect(sync).get_columns(
                        "collective_results")})
                attempt_columns = await connection.run_sync(
                    lambda sync: {c["name"] for c in inspect(sync).get_columns(
                        "model_call_attempts")})
            assert {"council_sessions", "expert_responses", "judge_responses",
                    "review_batches", "peer_reviews", "collective_results",
                    "model_call_attempts"} <= set(tables)
            assert "finish_reason" in expert_columns
            assert {"finish_reason", "truncated"} <= result_columns
            assert {"response_id", "finish_reason", "response_metadata"} <= attempt_columns
        finally:
            await engine.dispose()


@pytest.mark.asyncio
async def test_attempt_storage_contains_metadata_but_no_prompt_or_key(tmp_path):
    engine, sessions = await init_db(f"sqlite+aiosqlite:///{tmp_path}/journal.db")
    try:
        async with sessions() as db:
            db.add(CouncilSession(id="s", question="Q", min_success=2))
            await db.commit()
        now = datetime.now(timezone.utc)
        secret = "never-store-this-key"
        await record_attempt(sessions, {
            "session_id": "s", "expert_slot": "expert_a", "stage": "generation",
            "requested_model": MODEL_DEEPSEEK, "attempt_number": 1,
            "succeeded": False, "http_status": 429, "actual_model": None,
            "error_code": "rate_limited", "error_message": "AI gateway rate limit exceeded",
            "prompt_tokens": None, "completion_tokens": None, "total_tokens": None,
            "usage_source": "unavailable", "cost": None, "cost_unit": None,
            "dispatched": True, "consumption_uncertain": True,
            "duration_ms": 12, "started_at": now, "finished_at": now,
        })
        async with sessions() as db:
            row = await db.scalar(select(ModelCallAttempt))
            values = {column.name: getattr(row, column.name)
                      for column in ModelCallAttempt.__table__.columns}
        assert values["requested_model"] == MODEL_DEEPSEEK
        assert values["succeeded"] is False and values["http_status"] == 429
        assert values["consumption_uncertain"] is True
        assert values["prompt_tokens"] is None
        assert secret not in str(values)
        assert "prompt" not in {name.lower() for name in values}
        assert "authorization" not in values
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_first_successful_generation_is_not_overwritten(tmp_path):
    engine, sessions = await init_db(f"sqlite+aiosqlite:///{tmp_path}/first.db")
    try:
        async with sessions() as db:
            db.add(CouncilSession(id="s", question="Q", min_success=2,
                                  protocol_version=2))
            db.add(ExpertResponse(
                session_id="s", expert_slot="expert_a",
                requested_provider="tooken", requested_model=MODEL_DEEPSEEK,
            ))
            await db.commit()
        await update(sessions, ExpertResponse, "s", "expert_a", status="running")
        assert await update(sessions, ExpertResponse, "s", "expert_a",
                            status="succeeded", text="first") is True
        assert await update(sessions, ExpertResponse, "s", "expert_a",
                            status="succeeded", text="second") is False
        async with sessions() as db:
            row = await db.scalar(select(ExpertResponse).where(
                ExpertResponse.session_id == "s"))
            assert row.status == "succeeded" and row.text == "first"
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_invalid_response_metadata_is_persisted_without_reasoning_text(tmp_path):
    engine, sessions = await init_db(f"sqlite+aiosqlite:///{tmp_path}/failure.db")
    calls = []
    try:
        async with sessions() as db:
            db.add(CouncilSession(id="s", question="Q", min_success=2))
            await db.commit()

        async def handler(request):
            calls.append(request)
            return httpx.Response(200, json={
                "id": "resp_failure", "model": "gateway-label",
                "choices": [{
                    "message": {"role": "assistant", "content": None,
                                "reasoning_content": "PRIVATE_REASONING"},
                    "finish_reason": "length",
                }],
                "usage": {"prompt_tokens": 11, "completion_tokens": 7,
                          "total_tokens": 18,
                          "completion_tokens_details": {"reasoning_tokens": 4}},
                "platform": {"credits_consumed": "0.4"},
            })

        api = TookenClient("auth-secret", timeout=5,
                           transport=httpx.MockTransport(handler))

        async def save(values):
            await record_attempt(sessions, values)

        dispatch = CollectiveAI(
            configured(token_budget=5000, generation_token_budget=5000,
                       synthesis_token_budget=0, synthesis_token_reserve=0,
                       token_safety_margin=0),
            api, asyncio.Semaphore(1), record_attempt=save, session_id="s",
        )
        try:
            with pytest.raises(AIError) as caught:
                await dispatch.generate("expert_b", "generation", "s", "p", 4096)
        finally:
            await api.close()
        assert caught.value.code == "invalid_response"
        assert len(calls) == 1
        async with sessions() as db:
            row = await db.scalar(select(ModelCallAttempt))
        values = {column.name: getattr(row, column.name)
                  for column in ModelCallAttempt.__table__.columns}
        assert values["succeeded"] is False and values["http_status"] == 200
        assert values["actual_model"] == "gateway-label"
        assert values["response_id"] == "resp_failure"
        assert values["finish_reason"] == "length"
        assert (values["prompt_tokens"], values["completion_tokens"],
                values["total_tokens"]) == (11, 7, 18)
        assert values["usage_source"] == "provider_response"
        assert values["consumption_uncertain"] is False
        metadata = json.loads(values["response_metadata"])
        assert metadata["content_present"] is True
        assert metadata["content_type"] == "null"
        assert metadata["reasoning_content_present"] is True
        assert metadata["reasoning_content_length"] == len("PRIVATE_REASONING")
        assert metadata["usage_details"] == {
            "completion_tokens_details": {"reasoning_tokens": 4}}
        serialized = str(values)
        assert "PRIVATE_REASONING" not in serialized
        assert "auth-secret" not in serialized
        assert "Bearer" not in serialized
    finally:
        await engine.dispose()


def _snapshot_history(path):
    connection = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    try:
        queries = {
            "sessions": "select id,status,question,config_snapshot from council_sessions order by id",
            "experts": "select id,session_id,expert_slot,status,text,truncated from expert_responses order by id",
            "batches": "select id,session_id,reviewer_slot,status,error_code from review_batches order by id",
            "reviews": "select id,session_id,reviewer_slot,target_slot,status,score from peer_reviews order by id",
            "results": "select session_id,status,winner_slot,final_text from collective_results order by session_id",
            "attempts": "select id,session_id,expert_slot,stage,attempt_number,total_tokens from model_call_attempts order by id",
        }
        return {name: connection.execute(query).fetchall()
                for name, query in queries.items()}
    finally:
        connection.close()


@pytest.mark.asyncio
async def test_existing_database_history_is_preserved_by_additive_migration(tmp_path):
    source = Path(__file__).resolve().parents[1] / "freeaicouncil.sqlite3"
    if not source.exists():
        pytest.skip("workspace history database is absent")
    target = tmp_path / "existing-history.sqlite3"
    shutil.copy2(source, target)
    before = _snapshot_history(target)

    for _ in range(2):
        engine, _ = await init_db(f"sqlite+aiosqlite:///{target.as_posix()}")
        await engine.dispose()
    assert _snapshot_history(target) == before

    connection = sqlite3.connect(f"{target.as_uri()}?mode=ro&immutable=1", uri=True)
    try:
        columns = {
            table: {row[1] for row in connection.execute(f'PRAGMA table_info("{table}")')}
            for table in ("expert_responses", "collective_results", "model_call_attempts")
        }
    finally:
        connection.close()
    assert "finish_reason" in columns["expert_responses"]
    assert {"finish_reason", "truncated"} <= columns["collective_results"]
    assert {"response_id", "finish_reason", "response_metadata"} <= columns[
        "model_call_attempts"]
