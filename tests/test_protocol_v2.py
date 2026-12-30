import asyncio
import json

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select

from app.ai import AIError
from app.collective_db import CollectiveResult, ModelCallAttempt, PeerReview
from app.config import MODEL_DEEPSEEK, MODEL_GLM
from app.db import CouncilSession, ExpertResponse
from app.main import create_app
from collective_fakes import CollectiveFake, configured


@pytest_asyncio.fixture
async def flow(tmp_path):
    settings = configured(database_url=f"sqlite+aiosqlite:///{tmp_path}/flow.db",
                          tooken_api_key="do-not-leak-in-db")
    fake = CollectiveFake()
    app = create_app(settings, fake)
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app),
                               base_url="http://127.0.0.1:8000") as client:
            yield app, client, fake


async def finish(client):
    accepted = await client.post("/api/council", json={"question": "Q"})
    assert accepted.status_code == 202
    sid = accepted.json()["session_id"]
    for _ in range(300):
        data = (await client.get("/api/council/" + sid)).json()
        if data["status"] in {"completed", "partial", "failed", "interrupted"}:
            return sid, data
        await asyncio.sleep(0.01)
    raise AssertionError("council did not finish")


@pytest.mark.asyncio
async def test_complete_four_participant_protocol_cycle(flow):
    app, client, fake = flow
    sid, data = await finish(client)
    assert data["status"] == "completed", data
    assert data["protocol_version"] == 2 and data["judge"] is None
    assert [e["expert_slot"] for e in data["experts"]] == [
        "expert_a", "expert_b", "expert_c", "expert_d"]
    assert [e["requested_model"] for e in data["experts"]] == [
        "deepseek-v4.1-flash-1214", "claude-haiku-5-5", "gpt-6-luna", "glm-5.3"]
    assert all(e["identity_confirmed"] for e in data["experts"])
    assert len(data["peer_reviews"]) == 12
    assert all(r["status"] == "succeeded" for r in data["peer_reviews"])
    result = data["collective_result"]
    assert result["winner_slot"] == "expert_a"
    assert result["selection_reason"] == "median"
    assert result["synthesis_status"] == "succeeded"
    assert result["final_text"] == "corrected synthesis"
    assert len(fake.calls) == 9
    assert sum(c["stage"] == "generation" for c in fake.calls) == 4
    assert sum(c["stage"] == "peer_review" for c in fake.calls) == 4
    assert sum(c["stage"] == "synthesis" for c in fake.calls) == 1
    assert {(c["stage"], c["max_tokens"]) for c in fake.calls} == {
        ("generation", 4096), ("peer_review", 4096), ("synthesis", 4096)}
    assert fake.calls[-1]["model"] == MODEL_DEEPSEEK
    assert fake.active == 0
    assert len(data["attempts"]) == 9
    assert {a["stage"] for a in data["attempts"]} == {
        "generation", "peer_review", "synthesis"}
    assert all(a["succeeded"] for a in data["attempts"])
    assert all(a["total_tokens"] == 30 for a in data["attempts"])
    assert all(a["finish_reason"] == "stop" for a in data["attempts"])
    assert all(e["finish_reason"] == "stop" and e["truncated"] is False
               for e in data["experts"])
    assert result["finish_reason"] == "stop" and result["truncated"] is False
    assert data["config_snapshot"]["usage_expert_a"]["total_tokens"] == 30


@pytest.mark.asyncio
async def test_length_finish_is_persisted_exposed_and_marks_answers_truncated(flow):
    app, client, fake = flow
    fake.finish_reason = "length"
    sid, data = await finish(client)
    assert data["status"] == "completed"
    assert all(e["finish_reason"] == "length" and e["truncated"] is True
               for e in data["experts"])
    assert data["collective_result"]["finish_reason"] == "length"
    assert data["collective_result"]["truncated"] is True
    assert all(a["finish_reason"] == "length" for a in data["attempts"])
    async with app.state.sessions() as db:
        expert = (await db.scalars(select(ExpertResponse).where(
            ExpertResponse.session_id == sid).limit(1))).one()
        result = await db.get(CollectiveResult, sid)
    assert expert.finish_reason == "length" and expert.truncated is True
    assert result.finish_reason == "length" and result.truncated is True


@pytest.mark.asyncio
async def test_missing_finish_reason_is_unknown_not_confirmed_complete(flow):
    app, client, fake = flow
    fake.finish_reason = None
    sid, data = await finish(client)
    assert data["status"] == "completed"
    assert all(e["finish_reason"] is None and e["truncated"] is None
               for e in data["experts"])
    assert data["collective_result"]["finish_reason"] is None
    assert data["collective_result"]["truncated"] is None
    assert all(a["finish_reason"] is None for a in data["attempts"])
    async with app.state.sessions() as db:
        expert = (await db.scalars(select(ExpertResponse).where(
            ExpertResponse.session_id == sid).limit(1))).one()
    assert expert.finish_reason is None
    assert expert.truncated is False


@pytest.mark.asyncio
async def test_blind_review_packages_do_not_disclose_identities(flow):
    _, client, fake = flow
    await finish(client)
    review_calls = [c for c in fake.calls if c["stage"] == "peer_review"]
    for call in review_calls:
        package = json.loads(call["prompt"])
        assert len(package["answers"]) == 3
        assert all(set(item) == {"target", "text"} for item in package["answers"])
        assert all(name not in call["prompt"] for name in (
            "expert_a", "expert_b", "expert_c", "expert_d",
            "actual_provider", "canonical_model_id"))


@pytest.mark.asyncio
async def test_tie_skips_synthesis_and_is_completed(flow):
    _, client, fake = flow
    fake.mode = "tie"
    _, data = await finish(client)
    assert data["status"] == "completed"
    result = data["collective_result"]
    assert result["selection_reason"] == "multiple_finalists"
    assert result["winner_slot"] is None
    assert result["synthesis_status"] == "skipped"
    assert not any(call["stage"] == "synthesis" for call in fake.calls)


@pytest.mark.asyncio
async def test_one_unavailable_participant_leaves_three_and_produces_partial(flow):
    _, client, fake = flow
    fake.fail(MODEL_GLM)
    _, data = await finish(client)
    assert data["status"] == "partial"
    assert len(data["experts"]) == 4
    expert_d = next(e for e in data["experts"] if e["expert_slot"] == "expert_d")
    assert expert_d["status"] == "failed" and expert_d["error_code"] == "provider_unavailable"
    assert data["collective_result"]["winner_slot"] == "expert_a"
    assert data["collective_result"]["synthesis_status"] == "succeeded"
    assert sum(call["stage"] == "peer_review" for call in fake.calls) == 3
    assert [a["requested_model"] for a in data["attempts"]].count(MODEL_GLM) == 1
    assert data["cohort"]["active_count"] == 4 and data["cohort"]["excluded"] == []


@pytest.mark.asyncio
async def test_invalid_response_diagnostics_survive_to_the_api_without_retry(flow):
    _, client, fake = flow
    metadata = {
        "actual_model": "gateway-label", "response_id": "resp_invalid",
        "finish_reason": "length", "prompt_tokens": 11, "completion_tokens": 7,
        "total_tokens": 18, "usage_source": "provider_response",
        "cost": "0.4", "cost_unit": "credits",
        "response_metadata": {
            "choices_count": 1, "message_present": True,
            "content_present": True, "content_type": "null",
            "reasoning_content_present": True,
        },
    }
    fake.scripts["claude-haiku-5-5"] = [AIError(
        "invalid_response", "AI gateway returned no assistant text",
        dispatched=True, provider_status=200, metadata=metadata,
    )]
    _, data = await finish(client)
    assert data["status"] == "partial"
    attempts = [a for a in data["attempts"]
                if a["expert_slot"] == "expert_b" and a["stage"] == "generation"]
    assert len(attempts) == 1
    attempt = attempts[0]
    assert attempt["http_status"] == 200 and attempt["succeeded"] is False
    assert attempt["actual_model"] == "gateway-label"
    assert attempt["response_id"] == "resp_invalid"
    assert attempt["finish_reason"] == "length"
    assert attempt["total_tokens"] == 18
    assert attempt["cost"] == "0.4" and attempt["cost_unit"] == "credits"
    assert attempt["response_metadata"]["content_type"] == "null"
    assert attempt["response_metadata"]["reasoning_content_present"] is True


@pytest.mark.asyncio
async def test_unavailable_winner_on_synthesis_is_not_replaced(flow):
    _, client, fake = flow
    # expert_a successfully generates and reviews, then its model fails for synthesis.
    fake.scripts[MODEL_DEEPSEEK] = [None, None,
        AIError(
            "provider_unavailable", "synthesis unavailable", retryable=False)]
    _, data = await finish(client)
    assert data["status"] == "partial"
    result = data["collective_result"]
    assert result["winner_slot"] == "expert_a"
    assert result["synthesis_status"] == "failed"
    assert result["final_text"] is None
    synthesis_calls = [call for call in fake.calls if call["stage"] == "synthesis"]
    assert [call["model"] for call in synthesis_calls] == [MODEL_DEEPSEEK]
    assert all(call["model"] != "gpt-6-luna" for call in synthesis_calls)


@pytest.mark.asyncio
async def test_stage_budget_refusal_reaches_api_without_peer_review_http(tmp_path):
    settings = configured(
        database_url=f"sqlite+aiosqlite:///{tmp_path}/budget.db",
        tooken_api_key="do-not-leak-in-db",
        review_token_budget=1,
    )
    fake = CollectiveFake()
    app = create_app(settings, fake)
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app),
                               base_url="http://127.0.0.1:8000") as client:
            _, data = await finish(client)

    assert not any(call["stage"] == "peer_review" for call in fake.calls)
    attempts = [attempt for attempt in data["attempts"]
                if attempt["stage"] == "peer_review"]
    assert len(attempts) == 4
    for attempt in attempts:
        assert attempt["succeeded"] is False
        assert attempt["http_status"] is None
        assert attempt["dispatched"] is False
        assert attempt["consumption_uncertain"] is False
        assert attempt["error_code"] == "stage_budget_exceeded"
        diagnostics = attempt["response_metadata"]
        assert diagnostics["budget_scope"] == "stage"
        assert diagnostics["budget_limit"] == 1
        assert diagnostics["required_tokens"] > diagnostics["available_tokens"]
        assert diagnostics["estimated_input_tokens"] > 0
        assert diagnostics["reserved_output_tokens"] == 4096
        assert diagnostics["safety_margin"] == 128

    assert len(data["review_batches"]) == 4
    assert all(batch["status"] == "failed" for batch in data["review_batches"])
    assert all(batch["error_code"] == "stage_budget_exceeded"
               for batch in data["review_batches"])
    assert all(batch["error_message"] == "peer_review token budget exceeded"
               for batch in data["review_batches"])
    assert data["collective_result"]["error_code"] == "stage_budget_exceeded"
    assert data["collective_result"]["error_message"] == "peer_review token budget exceeded"
    assert "do-not-leak-in-db" not in json.dumps(data)


@pytest.mark.asyncio
async def test_all_failed_generation_is_failed_not_completed(flow):
    _, client, fake = flow
    fake.mode = "all_fail"
    _, data = await finish(client)
    assert data["status"] == "failed"
    assert all(e["status"] == "failed" for e in data["experts"])
    assert data["collective_result"]["winner_slot"] is None
    assert not any(r["status"] == "succeeded" for r in data["peer_reviews"])


@pytest.mark.asyncio
async def test_api_key_never_reaches_database_or_api_payload(flow):
    app, client, _ = flow
    sid, data = await finish(client)
    assert "do-not-leak-in-db" not in json.dumps(data)
    async with app.state.sessions() as db:
        session = await db.get(CouncilSession, sid)
        assert "do-not-leak-in-db" not in session.config_snapshot
        attempts = list((await db.scalars(select(ModelCallAttempt))).all())
        assert attempts and all("do-not-leak-in-db" not in str(
            {c.name: getattr(a, c.name) for c in ModelCallAttempt.__table__.columns})
            for a in attempts)
        reviews = list((await db.scalars(select(PeerReview).where(
            PeerReview.reviewer_slot == "expert_a"))).all())
        assert len(reviews) == 3


@pytest.mark.asyncio
async def test_readiness_requires_only_one_key_and_no_qualification(flow):
    app, client, _ = flow
    response = await client.get("/api/readiness")
    assert response.status_code == 200
    data = response.json()
    assert data["ready"] is True and data["available_count"] == 4
    assert data["cohort"]["active_slots"] == [
        "expert_a", "expert_b", "expert_c", "expert_d"]
    assert data["cohort"]["excluded"] == []


@pytest.mark.asyncio
async def test_transient_failure_is_retried_in_history_on_same_model(flow):
    _, client, fake = flow
    fake.scripts[MODEL_DEEPSEEK] = [AIError(
        "rate_limited", "temporary limit", retryable=True,
        dispatched=True, provider_status=429)]
    _, data = await finish(client)
    assert data["status"] == "completed"
    attempts = [a for a in data["attempts"]
                if a["expert_slot"] == "expert_a" and a["stage"] == "generation"]
    assert [a["attempt_number"] for a in attempts] == [1, 2]
    assert [a["succeeded"] for a in attempts] == [False, True]
    assert {a["requested_model"] for a in attempts} == {MODEL_DEEPSEEK}
    assert attempts[0]["http_status"] == 429 and attempts[0]["error_code"] == "rate_limited"
    assert attempts[1]["total_tokens"] == 30
