import asyncio
import json
import httpx
import pytest

from app.ai import AIError, AIResult, TookenClient
from app.collective_ai import CollectiveAI
from app.config import MODEL_DEEPSEEK
from collective_fakes import configured


def success(model=MODEL_DEEPSEEK, total=30):
    return AIResult(
        "ok", "tooken", model, requested_provider="tooken", requested_model=model,
        actual_provider="tooken", actual_model=model,
        identity_source="fixed_tooken_model", canonical_model_id=model,
        identity_confirmed=True, prompt_tokens=10, completion_tokens=20,
        total_tokens=total, usage_source="provider_response", http_status=200,
    )


class Scripted:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.models = []
        self.max_tokens = []

    async def generate(self, model, system, prompt, max_tokens):
        self.models.append(model)
        self.max_tokens.append(max_tokens)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    async def close(self):
        return None


@pytest.fixture(autouse=True)
def fast_retries(monkeypatch):
    monkeypatch.setattr(CollectiveAI, "retry_base_delay", 0)
    monkeypatch.setattr(CollectiveAI, "retry_jitter", 0)


@pytest.mark.asyncio
async def test_retries_temporary_errors_on_the_same_model_only():
    errors = [
        AIError("rate_limited", "busy", retryable=True, dispatched=True, provider_status=429),
        AIError("provider_unavailable", "busy", retryable=True, dispatched=True, provider_status=503),
    ]
    ai = Scripted([*errors, success()])
    records = []

    async def save(values):
        records.append(values)

    dispatch = CollectiveAI(configured(), ai, asyncio.Semaphore(4),
                            record_attempt=save, session_id="s")
    received = []

    async def collect(result):
        received.append(result)

    result = await dispatch.generate("expert_a", "generation", "system", "prompt", 10,
                                     on_received=collect)
    assert result.text == "ok"
    assert ai.models == [MODEL_DEEPSEEK, MODEL_DEEPSEEK, MODEL_DEEPSEEK]
    assert [item["attempt_number"] for item in records] == [1, 2, 3]
    assert [item["succeeded"] for item in records] == [False, False, True]
    assert [item["requested_model"] for item in records] == [MODEL_DEEPSEEK] * 3
    assert records[-1]["total_tokens"] == 30
    assert received == [result]


@pytest.mark.asyncio
async def test_three_attempts_is_a_hard_limit_and_final_error_is_raised():
    error = AIError("rate_limited", "busy", retryable=True, dispatched=True)
    ai = Scripted([error, error, error, success()])
    records = []

    async def save(values):
        records.append(values)

    dispatch = CollectiveAI(configured(), ai, asyncio.Semaphore(4),
                            record_attempt=save, session_id="s")
    with pytest.raises(AIError) as caught:
        await dispatch.generate("expert_a", "generation", "s", "p", 10)
    assert caught.value is error
    assert ai.models == [MODEL_DEEPSEEK] * 3
    assert len(records) == 3 and not any(item["succeeded"] for item in records)


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [
    AIError("authentication_failed", "bad key", dispatched=True),
    AIError("invalid_request", "bad request", dispatched=True),
    AIError("invalid_response", "bad body", dispatched=True),
    AIError("insufficient_credits", "no funds", dispatched=True),
    AIError("model_unavailable", "no model", dispatched=True),
])
async def test_permanent_errors_do_not_retry(error):
    ai = Scripted([error, success()])
    dispatch = CollectiveAI(configured(), ai, asyncio.Semaphore(4))
    with pytest.raises(AIError) as caught:
        await dispatch.generate("expert_a", "generation", "s", "p", 10)
    assert caught.value is error and len(ai.models) == 1


@pytest.mark.asyncio
async def test_backoff_does_not_hold_the_global_semaphore(monkeypatch):
    error = AIError("rate_limited", "busy", retryable=True, dispatched=True, retry_after=2)
    ai = Scripted([error, success()])
    semaphore = asyncio.Semaphore(1)
    dispatch = CollectiveAI(configured(), ai, semaphore)
    states = []

    real_sleep = asyncio.sleep

    async def observe_sleep(delay):
        states.append((delay, semaphore.locked()))
        await real_sleep(0)

    monkeypatch.setattr("app.collective_ai.asyncio.sleep", observe_sleep)
    await dispatch.generate("expert_a", "generation", "s", "p", 10)
    assert states == [(2, False)]
    assert len(ai.models) == 2


@pytest.mark.asyncio
async def test_cancellation_during_backoff_stops_retries(monkeypatch):
    error = AIError("rate_limited", "busy", retryable=True, dispatched=True)

    async def cancel(_delay):
        raise asyncio.CancelledError

    monkeypatch.setattr("app.collective_ai.asyncio.sleep", cancel)
    ai = Scripted([error, success()])
    dispatch = CollectiveAI(configured(), ai, asyncio.Semaphore(4))
    with pytest.raises(asyncio.CancelledError):
        await dispatch.generate("expert_a", "generation", "s", "p", 10)
    assert len(ai.models) == 1


@pytest.mark.asyncio
async def test_error_after_received_answer_is_never_retried():
    ai = Scripted([success(), success()])

    async def broken_callback(_result):
        raise RuntimeError("storage failed")

    dispatch = CollectiveAI(configured(), ai, asyncio.Semaphore(4))
    with pytest.raises(RuntimeError, match="storage failed"):
        await dispatch.generate("expert_a", "generation", "s", "p", 10,
                                on_received=broken_callback)
    assert len(ai.models) == 1


@pytest.mark.asyncio
async def test_attempt_journal_failure_never_repeats_a_successful_call():
    ai = Scripted([success(), success()])

    async def broken_journal(_values):
        raise RuntimeError("journal failed")

    dispatch = CollectiveAI(configured(), ai, asyncio.Semaphore(4),
                            record_attempt=broken_journal, session_id="s")
    with pytest.raises(RuntimeError, match="journal failed"):
        await dispatch.generate("expert_a", "generation", "s", "p", 10)
    assert len(ai.models) == 1


@pytest.mark.asyncio
async def test_each_physical_attempt_has_its_own_budget_reservation():
    errors = [
        AIError("rate_limited", "sent but no usage", retryable=True, dispatched=True),
        AIError("provider_unavailable", "sent but no usage", retryable=True, dispatched=True),
    ]
    ai = Scripted([*errors, success(total=30)])
    dispatch = CollectiveAI(
        configured(token_budget=500, generation_token_budget=500,
                   synthesis_token_budget=0, synthesis_token_reserve=0,
                   token_safety_margin=0),
        ai, asyncio.Semaphore(4),
    )
    await dispatch.generate("expert_a", "generation", "s", "p", 10)
    # Two sent attempts without usage consume their full reserves (ceil(2/2)+10 each);
    # the successful third attempt settles its provider-reported 30 tokens.
    snapshot = await dispatch.budget.snapshot()
    assert snapshot["spent"]["generation"] == 52
    assert snapshot["overrun"] == 0


@pytest.mark.asyncio
async def test_budget_block_stops_retry_before_an_extra_http_attempt():
    error = AIError("rate_limited", "sent but no usage", retryable=True, dispatched=True)
    ai = Scripted([error, success()])
    dispatch = CollectiveAI(
        configured(token_budget=15, generation_token_budget=15,
                   synthesis_token_budget=0, synthesis_token_reserve=0,
                   token_safety_margin=0),
        ai, asyncio.Semaphore(4),
    )
    with pytest.raises(AIError) as caught:
        await dispatch.generate("expert_a", "generation", "s", "p", 10)
    assert caught.value.code == "stage_budget_exceeded"
    assert len(ai.models) == 1


@pytest.mark.asyncio
async def test_requested_output_cap_is_reserved_before_dispatch():
    ai = Scripted([success(total=30)])
    dispatch = CollectiveAI(
        configured(token_budget=4096, generation_token_budget=4096,
                   synthesis_token_budget=0, synthesis_token_reserve=0,
                   token_safety_margin=0),
        ai, asyncio.Semaphore(4),
    )
    with pytest.raises(AIError) as caught:
        await dispatch.generate("expert_a", "generation", "s", "p", 4096)
    assert caught.value.code == "stage_budget_exceeded"
    assert ai.models == []

    dispatch = CollectiveAI(
        configured(token_budget=4097, generation_token_budget=4097,
                   synthesis_token_budget=0, synthesis_token_reserve=0,
                   token_safety_margin=0),
        ai, asyncio.Semaphore(4),
    )
    await dispatch.generate("expert_a", "generation", "s", "p", 4096)
    assert ai.models == [MODEL_DEEPSEEK] and ai.max_tokens == [4096]


@pytest.mark.asyncio
async def test_stage_refusal_is_journaled_locally_with_budget_diagnostics():
    ai = Scripted([success()])
    records = []

    async def save(values):
        records.append(values)

    dispatch = CollectiveAI(
        configured(token_budget=100, generation_token_budget=10,
                   review_token_budget=100, synthesis_token_budget=0,
                   synthesis_token_reserve=0, token_safety_margin=0),
        ai, asyncio.Semaphore(4), record_attempt=save, session_id="s",
    )
    with pytest.raises(AIError) as caught:
        await dispatch.generate("expert_a", "generation", "s", "p", 10)
    assert caught.value.code == "stage_budget_exceeded"
    assert caught.value.dispatched is False
    assert ai.models == []
    assert len(records) == 1
    row = records[0]
    assert row["succeeded"] is False
    assert row["http_status"] is None and row["dispatched"] is False
    assert row["error_code"] == "stage_budget_exceeded"
    assert row["response_metadata"] == {
        "estimated_input_tokens": 1,
        "reserved_output_tokens": 10,
        "safety_margin": 0,
        "required_tokens": 11,
        "available_tokens": 10,
        "budget_limit": 10,
        "budget_scope": "stage",
    }
    assert row["total_tokens"] is None
    assert row["usage_source"] == "unavailable"
    assert row["consumption_uncertain"] is False


@pytest.mark.asyncio
async def test_total_refusal_has_its_own_code_before_dispatch():
    ai = Scripted([success()])
    dispatch = CollectiveAI(
        configured(token_budget=10, generation_token_budget=100,
                   review_token_budget=100, synthesis_token_budget=100,
                   synthesis_token_reserve=0, token_safety_margin=0),
        ai, asyncio.Semaphore(4),
    )
    with pytest.raises(AIError) as caught:
        await dispatch.generate("expert_a", "generation", "s", "p", 10)
    assert caught.value.code == "total_budget_exceeded"
    assert caught.value.dispatched is False
    assert ai.models == []


@pytest.mark.asyncio
async def test_invalid_response_metadata_is_journaled_and_known_usage_is_settled():
    metadata = {
        "actual_model": "gateway-label",
        "response_id": "resp_1",
        "finish_reason": "length",
        "prompt_tokens": 10,
        "completion_tokens": 13,
        "total_tokens": 23,
        "usage_source": "provider_response",
        "cost": "0.25",
        "cost_unit": "credits",
        "response_metadata": {
            "choices_count": 1, "message_present": True,
            "content_present": True, "content_type": "null",
            "content_length": None, "reasoning_content_present": True,
        },
    }
    error = AIError("invalid_response", "AI gateway returned no assistant text",
                    dispatched=True, provider_status=200, metadata=metadata)
    ai = Scripted([error, success()])
    records = []

    async def save(values):
        records.append(values)

    dispatch = CollectiveAI(
        configured(token_budget=500, generation_token_budget=500,
                   synthesis_token_budget=0, synthesis_token_reserve=0,
                   token_safety_margin=0),
        ai, asyncio.Semaphore(4), record_attempt=save, session_id="s",
    )
    with pytest.raises(AIError) as caught:
        await dispatch.generate("expert_a", "generation", "s", "p", 10)
    assert caught.value is error and len(ai.models) == 1
    assert len(records) == 1
    row = records[0]
    assert row["succeeded"] is False and row["http_status"] == 200
    assert row["actual_model"] == "gateway-label"
    assert row["response_id"] == "resp_1" and row["finish_reason"] == "length"
    assert row["total_tokens"] == 23 and row["consumption_uncertain"] is False
    assert row["cost"] == "0.25" and row["cost_unit"] == "credits"
    assert row["response_metadata"]["content_type"] == "null"
    snapshot = await dispatch.budget.snapshot()
    assert snapshot["spent"]["generation"] == 23


@pytest.mark.asyncio
async def test_expired_deadline_prevents_the_next_attempt(monkeypatch):
    error = AIError("rate_limited", "busy", retryable=True, dispatched=True)
    ai = Scripted([error, success()])
    dispatch = CollectiveAI(configured(), ai, asyncio.Semaphore(4))
    monkeypatch.setattr(CollectiveAI, "retry_base_delay", 1)
    with pytest.raises(AIError) as caught:
        await dispatch.generate("expert_a", "generation", "s", "p", 10,
                                deadline=0)
    assert caught.value is error and len(ai.models) == 1


@pytest.mark.asyncio
async def test_synthesis_winner_is_bound_and_unknown_participant_is_rejected():
    ai = Scripted([success(), success()])
    dispatch = CollectiveAI(configured(), ai, asyncio.Semaphore(4))
    with pytest.raises(AIError) as caught:
        await dispatch.generate("expert_b", "synthesis", "s", "p", 10,
                                winner=MODEL_DEEPSEEK)
    assert caught.value.code == "winner_identity_mismatch" and not ai.models
    with pytest.raises(AIError):
        await dispatch.generate("not_a_participant", "generation", "s", "p", 10)
    assert not ai.models


@pytest.mark.asyncio
async def test_real_http_statuses_retry_the_same_model_and_honor_retry_after():
    seen = []
    replies = [
        httpx.Response(429, headers={"Retry-After": "0"}, json={}),
        httpx.Response(503, json={}),
        httpx.Response(200, json={
            "model": "gateway-label",
            "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
        }),
    ]

    async def handler(request):
        seen.append((str(request.url), request.headers["authorization"],
                     json.loads(request.content)["model"]))
        return replies.pop(0)

    api = TookenClient("secret", timeout=5, transport=httpx.MockTransport(handler))
    records = []

    async def save(values):
        records.append(values)

    try:
        dispatch = CollectiveAI(
            configured(token_budget=1000, generation_token_budget=1000,
                       synthesis_token_budget=0, synthesis_token_reserve=0,
                       token_safety_margin=0),
            api, asyncio.Semaphore(4), record_attempt=save, session_id="s",
        )
        result = await dispatch.generate("expert_a", "generation", "s", "p", 10)
    finally:
        await api.close()
    assert result.text == "ok" and result.actual_model == "gateway-label"
    assert len(seen) == 3
    assert {item[0] for item in seen} == {"https://tooken.club/v1/chat/completions"}
    assert {item[1] for item in seen} == {"Bearer secret"}
    assert {item[2] for item in seen} == {MODEL_DEEPSEEK}
    assert [item["succeeded"] for item in records] == [False, False, True]
    assert [item["http_status"] for item in records] == [429, 503, 200]
