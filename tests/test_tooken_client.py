import json
import logging

import httpx
import pytest

from app.ai import AIError, TookenClient, truncation_state
from app.config import (MODEL_CLAUDE, MODEL_DEEPSEEK, MODEL_GLM, MODEL_GPT,
                        TOOKEN_API_BASE, TOOKEN_CHAT_PATH)

MODELS = (MODEL_DEEPSEEK, MODEL_CLAUDE, MODEL_GPT, MODEL_GLM)


def response(model="returned-alias", content="answer", finish_reason="stop", **extra):
    payload = {
        "model": model,
        "choices": [{"message": {"role": "assistant", "content": content},
                     "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 7, "total_tokens": 19},
    }
    payload.update(extra)
    return httpx.Response(200, json=payload)


def client(handler, key="secret-key"):
    return TookenClient(key, timeout=5, transport=httpx.MockTransport(handler))


@pytest.mark.asyncio
@pytest.mark.parametrize("model", MODELS)
async def test_one_exact_openai_compatible_request_per_call(model):
    seen = []

    async def handler(request):
        seen.append(request)
        return response()

    api = client(handler)
    try:
        result = await api.generate(model, "system text", "user text", 123)
    finally:
        await api.close()
    assert len(seen) == 1
    request = seen[0]
    assert str(request.url) == TOOKEN_API_BASE + TOOKEN_CHAT_PATH
    assert request.method == "POST"
    assert request.headers["authorization"] == "Bearer secret-key"
    assert json.loads(request.content) == {
        "model": model,
        "messages": [{"role": "system", "content": "system text"},
                     {"role": "user", "content": "user text"}],
        "max_tokens": 123,
        "temperature": 0.2,
        "stream": False,
    }
    assert result.requested_model == model
    assert result.actual_model == "returned-alias"
    assert result.identity_confirmed and result.canonical_model_id == model
    assert result.text == "answer" and result.finish_reason == "stop"
    assert result.http_status == 200
    assert (result.prompt_tokens, result.completion_tokens, result.total_tokens) == (12, 7, 19)
    assert result.usage_source == "provider_response"


@pytest.mark.asyncio
async def test_returned_model_is_metadata_not_a_reason_to_switch():
    seen = []

    async def handler(request):
        seen.append(json.loads(request.content)["model"])
        return response(model="provider-specific-label")

    api = client(handler)
    try:
        result = await api.generate(MODEL_CLAUDE, "s", "p", 10)
    finally:
        await api.close()
    assert seen == [MODEL_CLAUDE]
    assert result.requested_model == MODEL_CLAUDE
    assert result.actual_model == "provider-specific-label"


@pytest.mark.asyncio
@pytest.mark.parametrize("usage,source", [
    (None, "unavailable"),
    ({"prompt_tokens": True, "total_tokens": 1}, "invalid"),
    ({"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 11}, "invalid"),
    ({"completion_tokens": 5}, "provider_response"),
])
async def test_usage_never_invents_missing_values(usage, source):
    async def handler(request):
        payload = {"choices": [{"message": {"content": "ok"}}]}
        if usage is not None:
            payload["usage"] = usage
        return httpx.Response(200, json=payload)

    api = client(handler)
    try:
        result = await api.generate(MODEL_GPT, "s", "p", 10)
    finally:
        await api.close()
    assert result.usage_source == source
    if source == "unavailable":
        assert result.total_tokens is None
    if source == "provider_response":
        assert result.total_tokens is None and result.completion_tokens == 5


@pytest.mark.asyncio
async def test_credit_value_is_kept_with_its_explicit_unit():
    async def handler(request):
        return response(platform={"credits_consumed": 0.475})

    api = client(handler)
    try:
        result = await api.generate(MODEL_GLM, "s", "p", 10)
    finally:
        await api.close()
    assert result.cost == "0.475" and result.cost_unit == "credits"


@pytest.mark.asyncio
async def test_root_reasoning_tokens_are_kept_as_safe_usage_detail():
    async def handler(request):
        return response(usage={
            "prompt_tokens": 10, "completion_tokens": 9, "total_tokens": 19,
            "reasoning_tokens": 4,
        })

    api = client(handler)
    try:
        result = await api.generate(MODEL_CLAUDE, "s", "p", 10)
    finally:
        await api.close()
    assert result.usage_details == {"reasoning_tokens": 4}


@pytest.mark.asyncio
@pytest.mark.parametrize("status,code,retry", [
    (400, "invalid_request", False), (401, "authentication_failed", False),
    (402, "insufficient_credits", False), (403, "authentication_failed", False),
    (404, "model_unavailable", False), (422, "invalid_request", False),
    (429, "rate_limited", True), (500, "provider_unavailable", True),
    (502, "provider_unavailable", True), (503, "provider_unavailable", True),
    (504, "provider_unavailable", True),
])
async def test_http_status_is_classified_without_response_text(status, code, retry):
    async def handler(request):
        return httpx.Response(status, text="SECRET from upstream should not leak",
                              headers={"Retry-After": "7"})

    api = client(handler)
    try:
        with pytest.raises(AIError) as caught:
            await api.generate(MODEL_DEEPSEEK, "s", "p", 10)
    finally:
        await api.close()
    error = caught.value
    assert error.code == code and error.retryable is retry
    assert error.provider_status == status and error.dispatched is True
    assert "SECRET" not in str(error)
    assert error.retry_after == (7 if status in {429, 500, 502, 503, 504} else None)


@pytest.mark.asyncio
async def test_http_error_keeps_safe_metadata_without_upstream_error_text():
    async def handler(request):
        return httpx.Response(429, json={
            "id": "resp_rate_limit", "model": "gateway-label",
            "choices": [],
            "usage": {"prompt_tokens": 3, "completion_tokens": 0, "total_tokens": 3},
            "error": {"message": "HIDDEN_UPSTREAM_ERROR"},
        })

    api = client(handler)
    try:
        with pytest.raises(AIError) as caught:
            await api.generate(MODEL_CLAUDE, "s", "p", 10)
    finally:
        await api.close()
    error = caught.value
    assert error.code == "rate_limited" and error.retryable is True
    assert error.metadata["actual_model"] == "gateway-label"
    assert error.metadata["response_id"] == "resp_rate_limit"
    assert error.metadata["total_tokens"] == 3
    assert error.metadata["response_metadata"]["choices_count"] == 0
    serialized = json.dumps(error.metadata, ensure_ascii=False)
    assert "HIDDEN_UPSTREAM_ERROR" not in serialized


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", [
    {"choices": []},
    {"choices": [{"message": {"content": "  "}}]},
    {"choices": [{"message": {"content": ["not text"]}}]},
])
async def test_invalid_success_body_is_not_retryable(payload):
    async def handler(request):
        return httpx.Response(200, json=payload)

    api = client(handler)
    try:
        with pytest.raises(AIError) as caught:
            await api.generate(MODEL_GPT, "s", "p", 10)
    finally:
        await api.close()
    assert caught.value.code == "invalid_response"
    assert caught.value.retryable is False


@pytest.mark.asyncio
@pytest.mark.parametrize("error,code,retry", [
    (httpx.ReadTimeout("slow"), "timeout", True),
    (httpx.ConnectError("down"), "network_error", True),
])
async def test_transport_failures_are_temporary_but_never_switched(error, code, retry):
    async def handler(request):
        raise error

    api = client(handler)
    try:
        with pytest.raises(AIError) as caught:
            await api.generate(MODEL_DEEPSEEK, "s", "p", 10)
    finally:
        await api.close()
    assert caught.value.code == code and caught.value.retryable is retry
    assert caught.value.dispatched is True


@pytest.mark.asyncio
async def test_secret_never_appears_in_logs_or_exception(caplog):
    caplog.set_level(logging.DEBUG)

    async def handler(request):
        raise httpx.ConnectError("connection failed", request=request)

    api = client(handler, key="super-secret-value")
    try:
        with pytest.raises(AIError) as caught:
            await api.generate(MODEL_DEEPSEEK, "s", "p", 10)
    finally:
        await api.close()
    assert "super-secret-value" not in str(caught.value)
    assert "super-secret-value" not in caplog.text


@pytest.mark.parametrize("reason,expected", [
    ("stop", False),
    ("length", True),
    ("content_filter", False),
    (None, None),
    ("", None),
    ("unrecognised", None),
])
def test_finish_reason_has_tristate_truncation(reason, expected):
    assert truncation_state(reason) is expected


@pytest.mark.asyncio
async def test_missing_finish_reason_is_not_saved_as_confirmed_complete():
    async def handler(request):
        return httpx.Response(200, json={
            "id": "resp_no_finish",
            "model": "gateway-label",
            "choices": [{"message": {"content": "answer"}}],
            "usage": {},
        })

    api = client(handler)
    try:
        result = await api.generate(MODEL_CLAUDE, "s", "p", 10)
    finally:
        await api.close()
    assert result.text == "answer"
    assert result.finish_reason is None
    assert truncation_state(result.finish_reason) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("message,finish_reason,usage,expected", [
    (
        {"role": "assistant", "content": None}, "length",
        {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18,
         "completion_tokens_details": {"reasoning_tokens": 4}},
        {"content_present": True, "content_type": "null", "content_length": None,
         "content_nonblank": None, "reasoning_present": False,
         "refusal_present": False, "finish_reason": "length"},
    ),
    (
        {"role": "assistant", "content": ""}, "stop", None,
        {"content_present": True, "content_type": "str", "content_length": 0,
         "content_nonblank": False, "reasoning_present": False,
         "refusal_present": False, "finish_reason": "stop"},
    ),
    (
        {"role": "assistant"}, None,
        {"prompt_tokens": 5, "completion_tokens": 0, "total_tokens": 5},
        {"content_present": False, "content_type": None, "content_length": None,
         "content_nonblank": None, "reasoning_present": False,
         "refusal_present": False, "finish_reason": None},
    ),
    (
        {"role": "assistant", "content": None,
         "reasoning_content": "HIDDEN_REASONING"}, "stop",
        {"prompt_tokens": 9, "completion_tokens": 6, "total_tokens": 15},
        {"content_present": True, "content_type": "null", "content_length": None,
         "content_nonblank": None, "reasoning_present": True,
         "refusal_present": False, "finish_reason": "stop"},
    ),
    (
        {"role": "assistant", "content": None,
         "refusal": "HIDDEN_REFUSAL"}, "content_filter", None,
        {"content_present": True, "content_type": "null", "content_length": None,
         "content_nonblank": None, "reasoning_present": False,
         "refusal_present": True, "finish_reason": "content_filter"},
    ),
])
async def test_invalid_content_preserves_only_safe_response_metadata(
        message, finish_reason, usage, expected):
    choices = {"message": message}
    if finish_reason is not None:
        choices["finish_reason"] = finish_reason
    payload = {
        "id": "resp_invalid",
        "model": "gateway-label",
        "choices": [choices],
        "platform": {"credits_consumed": "0.4"},
    }
    if usage is not None:
        payload["usage"] = usage

    async def handler(request):
        return httpx.Response(200, json=payload)

    api = client(handler)
    try:
        with pytest.raises(AIError) as caught:
            await api.generate(MODEL_CLAUDE, "s", "p", 10)
    finally:
        await api.close()
    error = caught.value
    metadata = error.metadata
    diagnostics = metadata["response_metadata"]
    assert error.code == "invalid_response" and error.retryable is False
    assert metadata["actual_model"] == "gateway-label"
    assert metadata["response_id"] == "resp_invalid"
    assert metadata["finish_reason"] == expected["finish_reason"]
    assert metadata["cost"] == "0.4" and metadata["cost_unit"] == "credits"
    assert diagnostics["choices_count"] == 1
    assert diagnostics["message_present"] is True
    assert diagnostics["content_present"] is expected["content_present"]
    assert diagnostics["content_type"] == expected["content_type"]
    assert diagnostics["content_length"] is expected["content_length"]
    assert diagnostics["content_nonblank"] is expected["content_nonblank"]
    assert diagnostics["reasoning_content_present"] is expected["reasoning_present"]
    assert diagnostics["refusal_present"] is expected["refusal_present"]
    if expected["reasoning_present"]:
        assert diagnostics["reasoning_content_type"] == "str"
        assert diagnostics["reasoning_content_length"] == len("HIDDEN_REASONING")
    if usage is None:
        assert metadata["usage_source"] == "unavailable"
        assert metadata["prompt_tokens"] is None
        assert metadata["completion_tokens"] is None
        assert metadata["total_tokens"] is None
        assert diagnostics["usage_details"] is None
    else:
        assert metadata["usage_source"] == "provider_response"
        assert metadata["prompt_tokens"] == usage["prompt_tokens"]
        assert metadata["completion_tokens"] == usage["completion_tokens"]
        assert metadata["total_tokens"] == usage["total_tokens"]
        if "completion_tokens_details" in usage:
            assert diagnostics["usage_details"] == {
                "completion_tokens_details": {"reasoning_tokens": 4}}
    serialized = json.dumps(metadata, ensure_ascii=False)
    assert "HIDDEN_REASONING" not in serialized
    assert "HIDDEN_REFUSAL" not in serialized


@pytest.mark.asyncio
async def test_list_content_records_types_and_text_presence_without_text():
    async def handler(request):
        return httpx.Response(200, json={
            "id": "resp_parts", "model": "gateway-label",
            "choices": [{
                "message": {"content": [
                    {"type": "text", "text": "HIDDEN_PART"},
                    {"type": "image_url", "image_url": {"url": "PRIVATE_URL"}},
                    "TEXT_PART",
                ]},
                "finish_reason": "stop",
            }],
        })

    api = client(handler)
    try:
        with pytest.raises(AIError) as caught:
            await api.generate(MODEL_CLAUDE, "s", "p", 10)
    finally:
        await api.close()
    metadata = caught.value.metadata
    diagnostics = metadata["response_metadata"]
    assert diagnostics["content_type"] == "list"
    assert diagnostics["content_present"] is True
    assert diagnostics["content_item_count"] == 3
    assert diagnostics["content_item_types"] == ["dict", "str"]
    assert diagnostics["content_part_kinds"] == ["image_url", "text"]
    assert diagnostics["content_has_text_part"] is True
    assert diagnostics["content_text_length"] == len("HIDDEN_PART") + len("TEXT_PART")
    serialized = json.dumps(metadata, ensure_ascii=False)
    assert "HIDDEN_PART" not in serialized and "PRIVATE_URL" not in serialized


@pytest.mark.asyncio
async def test_invalid_json_is_classified_without_inventing_metadata():
    async def handler(request):
        return httpx.Response(200, text="not-json SECRET")

    api = client(handler)
    try:
        with pytest.raises(AIError) as caught:
            await api.generate(MODEL_CLAUDE, "s", "p", 10)
    finally:
        await api.close()
    assert caught.value.code == "invalid_response"
    assert caught.value.provider_status == 200
    assert caught.value.metadata == {}
    assert "SECRET" not in str(caught.value)
