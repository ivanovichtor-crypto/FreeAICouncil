"""Single Tooken Provider client for the four fixed council models."""
import asyncio
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from email.utils import parsedate_to_datetime
from typing import Protocol

import httpx

from .config import TOOKEN_API_BASE, TOOKEN_CHAT_PATH


@dataclass
class AIResult:
    text: str
    provider: str | None
    model: str | None
    requested_provider: str | None = None
    requested_model: str | None = None
    actual_provider: str | None = None
    actual_model: str | None = None
    identity_source: str = "unknown"
    canonical_model_id: str | None = None
    identity_confirmed: bool = False
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    usage_source: str = "unavailable"
    latency_ms: float | None = None
    finish_reason: str | None = None
    response_id: str | None = None
    response_metadata: dict | None = None
    http_status: int | None = None
    usage_details: dict | None = None
    cost: str | None = None
    cost_unit: str | None = None


_SAFE_USAGE_DETAIL_FIELDS = {
    "prompt_tokens_details": frozenset({"cached_tokens", "audio_tokens"}),
    "completion_tokens_details": frozenset({
        "audio_tokens",
        "reasoning_tokens",
        "accepted_prediction_tokens",
        "rejected_prediction_tokens",
    }),
}


_KNOWN_FINISH_REASONS = frozenset({
    "stop",
    "length",
    "content_filter",
    "tool_calls",
    "function_call",
})


def truncation_state(finish_reason):
    """Return True/False for a recognised terminal reason, else None."""
    if finish_reason == "length":
        return True
    if finish_reason in _KNOWN_FINISH_REASONS:
        return False
    return None


def safe_usage_details(value) -> dict:
    """Keep only documented, nonnegative-integer usage details."""
    if not isinstance(value, Mapping):
        return {}
    result = {}
    reasoning_tokens = value.get("reasoning_tokens")
    if type(reasoning_tokens) is int and reasoning_tokens >= 0:
        result["reasoning_tokens"] = reasoning_tokens
    for detail_name, allowed_fields in _SAFE_USAGE_DETAIL_FIELDS.items():
        details = value.get(detail_name)
        if not isinstance(details, Mapping):
            continue
        safe = {}
        for field in allowed_fields:
            if field not in details:
                continue
            item = details[field]
            if type(item) is int and item >= 0:
                safe[field] = item
        if safe:
            result[detail_name] = safe
    return result


class AIError(Exception):
    def __init__(
        self,
        code="provider_error",
        message="AI provider request failed",
        *,
        dispatched=None,
        provider_status=None,
        retryable=False,
        retry_after=None,
        latency_ms=None,
        metadata=None,
    ):
        self.code = code
        self.message = message
        # None is unknown and is charged conservatively. False is reserved for
        # failures proven to occur before the request could be sent.
        self.dispatched = dispatched
        self.provider_status = (
            provider_status
            if type(provider_status) is int and provider_status >= 0
            else None
        )
        self.retryable = bool(retryable)
        self.retry_after = retry_after if (
            type(retry_after) in (int, float)
            and math.isfinite(float(retry_after))
            and retry_after >= 0
        ) else None
        self.latency_ms = latency_ms
        # Only fields produced by the client's safe response summary belong here.
        self.metadata = dict(metadata) if isinstance(metadata, Mapping) else {}
        super().__init__(message)


def request_messages(system: str, prompt: str):
    """The exact two-message OpenAI-compatible request used by every model."""
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": prompt},
    ]


def claim_cost(payload: Mapping):
    """Return an explicitly labelled gateway credit value when it is safe."""
    platform = payload.get("platform")
    if not isinstance(platform, Mapping):
        return None, None
    value = platform.get("credits_consumed")
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None, None
    try:
        amount = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None, None
    if not amount.is_finite() or amount < 0:
        return None, None
    return str(amount), "credits"


def _retry_after(response):
    raw = response.headers.get("Retry-After")
    if raw is None:
        return None
    value = raw.strip()
    try:
        seconds = float(value)
        if math.isfinite(seconds) and seconds >= 0:
            return seconds
        return None
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())
    except (TypeError, ValueError, OverflowError):
        return None


def _error_for_status(response):
    status = response.status_code
    retry_after = _retry_after(response)
    if status == 429:
        return AIError("rate_limited", "AI gateway rate limit exceeded",
                       dispatched=True, provider_status=status, retryable=True,
                       retry_after=retry_after)
    if status in {500, 502, 503, 504}:
        return AIError("provider_unavailable", "AI gateway is temporarily unavailable",
                       dispatched=True, provider_status=status, retryable=True,
                       retry_after=retry_after)
    if status in {401, 403}:
        code = "authentication_failed"
        message = "AI gateway rejected the API key"
    elif status == 402:
        code = "insufficient_credits"
        message = "AI gateway account has insufficient credits"
    elif status == 404:
        code = "model_unavailable"
        message = "The configured model is unavailable"
    elif status == 400 or status == 422:
        code = "invalid_request"
        message = "AI gateway rejected the request"
    else:
        code = "provider_error"
        message = "AI gateway request failed"
    return AIError(code, message, dispatched=True, provider_status=status,
                   retryable=False)


def _usage_metadata(payload):
    usage = payload.get("usage")
    values = {
        "prompt_tokens": None,
        "completion_tokens": None,
        "total_tokens": None,
        "usage_source": "unavailable",
        "usage_details": None,
    }
    if usage is None:
        return values
    names = ("prompt_tokens", "completion_tokens", "total_tokens")
    valid = (
        isinstance(usage, Mapping)
        and any(name in usage for name in names)
        and all(type(usage[name]) is int and usage[name] >= 0
                for name in names if name in usage)
        and not ("total_tokens" in usage and any(
            usage["total_tokens"] < usage[name]
            for name in ("prompt_tokens", "completion_tokens") if name in usage))
        and not (all(name in usage for name in names)
                 and usage["total_tokens"] != usage["prompt_tokens"] + usage["completion_tokens"])
    )
    if not valid:
        values["usage_source"] = "invalid"
        return values
    values.update({name: usage.get(name) for name in names})
    details = safe_usage_details(usage)
    values["usage_details"] = details or None
    values["usage_source"] = "provider_response"
    return values


def _safe_text_value(value, max_length):
    if not isinstance(value, str):
        return None
    value = value.strip()
    return value[:max_length] if value else None


def _value_type(value):
    if value is None:
        return "null"
    return type(value).__name__


def _message_field_summary(message, name):
    present = isinstance(message, Mapping) and name in message
    value = message.get(name) if present else None
    summary = {
        f"{name}_present": present,
        f"{name}_type": _value_type(value) if present else None,
        f"{name}_length": (len(value) if isinstance(value, str) else None),
        f"{name}_nonblank": (bool(value.strip())
                             if isinstance(value, str) else None),
    }
    if isinstance(value, list):
        parts = value[:1000]
        types = sorted({_value_type(part) for part in parts})[:20]
        kinds = sorted({
            kind for part in parts if isinstance(part, Mapping)
            for kind in [_safe_text_value(part.get("type"), 40)] if kind
        })[:20]
        text_length = 0
        has_text = False
        for part in parts:
            text = part if isinstance(part, str) else (
                part.get("text") if isinstance(part, Mapping) else None)
            if isinstance(text, str):
                text_length += len(text)
                has_text = has_text or bool(text.strip())
        summary.update({
            f"{name}_item_count": len(value),
            f"{name}_items_scanned": len(parts),
            f"{name}_item_types": types,
            f"{name}_part_kinds": kinds,
            f"{name}_has_text_part": has_text,
            f"{name}_text_length": text_length,
        })
    return summary


def _response_diagnostics(payload, message, usage):
    """Small, content-free response summary safe to persist on success/failure."""
    choices = payload.get("choices")
    summary = {
        "choices_count": len(choices) if isinstance(choices, list) else None,
        "message_present": isinstance(message, Mapping),
        "usage_details": usage.get("usage_details"),
    }
    for field in ("content", "refusal", "reasoning_content"):
        summary.update(_message_field_summary(message, field))
    return summary


def _response_details(payload):
    """Extract safe metadata plus the objects needed for assistant-text validation."""
    choices = payload.get("choices")
    first = choices[0] if isinstance(choices, list) and choices else None
    message = first.get("message") if isinstance(first, Mapping) else None
    usage = _usage_metadata(payload)
    cost, cost_unit = claim_cost(payload)
    returned_model = _safe_text_value(payload.get("model"), 150)
    response_id = _safe_text_value(payload.get("id"), 200)
    finish_reason = _safe_text_value(
        first.get("finish_reason") if isinstance(first, Mapping) else None, 80)
    diagnostics = _response_diagnostics(payload, message, usage)
    return message, usage, {
        "actual_model": returned_model,
        "response_id": response_id,
        "finish_reason": finish_reason,
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": usage["completion_tokens"],
        "total_tokens": usage["total_tokens"],
        "usage_source": usage["usage_source"],
        "cost": cost,
        "cost_unit": cost_unit,
        "response_metadata": diagnostics,
    }


class AIClient(Protocol):
    async def generate(self, model, system, prompt, max_tokens) -> AIResult:
        ...

    async def close(self) -> None:
        ...


class TookenClient:
    """One shared HTTP transport; retries belong to the council dispatcher."""

    def __init__(self, api_key="", *, timeout=60.0, transport=None):
        self._api_key = api_key or ""
        self._owns_client = True
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout),
            transport=transport,
        )

    async def generate(self, model, system, prompt, max_tokens) -> AIResult:
        if not self._api_key.strip():
            raise AIError("missing_api_key", "TOOKEN_API_KEY is not configured",
                          dispatched=False)
        if not isinstance(model, str) or not model.strip():
            raise AIError("invalid_model", "A fixed model ID is required", dispatched=False)
        if type(max_tokens) is not int or max_tokens < 1:
            raise AIError("invalid_max_tokens", "max_tokens must be a positive integer",
                          dispatched=False)
        if not isinstance(system, str) or not isinstance(prompt, str):
            raise AIError("invalid_messages", "System and user messages must be text",
                          dispatched=False)

        body = {
            "model": model,
            "messages": request_messages(system, prompt),
            "max_tokens": max_tokens,
            "temperature": 0.2,
            "stream": False,
        }
        started = time.monotonic()
        try:
            response = await self._client.post(
                TOOKEN_API_BASE + TOOKEN_CHAT_PATH,
                headers={"Authorization": f"Bearer {self._api_key}"},
                json=body,
            )
        except httpx.TimeoutException:
            raise AIError("timeout", "AI gateway request timed out", dispatched=True,
                          retryable=True) from None
        except httpx.TransportError:
            raise AIError("network_error", "AI gateway connection failed",
                          dispatched=True, retryable=True) from None
        except httpx.HTTPError:
            raise AIError("transport_error", "AI gateway transport failed",
                          dispatched=True) from None
        except asyncio.CancelledError:
            raise

        latency_ms = (time.monotonic() - started) * 1000
        if not response.is_success:
            error = _error_for_status(response)
            try:
                error_payload = response.json()
            except ValueError:
                error_payload = None
            if isinstance(error_payload, Mapping):
                _, _, error.metadata = _response_details(error_payload)
            error.latency_ms = latency_ms
            raise error
        try:
            payload = response.json()
        except ValueError:
            raise AIError("invalid_response", "AI gateway returned invalid JSON",
                          dispatched=True, provider_status=response.status_code,
                          latency_ms=latency_ms) from None
        if not isinstance(payload, Mapping):
            raise AIError("invalid_response", "AI gateway returned an invalid response",
                          dispatched=True, provider_status=response.status_code,
                          latency_ms=latency_ms)

        message, usage_metadata, response_metadata = _response_details(payload)
        text = message.get("content") if isinstance(message, Mapping) else None
        if not isinstance(text, str) or not text.strip():
            raise AIError("invalid_response", "AI gateway returned no assistant text",
                          dispatched=True, provider_status=response.status_code,
                          latency_ms=latency_ms, metadata=response_metadata)
        return AIResult(
            text=text.strip(),
            provider="tooken",
            model=response_metadata["actual_model"],
            requested_provider="tooken",
            requested_model=model,
            actual_provider="tooken",
            actual_model=response_metadata["actual_model"],
            # The participant is defined by the model ID pinned in code, not by
            # an optional display name returned by the gateway.
            identity_source="fixed_tooken_model",
            canonical_model_id=model,
            identity_confirmed=True,
            latency_ms=latency_ms,
            finish_reason=response_metadata["finish_reason"],
            response_id=response_metadata["response_id"],
            response_metadata=response_metadata["response_metadata"],
            http_status=response.status_code,
            cost=response_metadata["cost"],
            cost_unit=response_metadata["cost_unit"],
            **usage_metadata,
        )

    async def close(self):
        if self._owns_client:
            await self._client.aclose()
