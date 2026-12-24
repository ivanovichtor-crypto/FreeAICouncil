
import asyncio
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

from . import fingerprint as route_fingerprint
from .config import ModelRoute, Settings


@dataclass
class AIResult:
    text: str
    provider: str | None
    model: str | None
    # provider/model above retain the legacy display fallback, not identity evidence.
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
    http_status: int | None = None
    usage_details: dict | None = None


_SAFE_USAGE_DETAIL_FIELDS = {
    "prompt_tokens_details": frozenset({"cached_tokens", "audio_tokens"}),
    "completion_tokens_details": frozenset({
        "audio_tokens",
        "reasoning_tokens",
        "accepted_prediction_tokens",
        "rejected_prediction_tokens",
    }),
}


def safe_usage_details(value) -> dict:
    """Keep only documented, nonnegative-integer usage detail metadata.

    Provider responses may contain arbitrary extra keys.  Only an explicit
    allowlist with an expected type is ever persisted in diagnostics.
    """
    if not isinstance(value, Mapping):
        return {}
    result = {}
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


def response_metadata(response, route, catalog):
    """FreeLM 0.5.2: raw preserves missing/invalid usage; Usage does not."""
    from .reviews import resolve_identity

    def nonblank(value):
        return value if isinstance(value, str) and value.strip() else None

    provider = nonblank(getattr(response, "provider", None))
    raw = getattr(response, "raw", None)
    raw = raw if isinstance(raw, dict) else {}
    # Read the provider's JSON, never the requested route or an alias guess.
    model = nonblank(raw.get("model"))
    identity = resolve_identity(provider, model, catalog)
    metadata = dict(
        requested_provider=route.provider, requested_model=route.model,
        actual_provider=provider, actual_model=model,
        canonical_model_id=identity.canonical_id,
        identity_confirmed=identity.confirmed,
        identity_source=(identity.source if identity.confirmed else
                         "provider_response" if model else "unknown"),
        usage_source="unavailable",
    )
    usage = raw.get("usage")
    if usage is not None:
        names = ("prompt_tokens", "completion_tokens", "total_tokens")
        if (isinstance(usage, dict) and any(k in usage for k in names)
                and all(type(usage[k]) is int and usage[k] >= 0
                        for k in names if k in usage)
                and not ("total_tokens" in usage and any(
                    usage["total_tokens"] < usage[k]
                    for k in ("prompt_tokens", "completion_tokens") if k in usage))
                and not (all(k in usage for k in names)
                         and usage["total_tokens"] != usage["prompt_tokens"] + usage["completion_tokens"])):
            metadata.update({k: usage.get(k) for k in names})
            details = safe_usage_details(usage)
            metadata["usage_details"] = details or None
            metadata["usage_source"] = "provider_response"
        else:
            metadata["usage_source"] = "invalid"
    return metadata


class AIError(Exception):
    def __init__(
        self,
        code="provider_error",
        message="AI provider request failed",
        *,
        dispatched=None,
        provider_status=None,
    ):
        self.code = code
        self.message = message
        # None is unknown and therefore charged conservatively. False is set
        # only for failures proven to occur before the provider request begins.
        self.dispatched = dispatched
        self.provider_status = (
            provider_status
            if type(provider_status) is int and provider_status >= 0
            else None
        )
        super().__init__(message)


def request_messages(system, prompt):
    """Build the exact OpenAI-chat request messages used by this adapter."""
    roles = route_fingerprint.request_message_roles()
    return [
        {"role": role, "content": content}
        for role, content in zip(roles, (system, prompt), strict=True)
    ]


def request_parameters(route, max_tokens):
    """Build the model/sampling parameters for one provider request."""
    return {
        "model": route.model,
        "max_tokens": max_tokens,
        "temperature": route_fingerprint.request_temperature(),
    }


class AIClient(Protocol):
    async def generate(
        self,
        routes: tuple[ModelRoute, ...],
        settings: Settings,
        system: str,
        prompt: str,
        max_tokens: int,
    ) -> AIResult:
        ...

    async def close(self) -> None:
        ...


class FreeLMClient:
    """Low-level transport adapter over FreeLM.

    This is not an authorized council-dispatch API: it applies no collective
    qualification, participant binding, output-capacity gate, budget
    reservation or synthesis-winner check. Application orchestration must call
    only ``CollectiveAI.generate``; direct transport calls bypass evidence and
    policy controls.
    """

    def __init__(self):
        self.provider_classes = None

    async def probe(self, route, settings, system, prompt, max_tokens):
        """Run one Stage 6.8 diagnostic attempt through the pinned adapter.

        This is not council dispatch: it performs exactly one route with no
        fallback, retry, qualification or budget policy. The qualification CLI
        is the only intended caller.
        """
        try:
            return await self._try_route(
                route, settings, system, prompt, max_tokens
            )
        except AIError:
            raise
        except Exception as exc:
            # FreeLM may raise NoProvidersAvailable after a provider HTTP
            # error. Normalize it exactly like the application transport
            # boundary does, retaining only the status/classification.
            raise AIError(
                self._classify_error(exc),
                "AI provider request failed",
                provider_status=self._provider_status(exc),
            ) from exc

    def _load_providers(self):
        if self.provider_classes is None:
            from freelm import (
                Groq,
                OpenRouter,
                CloudflareWorkersAI,
                ZAI,
                Kilo,
            )

            self.provider_classes = {
                "groq": Groq,
                "openrouter": OpenRouter,
                "cloudflare": CloudflareWorkersAI,
                "zai": ZAI,
                "kilo": Kilo,
            }

        return self.provider_classes

    def _make_provider(self, route, settings):
        classes = self._load_providers()
        provider_class = classes.get(route.provider)

        if provider_class is None:
            raise AIError(
                "unknown_provider",
                "Unknown AI provider",
            )

        api_key = (
            getattr(settings, route.key_name, "")
            if route.key_name
            else ""
        )

        # FreeLM 0.5.2 otherwise enables live /models discovery by default for
        # some providers, which can await network work before the chat POST.
        # Pin only the exact configured model and disable discovery explicitly.
        from freelm import ModelSpec

        provider_options = {
            "discover": False,
            "models": (ModelSpec(route.model, ("chat",)),),
        }

        if route.provider == "kilo":
            return (
                provider_class(api_key, **provider_options)
                if api_key
                else provider_class(**provider_options)
            )

        if route.provider == "cloudflare":
            account_id = getattr(
                settings,
                route.account_id_key,
                "",
            )
            return provider_class(
                api_key,
                account_id=account_id,
                **provider_options,
            )

        return provider_class(api_key, **provider_options)

    @staticmethod
    def _register_request_hook(http_client, hook):
        """Install the mandatory dispatch-observation hook or fail closed."""
        try:
            event_hooks = getattr(http_client, "event_hooks", None)
            if not isinstance(event_hooks, Mapping):
                raise TypeError("HTTPX event_hooks is not a mapping")
            request_hooks = event_hooks["request"]
            append = getattr(request_hooks, "append", None)
            if not callable(append):
                raise TypeError("HTTPX request hooks do not support append")
            append(hook)
            if hook not in event_hooks["request"]:
                raise RuntimeError("HTTPX request hook was not registered")
        except Exception as exc:
            raise AIError(
                "transport_hook_unavailable",
                "HTTPX request hook registration failed",
                dispatched=False,
            ) from exc

    @staticmethod
    def _classify_error(exc):
        from freelm.errors import (
            AuthError,
            NoProvidersAvailable,
            ProviderError,
            RateLimited,
            Transient,
        )

        def classify_single(error):
            if isinstance(error, AuthError):
                return "authentication_failed"

            if isinstance(error, RateLimited):
                return "rate_limited"

            if isinstance(error, (TimeoutError, asyncio.TimeoutError)):
                return "timeout"

            # FreeLM 0.5.2 marks HTTPX/call timeouts explicitly; status=0
            # alone also covers non-timeout transport failures.
            if (isinstance(error, Transient) and error.status == 0
                    and error.message.startswith("timeout:")):
                return "timeout"

            if isinstance(error, ProviderError):
                if error.status in (401, 403):
                    return "authentication_failed"
                if error.status == 429:
                    return "rate_limited"
                if error.status >= 500:
                    return "provider_unavailable"

            return None

        if isinstance(exc, NoProvidersAvailable):
            # Последняя попытка лучше всего отражает итоговую ошибку.
            for _, nested_error in reversed(exc.attempts):
                result = classify_single(nested_error)
                if result:
                    return result

            return "provider_error"

        return classify_single(exc) or "provider_error"

    @staticmethod
    def _provider_status(exc):
        """Best-effort HTTP status for diagnostics; never expose response text."""

        def status_of(error):
            value = getattr(error, "status", None)
            return value if type(value) is int and value >= 0 else None

        status = status_of(exc)
        if status is not None:
            return status
        attempts = getattr(exc, "attempts", None)
        if isinstance(attempts, (list, tuple)):
            for _, nested in reversed(attempts):
                status = status_of(nested)
                if status is not None:
                    return status
        return None

    @staticmethod
    def _register_response_observer(http_client, hook):
        """Observe the HTTP status without changing dispatch or failing a call."""
        try:
            event_hooks = getattr(http_client, "event_hooks", None)
            if not isinstance(event_hooks, Mapping):
                return False
            response_hooks = event_hooks["response"]
            append = getattr(response_hooks, "append", None)
            if not callable(append):
                return False
            append(hook)
            return hook in event_hooks["response"]
        except Exception:
            return False

    async def _try_route(
        self,
        route,
        settings,
        system,
        prompt,
        max_tokens,
    ):
        dispatched = False
        http_status = None

        async def observe_chat_post(request):
            nonlocal dispatched
            if (request.method == "POST"
                    and request.url.path.endswith("/chat/completions")):
                dispatched = True

        async def observe_chat_response(response):
            nonlocal http_status
            request = getattr(response, "request", None)
            if (request is not None
                    and getattr(request, "method", None) == "POST"
                    and getattr(getattr(request, "url", None), "path", "").endswith(
                        "/chat/completions"
                    )):
                status = getattr(response, "status_code", None)
                if type(status) is int:
                    http_status = status

        try:
            from freelm import AsyncFreeLLM

            provider = self._make_provider(route, settings)

            client = AsyncFreeLLM(
                [provider],
                strategy="priority",
                hedge=False,
                max_attempts=1,
                timeout=60,
            )

            async with client:
                # The fixed provider above has discover=False and one pinned
                # model, so FreeLM's discovery pass is empty and does not yield
                # before the chat POST. FreeLM 0.5.2 creates its httpx client in
                # __aenter__; register the actual transport boundary hook
                # before any chat request can be sent. A missing or unusable
                # hook is a pre-dispatch failure, never a silent best effort.
                http_client = getattr(client, "_client", None)
                self._register_request_hook(http_client, observe_chat_post)
                # Status is diagnostic metadata only; a missing response hook
                # must not change dispatch or accounting behavior.
                self._register_response_observer(http_client, observe_chat_response)
                response = await client.chat(
                    request_messages(system, prompt),
                    **request_parameters(route, max_tokens),
                )
        except asyncio.CancelledError as exc:
            # Preserve the exact cancellation. Only a cancellation proven to
            # happen before the chat POST may release the budget reservation.
            if not dispatched:
                exc._budget_pre_dispatch = True
            raise
        except Exception as exc:
            provider_status = self._provider_status(exc)
            if dispatched:
                # Once the chat POST hook fired, never let an exception weaken
                # accounting by claiming it was a pre-dispatch failure.
                if isinstance(exc, AIError):
                    if exc.dispatched is False:
                        exc.dispatched = None
                    if exc.provider_status is None:
                        exc.provider_status = provider_status
                raise
            # The hook is the actual transport boundary. No POST was observed,
            # so this is a proven pre-dispatch failure regardless of any stale
            # dispatched flag on an exception raised during preparation.
            if isinstance(exc, AIError):
                exc.dispatched = False
                if exc.provider_status is None:
                    exc.provider_status = provider_status
                raise
            raise AIError(
                self._classify_error(exc),
                "AI provider request failed",
                dispatched=False,
                provider_status=provider_status,
            ) from exc

        answer = (response.text or "").strip()

        if not answer:
            raise AIError(
                "empty_response",
                "Provider returned an empty response",
                provider_status=http_status,
            )

        choices = getattr(response, "choices", None)
        finish_reason = None
        if isinstance(choices, (list, tuple)) and choices:
            candidate = getattr(choices[0], "finish_reason", None)
            if isinstance(candidate, str) and candidate.strip():
                finish_reason = candidate
        latency_ms = getattr(response, "latency_ms", None)
        if (type(latency_ms) not in (int, float)
                or not math.isfinite(float(latency_ms))):
            latency_ms = None

        return AIResult(
            text=answer,
            provider=getattr(response, "provider", None) or route.provider,
            model=getattr(response, "model", None) or route.model,
            latency_ms=latency_ms,
            finish_reason=finish_reason,
            http_status=http_status,
            **response_metadata(response, route, settings.model_identity_catalog),
        )

    async def generate(
        self,
        routes,
        settings,
        system,
        prompt,
        max_tokens,
    ):
        """Low-level transport call only; not authorized for council dispatch."""
        if not routes:
            raise AIError(
                "provider_unavailable",
                "No configured provider routes",
            )

        last_error = None

        for route in routes:
            try:
                return await self._try_route(
                    route,
                    settings,
                    system,
                    prompt,
                    max_tokens,
                )

            except AIError as exc:
                last_error = exc

            except Exception as exc:
                last_error = AIError(
                    self._classify_error(exc),
                    "AI provider request failed",
                    provider_status=self._provider_status(exc),
                )

        if last_error:
            raise last_error

        raise AIError()

    async def close(self):
        return None