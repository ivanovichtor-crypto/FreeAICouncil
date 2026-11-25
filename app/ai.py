
import asyncio
from dataclasses import dataclass
from typing import Protocol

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
            metadata["usage_source"] = "provider_response"
        else:
            metadata["usage_source"] = "invalid"
    return metadata


class AIError(Exception):
    def __init__(
        self,
        code="provider_error",
        message="AI provider request failed",
    ):
        self.code = code
        self.message = message
        super().__init__(message)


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
    """Sequential provider failover using FreeLM."""

    def __init__(self):
        self.provider_classes = None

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

        if route.provider == "kilo":
            return provider_class(api_key) if api_key else provider_class()

        if route.provider == "cloudflare":
            account_id = getattr(
                settings,
                route.account_id_key,
                "",
            )
            return provider_class(api_key, account_id=account_id)

        return provider_class(api_key)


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

    async def _try_route(
        self,
        route,
        settings,
        system,
        prompt,
        max_tokens,
    ):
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
            response = await client.chat(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                model=route.model,
                max_tokens=max_tokens,
                temperature=0.2,
            )

        answer = (response.text or "").strip()

        if not answer:
            raise AIError(
                "empty_response",
                "Provider returned an empty response",
            )

        return AIResult(
            text=answer,
            provider=getattr(response, "provider", None) or route.provider,
            model=getattr(response, "model", None) or route.model,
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
                )

        if last_error:
            raise last_error

        raise AIError()

    async def close(self):
        return None