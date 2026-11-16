
import asyncio

import pytest
import pytest_asyncio

from httpx import ASGITransport, AsyncClient

from app.main import create_app
from app.config import Settings
from types import SimpleNamespace

from app.ai import AIResult, AIError, FreeLMClient
from freelm.errors import (
    NoProvidersAvailable,
    RateLimited,
    AuthError,
    ProviderError,
)


class FakeAI:
    def __init__(self, outcomes=None):
        self.outcomes = outcomes or {}
        self.calls = []

    async def generate(
        self,
        routes,
        settings,
        system,
        prompt,
        max_tokens,
    ):
        last_error = None

        for route in routes:
            self.calls.append(
                (route.provider, route.model, prompt)
            )

            value = self.outcomes.get(
                route.provider,
                "answer-" + route.provider,
            )

            if isinstance(value, Exception):
                last_error = value
                continue

            await asyncio.sleep(0)

            return AIResult(
                value,
                route.provider,
                route.model,
            )

        if last_error:
            raise last_error

        raise AIError(
            "provider_unavailable",
            "No provider succeeded",
        )

    async def close(self):
        pass


@pytest_asyncio.fixture
async def client(tmp_path):
    settings = Settings(
        database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
        groq_api_key="g",
        openrouter_api_key="o",
        cloudflare_api_token="cf",
        cloudflare_account_id="test-account",
        zai_api_key="z",
    )

    fake = FakeAI()
    app = create_app(settings, fake)

    async with app.router.lifespan_context(app):
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://127.0.0.1:8000",
        ) as c:
            yield c, fake


async def wait_for_result(client, sid):
    for _ in range(100):
        response = await client.get(
            "/api/council/" + sid
        )

        data = response.json()

        if data["status"] in {
            "completed",
            "partial",
            "failed",
            "interrupted",
        }:
            return data

        await asyncio.sleep(0.05)

    raise AssertionError("Council did not finish in time")


@pytest.mark.asyncio
async def test_completed(client):
    c, fake = client

    response = await c.post(
        "/api/council",
        json={"question": "Q"},
    )

    assert response.status_code == 202

    sid = response.json()["session_id"]
    data = await wait_for_result(c, sid)

    assert data["status"] == "completed"
    assert data["judge"]["status"] == "succeeded"
    assert len(fake.calls) == 4


@pytest.mark.asyncio
async def test_provider_fallback(client):
    c, fake = client

    fake.outcomes = {
        "groq": AIError("provider_error", "Simulated failure"),
    }

    response = await c.post(
        "/api/council",
        json={"question": "Test fallback"},
    )

    assert response.status_code == 202

    sid = response.json()["session_id"]
    data = await wait_for_result(c, sid)

    assert data["status"] == "completed"

    attempted = [
        call[0] for call in fake.calls
    ]

    assert "groq" in attempted
    assert "openrouter" in attempted


@pytest.mark.asyncio
async def test_partial_and_retry(client):
    c, fake = client

    fake.outcomes = {
        "groq": AIError("provider_error", "Groq failed"),
        "openrouter": AIError(
            "provider_error",
            "OpenRouter failed",
        ),
    }

    response = await c.post(
        "/api/council",
        json={"question": "Q"},
    )

    sid = response.json()["session_id"]
    data = await wait_for_result(c, sid)

    assert data["status"] == "partial"

    retry = await c.post(
        "/api/council/" + sid + "/retry"
    )

    assert retry.status_code == 202


@pytest.mark.asyncio
async def test_validation_and_history(client):
    c, _ = client

    assert (
        await c.post(
            "/api/council",
            json={"question": " "},
        )
    ).status_code == 422

    assert (
        await c.get("/api/council/not-a-uuid")
    ).status_code == 422

    assert (
        await c.get("/api/history?limit=101")
    ).status_code == 422

    assert (
        await c.get("/api/health")
    ).status_code == 200

def make_candidate(provider="groq", model="test-model"):
    return SimpleNamespace(
        provider=SimpleNamespace(name=provider),
        model=model,
    )


@pytest.mark.parametrize(
    "error, expected",
    [
        *[
            (RateLimited(provider, 429), "rate_limited")
            for provider in (
                "groq",
                "openrouter",
                "cloudflare",
                "zai",
                "kilo",
            )
        ],
        *[
            (AuthError(provider, 401), "authentication_failed")
            for provider in (
                "groq",
                "openrouter",
                "cloudflare",
                "zai",
                "kilo",
            )
        ],
        (
            ProviderError("groq", 503),
            "provider_unavailable",
        ),
        (TimeoutError(), "timeout"),
        (ValueError("unknown"), "provider_error"),
    ],
)
def test_classify_direct_errors(error, expected):
    assert FreeLMClient._classify_error(error) == expected


def test_classify_nested_rate_limit():
    candidate = make_candidate()

    error = NoProvidersAvailable([
        (candidate, RateLimited("groq", 429)),
    ])

    assert (
        FreeLMClient._classify_error(error)
        == "rate_limited"
    )


def test_classify_nested_auth_error():
    candidate = make_candidate()

    error = NoProvidersAvailable([
        (candidate, AuthError("groq", 401)),
    ])

    assert (
        FreeLMClient._classify_error(error)
        == "authentication_failed"
    )


def test_classify_uses_last_attempt():
    candidate1 = make_candidate("groq")
    candidate2 = make_candidate("openrouter")

    error = NoProvidersAvailable([
        (candidate1, RateLimited("groq", 429)),
        (candidate2, ProviderError("openrouter", 503)),
    ])

    assert (
        FreeLMClient._classify_error(error)
        == "provider_unavailable"
    )

@pytest.mark.asyncio
async def test_freelm_client_fallback_on_nested_rate_limit(
    monkeypatch,
):
    settings = Settings(
        groq_api_key="g",
        openrouter_api_key="o",
    )

    client = FreeLMClient()
    attempted = []

    async def fake_try_route(
        route,
        settings,
        system,
        prompt,
        max_tokens,
    ):
        attempted.append(route.provider)

        if route.provider == "groq":
            candidate = make_candidate(
                "groq",
                route.model,
            )

            raise NoProvidersAvailable([
                (
                    candidate,
                    RateLimited("groq", 429),
                ),
            ])

        return AIResult(
            "Backup answer",
            route.provider,
            route.model,
        )

    monkeypatch.setattr(
        client,
        "_try_route",
        fake_try_route,
    )

    result = await client.generate(
        settings.experts[0].routes,
        settings,
        "System prompt",
        "Test question",
        128,
    )

    assert attempted == ["groq", "openrouter"]
    assert result.provider == "openrouter"
    assert result.text == "Backup answer"
