import asyncio

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from app.config import (MODEL_CLAUDE, MODEL_DEEPSEEK, MODEL_GLM, MODEL_GPT,
                        TOOKEN_API_BASE, Settings)
from app.main import create_app


def test_only_one_key_controls_readiness_and_roster_is_fixed():
    empty = Settings(_env_file=None)
    assert not empty.readiness_status().admission_ready
    assert empty.readiness_status().reason == "missing_api_key"
    settings = Settings(_env_file=None, tooken_api_key="one-key")
    status = settings.readiness_status()
    assert status.admission_ready and status.complete_ready
    assert [slot.name for slot in settings.collective_participants] == [
        "expert_a", "expert_b", "expert_c", "expert_d"]
    assert [slot.model for slot in settings.collective_participants] == [
        MODEL_DEEPSEEK, MODEL_CLAUDE, MODEL_GPT, MODEL_GLM]
    assert len(set(slot.model for slot in settings.collective_participants)) == 4
    assert all(len(slot.routes) == 1 and slot.provider == "tooken"
               for slot in settings.collective_participants)
    assert TOOKEN_API_BASE == "https://tooken.club/v1"


def test_stage_output_limits_are_built_in_defaults():
    settings = Settings(_env_file=None)
    assert settings.generation_output_tokens == 4096
    assert settings.review_output_tokens == 4096
    assert settings.synthesis_output_tokens == 4096


def test_old_provider_and_qualification_environment_has_no_effect():
    settings = Settings(
        _env_file=None, tooken_api_key="one-key",
        groq_api_key="old", openrouter_api_key="old", cloudflare_token="old",
        model_identity_catalog="[]", model_route_capabilities="[]",
    )
    assert [slot.name for slot in settings.collective_participants] == [
        "expert_a", "expert_b", "expert_c", "expert_d"]
    assert settings.readiness_status().admission_ready


def test_model_ids_cannot_be_overridden_by_environment():
    settings = Settings(_env_file=None, tooken_api_key="one-key",
                        model_deepseek="auto", expert_a_model="auto")
    assert settings.collective_participants[0].model == MODEL_DEEPSEEK


@pytest.mark.asyncio
async def test_missing_key_is_declared_without_network_and_council_is_rejected(tmp_path):
    settings = Settings(_env_file=None, tooken_api_key="",
                        database_url=f"sqlite+aiosqlite:///{tmp_path}/no-key.db")
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app),
                               base_url="http://127.0.0.1:8000") as client:
            readiness = (await client.get("/api/readiness")).json()
            assert readiness["ready"] is False
            assert readiness["reason"] == "missing_api_key"
            response = await client.post("/api/council", json={"question": "Q"})
            assert response.status_code == 503
            assert response.json()["detail"]["code"] == "missing_api_key"
