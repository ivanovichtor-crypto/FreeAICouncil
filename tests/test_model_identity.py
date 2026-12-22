import pytest
from pydantic import ValidationError

from app.config import ModelIdentityEntry, ModelRoute, Settings
from app.reviews import resolve_identity


def entry(provider, model, canonical="shared"):
    return ModelIdentityEntry(provider=provider, model=model,
                              canonical_id=canonical, source="test fixture evidence")


def test_explicit_aliases_across_providers():
    catalog = (entry("groq", "openai/gpt-oss-120b"),
               entry("cloudflare", "@cf/openai/gpt-oss-120b"))
    a = resolve_identity("groq", "openai/gpt-oss-120b", catalog)
    b = resolve_identity("cloudflare", "@cf/openai/gpt-oss-120b", catalog)
    assert a.confirmed and b.confirmed
    assert a.canonical_id == b.canonical_id


def test_primary_route_inventory_and_cloudflare_model_change():
    settings = Settings(_env_file=None)
    slots = {slot.name: slot for slot in settings.collective_participants}

    assert slots["groq_expert"].routes == (
        ModelRoute("groq", "openai/gpt-oss-20b", "groq_api_key"),
        ModelRoute("openrouter", "google/gemma-4-31b-it:free", "openrouter_api_key"),
    )
    assert slots["cloudflare_expert"].routes == (
        ModelRoute("cloudflare", "@cf/openai/gpt-oss-120b",
                   "cloudflare_api_token", "cloudflare_account_id"),
        ModelRoute("kilo", "kilo-auto/free", "kilo_api_key",
                   keyless=True, dynamic=True),
    )
    assert slots["zai_expert"].routes == (
        ModelRoute("zai", "glm-4.7-flash", "zai_api_key"),
        ModelRoute("openrouter", "google/gemma-4-26b-a4b-it:free", "openrouter_api_key"),
    )
    assert slots["participant_d"].routes == (
        ModelRoute("openrouter", "google/gemma-4-31b-it:free", "openrouter_api_key"),
        ModelRoute("groq", "openai/gpt-oss-120b", "groq_api_key"),
    )


def test_fixture_canonical_identities_distinguish_groq_and_cloudflare_primaries():
    from collective_fakes import configured

    settings = configured()
    groq = resolve_identity(
        "groq", "openai/gpt-oss-20b", settings.model_identity_catalog)
    cloudflare = resolve_identity(
        "cloudflare", "@cf/openai/gpt-oss-120b", settings.model_identity_catalog)
    assert groq.confirmed and cloudflare.confirmed
    assert groq.canonical_id != cloudflare.canonical_id


@pytest.mark.parametrize("provider,model", [
    ("kilo", "kilo-auto/free"), ("other", "openai/gpt-oss-20b"),
])
def test_unknown_identity_is_not_inferred(provider, model):
    identity = resolve_identity(provider, model, (entry("groq", "openai/gpt-oss-20b"),))
    assert not identity.confirmed
    assert identity.canonical_id is None


def test_duplicate_alias_rejected():
    catalog = (entry("p", "m"), entry("p", "m", "other"))
    with pytest.raises(ValidationError):
        Settings(_env_file=None, model_identity_catalog=catalog)
    with pytest.raises(ValueError):
        resolve_identity("p", "m", catalog)


def test_catalog_and_ratings_default_empty():
    settings = Settings(_env_file=None)
    assert settings.model_identity_catalog == ()
    assert settings.capability_ratings == ()
    assert settings.model_route_capabilities == ()
    assert settings.model_capabilities == ()


def test_fallback_is_still_one_slot_and_runtime_is_unchanged():
    settings = Settings(_env_file=None)
    participants = settings.collective_participants
    assert len(participants) == 4
    assert len({p.name for p in participants}) == 4
    assert all(len(p.routes) == 2 for p in participants)
    assert participants[:3] == tuple(settings.experts)
    assert participants[3].routes == settings.judge.routes
    assert len(settings.experts) == 3
    assert settings.judge.name == "judge"
    dynamic_routes = [
        (route.provider, route.model)
        for participant in participants for route in participant.routes
        if route.dynamic
    ]
    assert dynamic_routes == [("kilo", "kilo-auto/free")]
