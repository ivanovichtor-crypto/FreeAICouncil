import pytest
from pydantic import ValidationError

from app.config import ModelIdentityEntry, Settings
from app.reviews import resolve_identity


def entry(provider, model, canonical="shared"):
    return ModelIdentityEntry(provider=provider, model=model,
                              canonical_id=canonical, source="test fixture evidence")


def test_explicit_aliases_across_providers():
    catalog = (entry("groq", "openai/gpt-oss-20b"),
               entry("cloudflare", "@cf/openai/gpt-oss-20b"))
    a = resolve_identity("groq", "openai/gpt-oss-20b", catalog)
    b = resolve_identity("cloudflare", "@cf/openai/gpt-oss-20b", catalog)
    assert a.confirmed and b.confirmed
    assert a.canonical_id == b.canonical_id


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
