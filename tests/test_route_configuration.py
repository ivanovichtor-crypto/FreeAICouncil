from dataclasses import replace
from datetime import datetime, timezone
from importlib import import_module
import ast
import asyncio
import os
from pathlib import Path
import subprocess
import sys

from httpx import ASGITransport, AsyncClient
import pytest
from pydantic import ValidationError
from sqlalchemy import func, select

from app import fingerprint as route_fingerprint
from app.ai import AIError
from app.collective_ai import CollectiveAI
from app.config import (
    InputCalibrationEvidence,
    ModelCapabilities,
    ModelIdentityEntry,
    ModelRouteCapabilities,
    ReportedIdentityEvidence,
    Settings,
)
from app.db import CouncilSession
from app.main import create_app
from collective_fakes import CollectiveFake


OBSERVED_AT = datetime(2026, 1, 1, tzinfo=timezone.utc)

GROQ_20B = ("groq", "openai/gpt-oss-20b")
GEMMA_31B = ("openrouter", "google/gemma-4-31b-it:free")
CLOUDFLARE_120B = ("cloudflare", "@cf/openai/gpt-oss-120b")
ZAI_FLASH = ("zai", "glm-4.7-flash")
GEMMA_26B = ("openrouter", "google/gemma-4-26b-a4b-it:free")
GROQ_120B = ("groq", "openai/gpt-oss-120b")

FIXED_ROUTES = (
    GROQ_20B,
    GEMMA_31B,
    CLOUDFLARE_120B,
    ZAI_FLASH,
    GEMMA_26B,
    GROQ_120B,
)

DEFAULT_CANONICALS = {
    GROQ_20B: "canonical/groq-gpt-oss-20b",
    GEMMA_31B: "canonical/gemma-4-31b-it-free",
    CLOUDFLARE_120B: "canonical/cloudflare-gpt-oss-120b",
    ZAI_FLASH: "canonical/glm-4-7-flash",
    GEMMA_26B: "canonical/gemma-4-26b-a4b-it-free",
    GROQ_120B: "canonical/groq-gpt-oss-120b",
}

CREDENTIALS = {
    "groq_api_key": "test",
    "openrouter_api_key": "test",
    "cloudflare_api_token": "test",
    "cloudflare_account_id": "test",
    "zai_api_key": "test",
}

DEFAULT = object()


def route(provider, model):
    for slot in Settings(_env_file=None).collective_participants:
        for candidate in slot.routes:
            if (candidate.provider, candidate.model) == (provider, model):
                return candidate
    raise AssertionError((provider, model))


def identity_entry(provider, model, canonical=None):
    return ModelIdentityEntry(
        provider=provider,
        model=model,
        canonical_id=canonical or DEFAULT_CANONICALS[(provider, model)],
        source="test fixture identity evidence",
    )


def identity_catalog(canonicals=None, extra=()):
    values = dict(DEFAULT_CANONICALS)
    if canonicals:
        values.update(canonicals)
    entries = [identity_entry(provider, model, canonical)
               for (provider, model), canonical in values.items()]
    entries.extend(extra)
    return tuple(entries)


def fingerprint_for(provider, model):
    return Settings(_env_file=None).configuration_fingerprint_for(route(provider, model))


def patch_module_source(monkeypatch, tmp_path, module_name, old, new):
    """Point one contract module at a temporary revised source file."""
    module = import_module(module_name)
    source = Path(module.__file__).resolve().read_bytes().decode("utf-8-sig")
    source = source.replace("\r\n", "\n").replace("\r", "\n")
    assert source.count(old) == 1, (module_name, old)
    changed = source.replace(old, new, 1)
    assert changed != source
    target = tmp_path / (
        f"{module_name.replace('.', '_')}_{len(list(tmp_path.glob('*.py')))}.py"
    )
    target.write_bytes(changed.encode("utf-8"))
    monkeypatch.setattr(module, "__file__", str(target))
    return target


def append_module_source(monkeypatch, tmp_path, module_name, addition):
    """Point one contract module at a temporary source file with appended code."""
    module = import_module(module_name)
    source = Path(module.__file__).resolve().read_bytes().decode("utf-8-sig")
    source = source.replace("\r\n", "\n").replace("\r", "\n")
    target = tmp_path / (
        f"{module_name.replace('.', '_')}_appended_"
        f"{len(list(tmp_path.glob('*.py')))}.py"
    )
    target.write_bytes((source + addition).encode("utf-8"))
    monkeypatch.setattr(module, "__file__", str(target))
    return target


def contract_node_from_source(source, selector):
    return route_fingerprint._find_contract_node(
        ast.parse(source), "fixture", selector
    )


def current_probe_suite():
    return route_fingerprint.current_probe_suite_version()


def live_evidence(provider, model, *, requested=None, **overrides):
    target = requested
    if target is None and (provider, model) in DEFAULT_CANONICALS:
        target = (provider, model)
    data = dict(
        provider=provider,
        model=model,
        evidence_kind="live_verified",
        source="test fixture live identity evidence",
        observed_at=OBSERVED_AT,
        configuration_fingerprint=(
            fingerprint_for(*target) if target is not None
            else "metadata-test-fingerprint"
        ),
        probe_suite_version=current_probe_suite(),
    )
    data.update(overrides)
    return ReportedIdentityEvidence(**data)


def calibration(allowance=64, *, requested=None, **overrides):
    data = dict(
        allowance_tokens=allowance,
        source="test fixture input calibration evidence",
        observed_at=OBSERVED_AT,
        configuration_fingerprint=(
            fingerprint_for(*requested) if requested is not None
            else "metadata-test-fingerprint"
        ),
        probe_suite_version=current_probe_suite(),
    )
    data.update(overrides)
    return InputCalibrationEvidence(**data)


def route_cap(provider, model, *, context_window=131072, max_output_tokens=8192,
              source="test fixture route capability evidence",
              reported_identities=DEFAULT, input_calibration=DEFAULT):
    if reported_identities is DEFAULT:
        reported_identities = (
            live_evidence(provider, model, requested=(provider, model)),
        )
    if input_calibration is DEFAULT:
        input_calibration = calibration(requested=(provider, model))
    return ModelRouteCapabilities(
        provider=provider,
        model=model,
        context_window=context_window,
        max_output_tokens=max_output_tokens,
        source=source,
        reported_identities=reported_identities,
        input_calibration=input_calibration,
    )


def all_route_caps(**overrides):
    return tuple(route_cap(provider, model, **overrides)
                 for provider, model in FIXED_ROUTES)


def make_settings(*, route_capabilities=DEFAULT, canonicals=None, extra_catalog=(),
                  credentials=None, **options):
    values = dict(_env_file=None, **CREDENTIALS)
    if credentials is not None:
        values.update(credentials)
    values.update(options)
    if route_capabilities is DEFAULT:
        route_capabilities = all_route_caps()
    values["model_identity_catalog"] = identity_catalog(canonicals, extra_catalog)
    values["model_route_capabilities"] = route_capabilities
    return Settings(**values)


def test_route_inventory_keys_fallbacks_and_dynamic_flag_are_unchanged():
    settings = Settings(_env_file=None)
    participants = settings.collective_participants
    assert [
        (
            slot.name,
            tuple(
                (route.provider, route.model, route.key_name, route.account_id_key,
                 route.keyless, route.dynamic)
                for route in slot.routes
            ),
        )
        for slot in participants
    ] == [
        (
            "groq_expert",
            (
                ("groq", "openai/gpt-oss-20b", "groq_api_key", None, False, False),
                ("openrouter", "google/gemma-4-31b-it:free",
                 "openrouter_api_key", None, False, False),
            ),
        ),
        (
            "cloudflare_expert",
            (
                ("cloudflare", "@cf/openai/gpt-oss-120b",
                 "cloudflare_api_token", "cloudflare_account_id", False, False),
                ("kilo", "kilo-auto/free", "kilo_api_key", None, True, True),
            ),
        ),
        (
            "zai_expert",
            (
                ("zai", "glm-4.7-flash", "zai_api_key", None, False, False),
                ("openrouter", "google/gemma-4-26b-a4b-it:free",
                 "openrouter_api_key", None, False, False),
            ),
        ),
        (
            "participant_d",
            (
                ("openrouter", "google/gemma-4-31b-it:free",
                 "openrouter_api_key", None, False, False),
                ("groq", "openai/gpt-oss-120b", "groq_api_key", None, False, False),
            ),
        ),
    ]
    assert settings.groq_api_key == ""
    assert settings.openrouter_api_key == ""
    assert settings.cloudflare_api_token == ""
    assert settings.cloudflare_account_id == ""
    assert settings.zai_api_key == ""
    assert settings.kilo_api_key == ""
    assert settings.model_capabilities == ()
    assert settings.model_route_capabilities == ()


def test_kilo_is_dynamic_and_never_contributes_to_readiness():
    settings = make_settings(credentials={"cloudflare_api_token": ""})
    cloudflare_slot = settings.collective_participants[1]
    assert [route.model for route in settings.available_routes(cloudflare_slot)] == [
        "kilo-auto/free"
    ]

    kilo_route = route("kilo", "kilo-auto/free")
    qualification = settings.qualify_route(kilo_route)
    assert not qualification.qualified
    assert qualification.reasons == ("dynamic_route",)

    status = settings.readiness_status()
    assert status.admission_ready is True
    assert status.complete_ready is False
    assert "cloudflare_expert" in status.missing_slots
    assert "cloudflare_expert" not in status.validated_slots
    assert len(status.assignments) == 3
    assert all(assignment.route.provider != "kilo"
               for assignment in status.assignments)


def test_route_capability_validation_and_partial_entries():
    base = dict(provider="groq", model="openai/gpt-oss-20b", source="fixture evidence")
    invalid = [
        dict(base, context_window=0),
        dict(base, context_window=-1),
        dict(base, context_window=True),
        dict(base, max_output_tokens=0),
        dict(base, max_output_tokens=-1),
        dict(base, context_window=100, max_output_tokens=101),
        dict(base, source="   "),
    ]
    for values in invalid:
        with pytest.raises(ValidationError):
            ModelRouteCapabilities(**values)

    partial = ModelRouteCapabilities(**base)
    assert partial.context_window is None
    assert partial.max_output_tokens is None
    assert partial.reported_identities == ()
    assert partial.input_calibration is None


def test_partial_capabilities_are_not_dispatchable():
    partials = tuple(
        ModelRouteCapabilities(
            provider=provider,
            model=model,
            source="test fixture diagnostic partial entry",
        )
        for provider, model in FIXED_ROUTES
    )
    settings = make_settings(route_capabilities=partials)
    result = settings.qualify_route(route(*GROQ_20B))
    assert not result.qualified
    assert "capability_incomplete" in result.reasons
    assert "live_identity_unverified" in result.reasons
    assert "calibration_missing" in result.reasons

    status = settings.readiness_status()
    assert not status.admission_ready
    assert not status.complete_ready
    assert status.validated_slots == ()
    assert status.reason == "insufficient_route_evidence"


@pytest.mark.asyncio
async def test_dynamic_kilo_route_is_not_dispatched():
    settings = make_settings()
    ai = CollectiveFake()
    dispatch = CollectiveAI(settings, ai, asyncio.Semaphore(1))
    with pytest.raises(AIError) as caught:
        await dispatch.generate(
            (route("kilo", "kilo-auto/free"),),
            "generation",
            "system",
            "Q",
            512,
            participant="groq_expert",
        )
    assert caught.value.code == "route_evidence_unavailable"
    assert ai.calls == []


@pytest.mark.asyncio
async def test_partial_capability_route_is_not_dispatched():
    partials = tuple(
        ModelRouteCapabilities(
            provider=provider,
            model=model,
            source="test fixture diagnostic partial entry",
        )
        for provider, model in FIXED_ROUTES
    )
    settings = make_settings(route_capabilities=partials)
    ai = CollectiveFake()
    dispatch = CollectiveAI(settings, ai, asyncio.Semaphore(1))
    with pytest.raises(AIError) as caught:
        await dispatch.generate(
            (route(*GROQ_20B),), "generation", "system", "Q", 512,
            participant="groq_expert",
        )
    assert caught.value.code == "route_evidence_unavailable"
    assert ai.calls == []


def test_duplicate_route_capability_keys_and_reported_aliases_rejected():
    with pytest.raises(ValidationError):
        make_settings(route_capabilities=(
            route_cap(*GROQ_20B),
            route_cap(*GROQ_20B),
        ))
    with pytest.raises(ValidationError):
        route_cap(
            *GROQ_20B,
            reported_identities=(
                live_evidence(*GROQ_20B),
                live_evidence(*GROQ_20B),
            ),
        )


def test_unknown_and_dynamic_route_capability_keys_rejected():
    unknown = ModelRouteCapabilities(
        provider="unknown",
        model="unknown-model",
        context_window=131072,
        max_output_tokens=8192,
        source="test fixture unknown capability",
    )
    with pytest.raises(ValidationError, match="unknown route"):
        make_settings(route_capabilities=(unknown,))

    kilo = route_cap("kilo", "kilo-auto/free")
    with pytest.raises(ValidationError, match="dynamic route"):
        make_settings(route_capabilities=(kilo,))

    canonical_as_route = ModelRouteCapabilities(
        provider=DEFAULT_CANONICALS[GROQ_20B],
        model="canonical-model",
        context_window=131072,
        max_output_tokens=8192,
        source="test fixture canonical key not allowed",
    )
    with pytest.raises(ValidationError, match="unknown route"):
        make_settings(route_capabilities=(canonical_as_route,))


def test_non_empty_legacy_model_capabilities_is_rejected():
    legacy = ModelCapabilities(
        canonical_model_id="legacy/fixture",
        context_window=131072,
        max_output_tokens=8192,
        source="test fixture legacy capability",
    )
    assert Settings(_env_file=None, model_capabilities=()).model_capabilities == ()
    with pytest.raises(ValidationError, match="MODEL_ROUTE_CAPABILITIES"):
        Settings(_env_file=None, model_capabilities=(legacy,))


def test_missing_input_calibration_blocks_readiness_and_has_no_zero_default():
    with pytest.raises(ValidationError):
        InputCalibrationEvidence(
            source="test fixture calibration evidence",
            observed_at=OBSERVED_AT,
            configuration_fingerprint="test-config-fingerprint",
            probe_suite_version="test-probe-suite-v1",
        )
    with pytest.raises(ValidationError):
        calibration(allowance=-1)
    with pytest.raises(ValidationError):
        calibration(allowance=True)
    assert calibration(allowance=0).allowance_tokens == 0

    caps = all_route_caps(input_calibration=None)
    settings = make_settings(route_capabilities=caps)
    for provider, model in FIXED_ROUTES:
        qualification = settings.qualify_route(route(provider, model))
        assert not qualification.qualified
        assert "calibration_missing" in qualification.reasons
    status = settings.readiness_status()
    assert not status.admission_ready
    assert not status.complete_ready
    assert status.validated_slots == ()
    assert status.reason == "insufficient_route_evidence"


@pytest.mark.parametrize("kind", ["documented", "historical_local_observation"])
def test_documented_or_historical_evidence_alone_does_not_qualify(kind):
    caps = []
    for provider, model in FIXED_ROUTES:
        data = dict(
            provider=provider,
            model=model,
            evidence_kind=kind,
            source="test fixture non-live identity evidence",
        )
        if kind == "historical_local_observation":
            data["observed_at"] = OBSERVED_AT
        caps.append(route_cap(
            provider,
            model,
            reported_identities=(ReportedIdentityEvidence(**data),),
        ))
    settings = make_settings(route_capabilities=tuple(caps))
    qualification = settings.qualify_route(route(*GROQ_20B))
    assert not qualification.qualified
    assert "live_identity_unverified" in qualification.reasons
    stored = settings.route_capability_for(*GROQ_20B).reported_identities[0]
    assert stored.evidence_kind == kind
    status = settings.readiness_status()
    assert status.admission_ready is False
    assert status.reason == "insufficient_route_evidence"


def test_live_verified_alias_matching_canonical_id_qualifies():
    alias = ("groq", "gpt-oss-20b-reported-alias")
    extra = ModelIdentityEntry(
        provider=alias[0],
        model=alias[1],
        canonical_id=DEFAULT_CANONICALS[GROQ_20B],
        source="test fixture reported alias evidence",
    )
    caps = tuple(
        route_cap(provider, model,
                  reported_identities=(
                      live_evidence(*alias, requested=GROQ_20B),
                  ))
        if (provider, model) == GROQ_20B
        else route_cap(provider, model)
        for provider, model in FIXED_ROUTES
    )
    settings = make_settings(route_capabilities=caps, extra_catalog=(extra,))
    qualification = settings.qualify_route(route(*GROQ_20B))
    assert qualification.qualified
    assert qualification.canonical_id == DEFAULT_CANONICALS[GROQ_20B]
    status = settings.readiness_status()
    assert status.admission_ready and status.complete_ready
    assert len(status.assignments) == 4


def test_live_verified_alias_with_mismatched_canonical_id_does_not_qualify():
    alias = ("groq", "gpt-oss-20b-reported-alias")
    canonical = DEFAULT_CANONICALS[GROQ_20B]
    mismatched_extra = ModelIdentityEntry(
        provider=alias[0],
        model=alias[1],
        canonical_id="canonical/different-model",
        source="test fixture mismatched alias evidence",
    )
    mismatched_caps = tuple(
        route_cap(provider, model,
                  reported_identities=(
                      live_evidence(*alias, requested=GROQ_20B),
                  ))
        if (provider, model) == GROQ_20B
        else route_cap(provider, model)
        for provider, model in FIXED_ROUTES
    )
    with pytest.raises(ValidationError, match="same canonical_id"):
        make_settings(route_capabilities=mismatched_caps,
                      extra_catalog=(mismatched_extra,))

    matching_extra = mismatched_extra.model_copy(update={"canonical_id": canonical})
    settings = make_settings(route_capabilities=mismatched_caps,
                             extra_catalog=(matching_extra,))
    assert settings.qualify_route(route(*GROQ_20B)).qualified

    # Defensive runtime check: qualification never trusts a stale alias match.
    stale_catalog = tuple(
        mismatched_extra
        if (entry.provider, entry.model) == alias
        else entry
        for entry in settings.model_identity_catalog
    )
    settings.model_identity_catalog = stale_catalog
    qualification = settings.qualify_route(route(*GROQ_20B))
    assert not qualification.qualified
    assert "live_identity_unverified" in qualification.reasons


def test_reported_identity_and_calibration_metadata_validation():
    with pytest.raises(ValidationError):
        ReportedIdentityEvidence(
            provider="p", model="m", evidence_kind="documented", source="   ")
    assert ReportedIdentityEvidence(
        provider="p", model="m", evidence_kind="documented", source="docs").source == "docs"

    with pytest.raises(ValidationError):
        ReportedIdentityEvidence(
            provider="p", model="m",
            evidence_kind="historical_local_observation", source="log")
    assert ReportedIdentityEvidence(
        provider="p", model="m",
        evidence_kind="historical_local_observation", source="log",
        observed_at=OBSERVED_AT).observed_at == OBSERVED_AT

    for missing in ("observed_at", "configuration_fingerprint", "probe_suite_version"):
        data = dict(
            provider="p",
            model="m",
            evidence_kind="live_verified",
            source="probe log",
            observed_at=OBSERVED_AT,
            configuration_fingerprint="fingerprint",
            probe_suite_version="suite-v1",
        )
        data[missing] = None
        with pytest.raises(ValidationError):
            ReportedIdentityEvidence(**data)
    for blank in ("source", "configuration_fingerprint", "probe_suite_version"):
        data = dict(
            provider="p",
            model="m",
            evidence_kind="live_verified",
            source="probe log",
            observed_at=OBSERVED_AT,
            configuration_fingerprint="fingerprint",
            probe_suite_version="suite-v1",
        )
        data[blank] = "   "
        with pytest.raises(ValidationError):
            ReportedIdentityEvidence(**data)

    valid = live_evidence("p", "m", observed_at="2026-01-01T00:00:00Z")
    assert valid.observed_at == OBSERVED_AT
    for missing in ("source", "observed_at", "configuration_fingerprint",
                    "probe_suite_version", "allowance_tokens"):
        data = dict(
            allowance_tokens=0,
            source="calibration log",
            observed_at=OBSERVED_AT,
            configuration_fingerprint="fingerprint",
            probe_suite_version="suite-v1",
        )
        del data[missing]
        with pytest.raises(ValidationError):
            InputCalibrationEvidence(**data)


def test_live_alias_must_resolve_in_catalog():
    unresolved = route_cap(
        *GROQ_20B,
        reported_identities=(
            live_evidence("groq", "unlisted-alias", requested=GROQ_20B),
        ),
    )
    caps = tuple(
        unresolved if (provider, model) == GROQ_20B
        else route_cap(provider, model)
        for provider, model in FIXED_ROUTES
    )
    with pytest.raises(ValidationError, match="must resolve"):
        make_settings(route_capabilities=caps)


def test_max_output_below_4096_prevents_admission_and_4096_qualifies():
    settings = make_settings()
    assert settings.maximum_stage_output_tokens == 4096

    too_small = make_settings(route_capabilities=all_route_caps(max_output_tokens=4095))
    qualification = too_small.qualify_route(route(*GROQ_20B))
    assert not qualification.qualified
    assert "output_capacity_insufficient" in qualification.reasons
    status = too_small.readiness_status()
    assert not status.admission_ready
    assert not status.complete_ready
    assert status.reason == "insufficient_route_evidence"

    sufficient = make_settings(route_capabilities=all_route_caps(max_output_tokens=4096))
    assert sufficient.qualify_route(route(*GROQ_20B)).qualified
    status = sufficient.readiness_status()
    assert status.admission_ready and status.complete_ready


def test_groq_and_cloudflare_require_separate_route_capability_entries():
    shared = "canonical/shared-gpt-oss-120b"
    canonicals = {
        CLOUDFLARE_120B: shared,
        GROQ_120B: shared,
    }
    caps = tuple(
        route_cap(provider, model)
        for provider, model in FIXED_ROUTES
        if (provider, model) != CLOUDFLARE_120B
    )
    settings = make_settings(route_capabilities=caps, canonicals=canonicals)
    assert settings.route_capability_for(*GROQ_120B) is not None
    assert settings.route_capability_for(*CLOUDFLARE_120B) is None
    qualification = settings.qualify_route(route(*CLOUDFLARE_120B))
    assert not qualification.qualified
    assert "capability_missing" in qualification.reasons
    status = settings.readiness_status()
    assert "cloudflare_expert" in status.missing_slots
    assert all(assignment.slot != "cloudflare_expert"
               for assignment in status.assignments)


def test_shared_groq_cloudflare_canonical_cannot_fill_two_active_slots():
    shared = "canonical/shared-gpt-oss-120b"
    canonicals = {
        CLOUDFLARE_120B: shared,
        GROQ_120B: shared,
        GEMMA_31B: shared,
    }
    settings = make_settings(canonicals=canonicals)
    assert settings.route_capability_for(*GROQ_120B) is not None
    assert settings.route_capability_for(*CLOUDFLARE_120B) is not None
    assert (settings.confirmed_canonical_id(*GROQ_120B)
            == settings.confirmed_canonical_id(*CLOUDFLARE_120B) == shared)

    status = settings.readiness_status()
    assert status.admission_ready is True
    assert status.complete_ready is False
    assert len(status.validated_slots) == 4
    assert status.missing_slots == ()
    canonical_ids = [assignment.canonical_id for assignment in status.assignments]
    assert len(canonical_ids) == len(set(canonical_ids)) == 3
    assert shared in canonical_ids
    shared_assignment = next(a for a in status.assignments
                             if a.canonical_id == shared)
    assert shared_assignment.slot == "cloudflare_expert"
    assert "participant_d" not in {assignment.slot for assignment in status.assignments}


def test_three_distinct_qualified_slots_are_incomplete_three_of_four():
    caps = tuple(
        route_cap(provider, model)
        for provider, model in FIXED_ROUTES
        if (provider, model) != CLOUDFLARE_120B
    )
    settings = make_settings(route_capabilities=caps)
    status = settings.readiness_status()
    assert status.admission_ready is True
    assert status.complete_ready is False
    assert status.validated_slots == ("groq_expert", "zai_expert", "participant_d")
    assert status.missing_slots == ("cloudflare_expert",)
    assert tuple(assignment.slot for assignment in status.assignments) == (
        "groq_expert", "zai_expert", "participant_d")
    assert len({assignment.canonical_id for assignment in status.assignments}) == 3
    assert settings.readiness() == (True, None)


def test_four_distinct_qualified_slots_are_complete_ready():
    settings = make_settings()
    status = settings.readiness_status()
    assert status.admission_ready is True
    assert status.complete_ready is True
    assert len(status.validated_slots) == 4
    assert status.missing_slots == ()
    assert len(status.assignments) == 4
    assert len({assignment.canonical_id for assignment in status.assignments}) == 4
    assert settings.readiness() == (True, None)


def test_two_qualified_slots_are_rejected_with_distinct_failure_reasons():
    caps = tuple(
        route_cap(provider, model)
        for provider, model in (GROQ_20B, CLOUDFLARE_120B)
    )
    evidence_missing = make_settings(route_capabilities=caps)
    status = evidence_missing.readiness_status()
    assert not status.admission_ready
    assert not status.complete_ready
    assert status.validated_slots == ("groq_expert", "cloudflare_expert")
    assert status.missing_slots == ("zai_expert", "participant_d")
    assert len(status.assignments) == 2
    assert status.reason == "insufficient_route_evidence"
    assert evidence_missing.readiness() == (False, "insufficient_route_evidence")

    credentials = {key: "" for key in CREDENTIALS}
    credentials.update(
        cloudflare_api_token="test",
        cloudflare_account_id="test",
        zai_api_key="test",
    )
    credentials_missing = make_settings(credentials=credentials)
    status = credentials_missing.readiness_status()
    assert not status.admission_ready
    assert status.reason == "insufficient_provider_keys"
    assert credentials_missing.readiness() == (False, "insufficient_provider_keys")
    assert status.reason != evidence_missing.readiness_status().reason


def test_multiple_candidate_canonical_ids_match_deterministically():
    canonicals = {
        GROQ_20B: "canonical/A",
        GEMMA_31B: "canonical/B",
        CLOUDFLARE_120B: "canonical/A",
        ZAI_FLASH: "canonical/C",
        GEMMA_26B: "canonical/C2",
        GROQ_120B: "canonical/D",
    }
    settings = make_settings(canonicals=canonicals)
    first = settings.readiness_status()
    second = settings.readiness_status()
    third = settings.evaluate_readiness()
    assert first == second == third
    assert first.admission_ready is True
    assert first.complete_ready is True
    assert first.selected_assignments == first.assignments
    assignments = {assignment.slot: assignment for assignment in first.assignments}
    assert assignments["groq_expert"].canonical_id == "canonical/B"
    assert (assignments["groq_expert"].route.provider,
            assignments["groq_expert"].route.model) == GEMMA_31B
    assert assignments["cloudflare_expert"].canonical_id == "canonical/A"
    assert assignments["zai_expert"].canonical_id == "canonical/C"
    assert assignments["participant_d"].canonical_id == "canonical/D"
    assert len({assignment.canonical_id for assignment in first.assignments}) == 4


def test_no_distinct_assignment_due_to_canonical_collision_is_rejected():
    settings = make_settings(canonicals={
        provider_model: "canonical/shared-all" for provider_model in FIXED_ROUTES
    })
    status = settings.readiness_status()
    assert not status.admission_ready
    assert not status.complete_ready
    assert len(status.validated_slots) == 4
    assert status.missing_slots == ()
    assert len(status.assignments) == 1
    assert status.reason == "canonical_identity_collision"
    assert settings.readiness() == (False, "canonical_identity_collision")


def test_authoritative_fingerprint_inputs_and_invalidation(monkeypatch):
    current = fingerprint_for(*GROQ_20B)
    assert current == fingerprint_for(*GROQ_20B)
    assert len(current) == 64
    assert set(current) <= set("0123456789abcdef")
    assert fingerprint_for(*GEMMA_31B) != current
    assert fingerprint_for(*GROQ_120B) != current

    base_route = route(*GROQ_20B)
    settings = Settings(_env_file=None)
    assert settings.configuration_fingerprint_for(
        replace(base_route, key_name="other_api_key")
    ) != current
    assert settings.configuration_fingerprint_for(
        replace(base_route, keyless=True)
    ) != current
    assert settings.configuration_fingerprint_for(
        replace(base_route, dynamic=True)
    ) != current

    changed_constants = (
        ("FINGERPRINT_SCHEMA_VERSION", "test-schema.v2"),
        ("PROVIDER_ADAPTER_CONTRACT_VERSION", "test-adapter.v2"),
        ("PROVIDER_ADAPTER_IDENTITIES", {
            **route_fingerprint.PROVIDER_ADAPTER_IDENTITIES,
            "groq": "freelm.providers.openrouter:OpenRouter",
        }),
        ("FREELM_REQUEST_FORMAT_VERSION", "test-request-format.v2"),
        ("REQUEST_MESSAGE_ROLES", ("user", "system")),
        ("REQUEST_TEMPERATURE", 0.3),
        ("PROMPT_FORMAT_CONTRACT_VERSION", "test-prompt-contract.v2"),
        ("QUALIFICATION_PROBE_SUITE_VERSION", "test-probe-suite.v2"),
    )
    for name, value in changed_constants:
        with monkeypatch.context() as patch:
            patch.setattr(route_fingerprint, name, value)
            assert fingerprint_for(*GROQ_20B) != current
    with monkeypatch.context() as patch:
        patch.setattr(route_fingerprint, "_freelm_version", lambda: "999.0.0")
        assert fingerprint_for(*GROQ_20B) != current


def test_missing_route_parameters_argument_fails_closed():
    with pytest.raises(TypeError):
        route_fingerprint.derive_configuration_fingerprint(
            *GROQ_20B,
        )


@pytest.mark.parametrize("route_parameters", [
    None,
    [],
    "not-a-mapping",
    17,
    object(),
    {"key_name": object()},
    {"key_name": {1: "non-string-key"}},
    {"key_name": float("nan")},
    {"key_name": float("inf")},
    {"key_name": ("tuple-is-not-json",)},
    {"key_name": {"nested": object()}},
    {" ": "blank-key"},
    {"key_name": {" ": "blank-nested-key"}},
])
def test_route_parameters_require_supported_explicit_json_values(route_parameters):
    with pytest.raises(route_fingerprint.FingerprintUnavailable):
        route_fingerprint.derive_configuration_fingerprint(
            *GROQ_20B,
            route_parameters=route_parameters,
        )


@pytest.mark.parametrize("identities", [
    None,
    [],
    {},
    {"groq": ""},
    {"groq": "   "},
    {"groq": None},
    {"groq": 7},
    {"groq": "missing.module:Groq"},
    {"groq": "freelm.providers.groq:MissingClass"},
    {"groq": "freelm.providers.groq:Groq", "openrouter": ""},
    {"groq": "freelm.providers.groq:Groq", " ": "freelm.providers.groq:Groq"},
])
def test_invalid_provider_adapter_identities_fail_closed(monkeypatch, identities):
    monkeypatch.setattr(route_fingerprint, "PROVIDER_ADAPTER_IDENTITIES", identities)
    with pytest.raises(route_fingerprint.FingerprintUnavailable):
        fingerprint_for(*GROQ_20B)


CONTRACT_APPLICATION_SOURCE_VARIANTS = (
    (
        "generation-template",
        "app.orchestrator",
        "Ты эксперт: дай самостоятельный",
        "Ты эксперт: дай независимый",
    ),
    (
        "generation-renderer",
        "app.orchestrator",
        "максимум {generation_output_tokens}",
        "не более {generation_output_tokens}",
    ),
    (
        "review-call-wiring",
        "app.orchestrator",
        "review_system(), prompt",
        "synthesis_system(), prompt",
    ),
    (
        "synthesis-call-wiring",
        "app.orchestrator",
        "synthesis_system(), prompt, self.s.synthesis_output_tokens",
        "review_system(), prompt, self.s.synthesis_output_tokens",
    ),
    (
        "synthesis-renderer",
        "app.orchestrator",
        "json.dumps(dict(question=question, answers=answers,",
        "json.dumps(dict(question=question, answers=list(answers),",
    ),
    (
        "review-template",
        "app.peer_review",
        "Проверь каждый анонимный ответ независимо.",
        "Проверь каждый анонимный ответ отдельно.",
    ),
    (
        "review-parser",
        "app.peer_review",
        "valid.append(Review.model_validate_json(json.dumps(data)))",
        "valid.append(Review.model_validate(data))",
    ),
    (
        "review-schema",
        "app.reviews",
        "rationale: NonBlank = Field(max_length=2000)",
        "rationale: NonBlank = Field(max_length=4000)",
    ),
    (
        "review-validators",
        "app.reviews",
        'model_config = ConfigDict(frozen=True, extra="forbid", strict=True)',
        'model_config = ConfigDict(frozen=True, extra="allow", strict=True)',
    ),
    (
        "request-message-builder",
        "app.ai",
        "roles = route_fingerprint.request_message_roles()",
        "roles = list(route_fingerprint.request_message_roles())",
    ),
    (
        "request-parameter-builder",
        "app.ai",
        '"temperature": route_fingerprint.request_temperature(),',
        '"temperature": 0.9,',
    ),
    (
        "transport-generate",
        "app.ai",
        '"No configured provider routes",',
        '"No configured provider routes available",',
    ),
    (
        "transport-adapter",
        "app.ai",
        'strategy="priority",',
        'strategy="quota_aware",',
    ),
    (
        "imported-role-constant",
        "app.fingerprint",
        'REQUEST_MESSAGE_ROLES = ("system", "user")',
        'REQUEST_MESSAGE_ROLES = ("user", "system")',
    ),
    (
        "imported-temperature-constant",
        "app.fingerprint",
        "REQUEST_TEMPERATURE = 0.2",
        "REQUEST_TEMPERATURE = 0.3",
    ),
    (
        "config-nonblank",
        "app.config",
        "min_length=1",
        "min_length=2",
    ),
    (
        "config-identity-schema",
        "app.config",
        "canonical_id: NonBlank\n    source: NonBlank",
        "canonical_id: NonBlank\n    source: str",
    ),
    (
        "config-slot-validation",
        "app.config",
        "if not isinstance(self.name, str) or not self.name.strip():",
        "if not isinstance(self.name, str) or not self.name:",
    ),
    (
        "config-reported-identity-validation",
        "app.config",
        'if self.evidence_kind == "historical_local_observation" and self.observed_at is None:',
        'if self.evidence_kind != "historical_local_observation" and self.observed_at is None:',
    ),
    (
        "config-timestamp-parser",
        "app.config",
        'return datetime.fromisoformat(text.replace("Z", "+00:00"))',
        "return datetime.fromisoformat(text)",
    ),
    (
        "config-input-calibration-validation",
        "app.config",
        "return _parse_timestamp(value)",
        "return value",
    ),
    (
        "config-route-capability-validation",
        "app.config",
        "if len(aliases) != len(set(aliases)):",
        "if len(aliases) == len(set(aliases)):",
    ),
    (
        "probe-system-prompt",
        "app.qualification.probe_suite",
        '"You are a deterministic synthetic diagnostic endpoint. "',
        '"You are a changed synthetic diagnostic endpoint. "',
    ),
    (
        "probe-output-cap",
        "app.qualification.probe_suite",
        "OUTPUT_CAP_TOKENS = 32",
        "OUTPUT_CAP_TOKENS = 64",
    ),
    (
        "probe-prompt-text",
        "app.qualification.probe_suite",
        'prompt="Reply with the single word READY."',
        'prompt="Reply with the single word READY!"',
    ),
    (
        "probe-case-description",
        "app.qualification.probe_suite",
        'description="Minimal deterministic chat-completion probe."',
        'description="Changed minimal chat-completion probe."',
    ),
    (
        "probe-case-id-set",
        "app.qualification.probe_suite",
        'case_id="larger_text",',
        'case_id="larger_text_v2",',
    ),
    (
        "probe-case-parameters",
        "app.qualification.probe_suite",
        '_synthetic_block(160, "large")',
        '_synthetic_block(161, "large")',
    ),
    (
        "qualification-probe-source-label",
        "app.qualification.probe_suite",
        '"Stage 6.8 local UTF-8 byte estimate; route calibration allowance excluded"',
        '"Stage 6.8 changed local estimate source"',
    ),
    (
        "qualification-runner-identity-mapping",
        "app.qualification.runner",
        "    elif raw_identity_source in (\n        IDENTITY_SOURCE_PROVIDER_RESPONSE,",
        "    elif False and raw_identity_source in (\n        IDENTITY_SOURCE_PROVIDER_RESPONSE,",
    ),
    (
        "qualification-models-validation",
        "app.qualification.models",
        'raise ValueError(\n                    "verified identity requires fixed configured catalog provenance"\n                )',
        'raise ValueError(\n                    "changed verified identity provenance validation"\n                )',
    ),
    (
        "budget-error-slice",
        "app.budget",
        "class BudgetError(ValueError):\n    pass",
        "class BudgetError(ValueError):\n    ...",
    ),
    (
        "budget-input-estimate-slice",
        "app.budget",
        "approximate: bool = True",
        "approximate: bool = False",
    ),
    (
        "budget-integer-slice",
        "app.budget",
        "if type(value) is not int or value < minimum:",
        "if type(value) is not int or value <= minimum:",
    ),
    (
        "budget-evidence-slice",
        "app.budget",
        "if not isinstance(value, str) or not value.strip():",
        "if isinstance(value, str) and not value.strip():",
    ),
    (
        "budget-estimate-input-slice",
        "app.budget",
        "if tokenizer is None:",
        "if tokenizer is not None:",
    ),
    (
        "config-model-route-slice",
        "app.config",
        "dynamic: bool = False",
        "dynamic: bool = True",
    ),
    (
        "config-catalog-identity-slice",
        "app.config",
        "if len(matches) != 1:\n            return None",
        "if len(matches) != 1:\n            return matches[0] if matches else None",
    ),
    (
        "config-collective-participants-slice",
        "app.config",
        'return tuple(self.experts) + (ModelSlot("participant_d", self.judge.routes),)',
        'return tuple(self.experts) + (ModelSlot("participant_e", self.judge.routes),)',
    ),
    (
        "config-confirmed-canonical-id-slice",
        "app.config",
        "return entry.canonical_id if entry is not None else None",
        "return None",
    ),
    (
        "config-configuration-fingerprint-for-slice",
        "app.config",
        '"dynamic": route.dynamic,',
        '"dynamic": not route.dynamic,',
    ),
    (
        "config-experts-slice",
        "app.config",
        'ModelRoute("groq", "openai/gpt-oss-20b", "groq_api_key")',
        'ModelRoute("groq", "openai/gpt-oss-20b", "other_api_key")',
    ),
    (
        "config-judge-slice",
        "app.config",
        '                    "groq",\n                    "openai/gpt-oss-120b",\n                    "groq_api_key",',
        '                    "groq",\n                    "openai/gpt-oss-120b-changed",\n                    "groq_api_key",',
    ),
    (
        "config-route-capability-for-slice",
        "app.config",
        "for capability in self.model_route_capabilities:",
        "for capability in reversed(self.model_route_capabilities):",
    ),
)

FREELM_SOURCE_VARIANTS = (
    (
        "sampling-fields",
        "freelm._types",
        '"temperature", "max_tokens"',
        '"temperature", "max_completion_tokens"',
    ),
    (
        "chat-request-payload",
        "freelm._types",
        "body[k] = v",
        "body[k] = v + 0",
    ),
    (
        "message-normalizer",
        "freelm._types",
        'return {"role": "user", "content": m}',
        'return {"role": "assistant", "content": m}',
    ),
    (
        "async-ensure-client",
        "freelm.client",
        'self._client = httpx.AsyncClient(timeout=_timeout(self.timeout), '
        'headers={"User-Agent": _DEFAULT_UA})',
        'self._client = httpx.AsyncClient(timeout=self.timeout, '
        'headers={"User-Agent": _DEFAULT_UA})',
    ),
    (
        "provider-base-helper",
        "freelm.providers.base",
        "return str(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v",
        "return str(v) if isinstance(v, (int, float)) else v",
    ),
    (
        "provider-base-adapt-payload",
        "freelm.providers.base",
        "return body",
        "return dict(body)",
    ),
    (
        "selected-adapter-method",
        "freelm.providers.groq",
        'return "model"',
        'return "key"',
    ),
    (
        "freelm-loader",
        "freelm",
        "from .providers import (",
        "from .providers import (  # changed loader",
    ),
    (
        "providers-loader",
        "freelm.providers",
        "from .groq import Groq",
        "from .groq import Groq as _Groq",
    ),
    (
        "engine-candidate-selection",
        "freelm._engine",
        "if c.provider.name in skip:",
        "if c.provider.name not in skip:",
    ),
    (
        "discovery-model-application",
        "freelm.discovery",
        "return _apply(provider, raw)",
        "return not _apply(provider, raw)",
    ),
    (
        "state-persisted-reset",
        "freelm._state",
        "if rr > wall:",
        "if rr >= wall:",
    ),
    (
        "version-source",
        "freelm._version",
        '__version__ = "0.5.2"',
        '__version__ = "0.5.3"',
    ),
    (
        "error-classification",
        "freelm.errors",
        "if status == 429:",
        "if status == 428:",
    ),
    (
        "strategy-candidate-selection",
        "freelm.strategy",
        "owners = {a: {id(p) for p in provs if p.knows_model(a)} for a in aliases if not is_virtual(a)}",
        "owners = {a: {id(p) for p in provs if p.knows_model(a)} for a in aliases if is_virtual(a)}",
    ),
    (
        "backoff-delay",
        "freelm._backoff",
        "return random.uniform(0.0, raw)",
        "return random.uniform(0.0, raw / 2.0)",
    ),
    (
        "rate-limit-refill",
        "freelm._ratelimit",
        "self.tokens = min(self.capacity, self.tokens + dt * (self.rate_per_min / 60.0))",
        "self.tokens = min(self.capacity, self.tokens + dt * (self.rate_per_min / 120.0))",
    ),
    (
        "circuit-breaker-cooldown",
        "freelm._breaker",
        "if now - self.opened_at >= self.cooldown:",
        "if now - self.opened_at > self.cooldown:",
    ),
    (
        "discovery-cache-ttl",
        "freelm._cache",
        "DEFAULT_TTL = 3600.0",
        "DEFAULT_TTL = 1800.0",
    ),
    (
        "virtual-model-resolution",
        "freelm.registry",
        'return alias.strip().lower().partition(":")[0] in _VIRTUAL',
        'return alias.strip().lower().partition(":")[0] not in _VIRTUAL',
    ),
    (
        "key-model-readiness",
        "freelm._keys",
        "return self.model_wait(model, now) == 0.0",
        "return self.model_wait(model, now) < 0.0",
    ),
)


@pytest.mark.parametrize("case,module_name,old,new", CONTRACT_APPLICATION_SOURCE_VARIANTS)
def test_contract_digest_tracks_application_source_changes(
    monkeypatch, tmp_path, case, module_name, old, new
):
    current = fingerprint_for(*GROQ_20B)
    with monkeypatch.context() as patch:
        patch_module_source(patch, tmp_path, module_name, old, new)
        assert fingerprint_for(*GROQ_20B) != current


@pytest.mark.parametrize("case,module_name,old,new", FREELM_SOURCE_VARIANTS)
def test_contract_digest_tracks_installed_freelm_source_changes(
    monkeypatch, tmp_path, case, module_name, old, new
):
    current = fingerprint_for(*GROQ_20B)
    with monkeypatch.context() as patch:
        patch_module_source(patch, tmp_path, module_name, old, new)
        assert fingerprint_for(*GROQ_20B) != current


def test_contract_digest_is_route_specific_for_selected_adapter(monkeypatch, tmp_path):
    groq_before = fingerprint_for(*GROQ_20B)
    openrouter_before = fingerprint_for(*GEMMA_31B)

    with monkeypatch.context() as patch:
        patch_module_source(
            patch, tmp_path, "freelm.providers.groq",
            'return "model"', 'return "key"',
        )
        assert fingerprint_for(*GROQ_20B) != groq_before
        assert fingerprint_for(*GEMMA_31B) == openrouter_before

    with monkeypatch.context() as patch:
        patch_module_source(
            patch, tmp_path, "freelm.providers.openrouter",
            'if "rate-limited upstream" in b:',
            'if "rate limited upstream" in b:',
        )
        assert fingerprint_for(*GEMMA_31B) != openrouter_before
        assert fingerprint_for(*GROQ_20B) == groq_before


def test_contract_digest_ignores_unrelated_orchestrator_source(monkeypatch, tmp_path):
    current = fingerprint_for(*GROQ_20B)
    with monkeypatch.context() as patch:
        patch_module_source(
            patch, tmp_path, "app.orchestrator",
            "    async def _finish(self, sid, status, code, msg, start):",
            "    async def _finish(self, sid, status, code, msg, start):  # unrelated",
        )
        assert fingerprint_for(*GROQ_20B) == current


def test_contract_digest_entries_are_exact_narrow_module_dependencies():
    adapter_class = route_fingerprint._resolve_reference(
        route_fingerprint.PROVIDER_ADAPTER_IDENTITIES["groq"],
        "provider adapter implementation",
    )
    entries = route_fingerprint._contract_dependency_entries(adapter_class)
    modules = {
        entry["module"] for entry in entries if entry["selector"] is None
    }
    assert modules == {
        "app.fingerprint",
        "app.ai",
        "app.peer_review",
        "app.qualification.models",
        "app.qualification.probe_suite",
        "app.qualification.runner",
        "app.reviews",
        "freelm",
        "freelm._backoff",
        "freelm._breaker",
        "freelm._cache",
        "freelm._engine",
        "freelm._keys",
        "freelm._ratelimit",
        "freelm._state",
        "freelm._types",
        "freelm._version",
        "freelm.client",
        "freelm.discovery",
        "freelm.errors",
        "freelm.providers",
        "freelm.providers.base",
        "freelm.providers.groq",
        "freelm.registry",
        "freelm.strategy",
    }
    selectors = {
        (entry["module"], entry["selector"])
        for entry in entries if entry["selector"] is not None
    }
    assert selectors == {
        ("app.budget", "BudgetError"),
        ("app.budget", "InputEstimate"),
        ("app.budget", "estimate_input"),
        ("app.budget", "evidence"),
        ("app.budget", "integer"),
        ("app.config", "InputCalibrationEvidence"),
        ("app.config", "ModelIdentityEntry"),
        ("app.config", "ModelRoute"),
        ("app.config", "ModelRouteCapabilities"),
        ("app.config", "ModelSlot"),
        ("app.config", "NonBlank"),
        ("app.config", "ReportedIdentityEvidence"),
        ("app.config", "Settings._catalog_identity"),
        ("app.config", "Settings.collective_participants"),
        ("app.config", "Settings.confirmed_canonical_id"),
        ("app.config", "Settings.configuration_fingerprint_for"),
        ("app.config", "Settings.experts"),
        ("app.config", "Settings.judge"),
        ("app.config", "Settings.route_capability_for"),
        ("app.config", "_parse_timestamp"),
        ("app.orchestrator", "EXPERT_SYSTEM"),
        ("app.orchestrator", "generation_system"),
        ("app.orchestrator", "Orchestrator._run"),
        ("app.orchestrator", "Orchestrator._synthesis_input"),
    }
    assert all(
        set(entry) == {"module", "selector", "sha256"}
        and len(entry["sha256"]) == 64
        for entry in entries
    )


@pytest.mark.parametrize("case", [
    "missing",
    "no_file_attribute",
    "directory",
    "non_python",
    "invalid_utf8",
])
def test_contract_module_source_failures_fail_closed(
    monkeypatch, tmp_path, case
):
    module = import_module("app.reviews")
    if case == "missing":
        replacement = str(tmp_path / "missing.py")
    elif case == "no_file_attribute":
        replacement = None
    elif case == "directory":
        replacement = str(tmp_path)
    elif case == "non_python":
        target = tmp_path / "source.txt"
        target.write_bytes(b"source")
        replacement = str(target)
    else:
        target = tmp_path / "invalid.py"
        target.write_bytes(b"\xff\xfe\x00")
        replacement = str(target)
    monkeypatch.setattr(module, "__file__", replacement)
    with pytest.raises(route_fingerprint.FingerprintUnavailable):
        fingerprint_for(*GROQ_20B)


def test_contract_module_unreadable_source_fails_closed(monkeypatch):
    target = Path(import_module("app.peer_review").__file__).resolve()
    original = Path.read_bytes

    def deny_unreadable(path):
        if path.resolve() == target:
            raise PermissionError("test unreadable source")
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", deny_unreadable)
    route_fingerprint._clear_contract_source_cache()
    with pytest.raises(route_fingerprint.FingerprintUnavailable):
        fingerprint_for(*GROQ_20B)


def test_contract_selector_missing_fails_closed(monkeypatch, tmp_path):
    with monkeypatch.context() as patch:
        patch_module_source(
            patch, tmp_path, "app.orchestrator",
            "    async def _run(self, sid, start):",
            "    async def _renamed_run(self, sid, start):",
        )
        with pytest.raises(route_fingerprint.FingerprintUnavailable):
            fingerprint_for(*GROQ_20B)


@pytest.mark.parametrize(("source", "selector"), [
    (
        "def target():\n    return 1\n\n\ndef target():\n    return 2\n",
        "target",
    ),
    (
        "class Target:\n    pass\n\n\nclass Target:\n    pass\n",
        "Target",
    ),
    (
        "Target = 1\nTarget = 2\n",
        "Target",
    ),
    (
        "Target: int = 1\nTarget: int = 2\n",
        "Target",
    ),
    (
        "def Target():\n    pass\n\n\nTarget = 1\n",
        "Target",
    ),
])
def test_contract_selector_rejects_duplicate_top_level_definitions(
    source, selector
):
    with pytest.raises(route_fingerprint.FingerprintUnavailable, match="ambiguous"):
        contract_node_from_source(source, selector)


@pytest.mark.parametrize(("source", "selector"), [
    ("first, second = (1, 2)\n", "first"),
    ("[first, second] = [1, 2]\n", "second"),
    ("head, *rest = (1, 2, 3)\n", "rest"),
    (
        "outer, (inner, [nested, *rest]) = (1, (2, [3, 4]))\n",
        "nested",
    ),
    ("value += 1\n", "value"),
])
def test_contract_selector_resolves_recursive_assignment_targets(
    source, selector
):
    node = contract_node_from_source(source, selector)
    assert isinstance(node, (ast.Assign, ast.AugAssign))


@pytest.mark.parametrize(("source", "selector"), [
    (
        "def target():\n    return 1\n\n\n(target, other) = (2, 3)\n",
        "target",
    ),
    (
        "class Target:\n    pass\n\n\n[other, Target] = (2, 3)\n",
        "Target",
    ),
    (
        "class Target:\n    pass\n\n\nhead, *Target = (2, 3, 4)\n",
        "Target",
    ),
    (
        "def target():\n    return 1\n\n\n"
        "outer, (inner, [nested, *target]) = (2, (3, [4, 5]))\n",
        "target",
    ),
    (
        "async def target():\n    return 1\n\n\n"
        "outer, (inner, [nested, *target]) = (2, (3, [4, 5]))\n",
        "target",
    ),
    (
        "def target():\n    return 1\n\n\n(target, target) = (2, 3)\n",
        "target",
    ),
    ("target = 1\ntarget += 1\n", "target"),
])
def test_contract_selector_rejects_recursive_destructuring_bindings(
    source, selector
):
    with pytest.raises(
        route_fingerprint.FingerprintUnavailable,
        match="ambiguous",
    ):
        contract_node_from_source(source, selector)


@pytest.mark.parametrize("assignment", [
    "(Outer, other) = (None, None)",
    "[other, Outer] = (None, None)",
    "head, *Outer = (None,)",
    "outer, (inner, [nested, *Outer]) = (None, (None, [None]))",
])
def test_contract_selector_rejects_parent_shadowed_by_assignment(assignment):
    source = (
        "class Outer:\n"
        "    def target(self):\n"
        "        return 1\n\n\n"
        f"{assignment}\n"
    )
    with pytest.raises(
        route_fingerprint.FingerprintUnavailable,
        match=r"ambiguous.*'Outer'",
    ):
        contract_node_from_source(source, "Outer.target")


def test_contract_selector_rejects_nested_parent_shadowed_by_assignment():
    source = (
        "class Outer:\n"
        "    class Inner:\n"
        "        def target(self):\n"
        "            return 1\n\n"
        "    Inner, sibling = (None, None)\n"
    )
    with pytest.raises(
        route_fingerprint.FingerprintUnavailable,
        match=r"ambiguous.*'Inner'",
    ):
        contract_node_from_source(source, "Outer.Inner.target")


def test_contract_selector_rejects_duplicate_async_definitions():
    source = (
        "async def target():\n"
        "    return 1\n\n\n"
        "async def target():\n"
        "    return 2\n"
    )
    with pytest.raises(
        route_fingerprint.FingerprintUnavailable,
        match=r"ambiguous.*'target'",
    ):
        contract_node_from_source(source, "target")


def test_contract_selector_resolves_nested_class_selector():
    source = (
        "class Outer:\n"
        "    class Middle:\n"
        "        class Inner:\n"
        "            async def target(self):\n"
        "                return 1\n"
    )
    node = contract_node_from_source(source, "Outer.Middle.Inner.target")
    assert isinstance(node, ast.AsyncFunctionDef)


def test_contract_selector_preserves_lexical_scope_for_bindings():
    source = (
        "class Outer:\n"
        "    VALUE = 1\n"
        "    def method(self):\n"
        "        VALUE = 2\n"
        "        return VALUE\n"
    )
    node = contract_node_from_source(source, "Outer.VALUE")
    assert isinstance(node, ast.Assign)


def test_contract_selector_rejects_same_scope_control_flow_shadowing():
    source = (
        "class Outer:\n"
        "    def target(self):\n"
        "        return 1\n\n\n"
        "if condition:\n"
        "    (Outer, other) = (None, None)\n"
    )
    with pytest.raises(
        route_fingerprint.FingerprintUnavailable,
        match=r"ambiguous.*'Outer'",
    ):
        contract_node_from_source(source, "Outer.target")


def test_contract_selector_ignores_nested_scope_shadowing():
    source = (
        "class Outer:\n"
        "    def target(self):\n"
        "        Outer, other = (None, None)\n"
        "        return Outer\n"
    )
    node = contract_node_from_source(source, "Outer.target")
    assert isinstance(node, ast.FunctionDef)


def test_contract_selector_rejects_duplicate_parent_classes():
    source = (
        "class Outer:\n"
        "    def target(self):\n"
        "        return 1\n\n\n"
        "class Outer:\n"
        "    def target(self):\n"
        "        return 2\n"
    )
    with pytest.raises(
        route_fingerprint.FingerprintUnavailable,
        match=r"ambiguous.*'Outer'",
    ):
        contract_node_from_source(source, "Outer.target")


def test_contract_selector_rejects_duplicate_terminal_methods():
    source = (
        "class Outer:\n"
        "    def target(self):\n"
        "        return 1\n\n"
        "    def target(self):\n"
        "        return 2\n"
    )
    with pytest.raises(
        route_fingerprint.FingerprintUnavailable,
        match=r"ambiguous.*'target'",
    ):
        contract_node_from_source(source, "Outer.target")


@pytest.mark.parametrize(("source", "selector"), [
    ("VALUE = 1\n", "OTHER"),
    ("class Outer:\n    pass\n", "Outer.target"),
    ("class Outer:\n    pass\n", "Missing.target"),
])
def test_contract_selector_fixture_missing_definitions_fail_closed(
    source, selector
):
    with pytest.raises(
        route_fingerprint.FingerprintUnavailable,
        match="unavailable",
    ):
        contract_node_from_source(source, selector)


def test_contract_selector_rejects_non_class_parent_structure():
    source = (
        "class Outer:\n"
        "    def target(self):\n"
        "        return 1\n"
    )
    with pytest.raises(
        route_fingerprint.FingerprintUnavailable,
        match="unavailable",
    ):
        contract_node_from_source(source, "Outer.target.child")


@pytest.mark.parametrize("selector", [
    None,
    17,
    b"target",
    ["target"],
    "",
    " ",
    ".",
    "target.",
    ".target",
    "Outer..target",
    " Outer.target",
    "Outer.target ",
    "Outer. target",
    "Outer.target-name",
])
def test_contract_selector_rejects_malformed_values(selector):
    source = (
        "class Outer:\n"
        "    def target(self):\n"
        "        return 1\n"
    )
    with pytest.raises(
        route_fingerprint.FingerprintUnavailable,
        match="invalid",
    ):
        contract_node_from_source(source, selector)


@pytest.mark.parametrize(("source", "selector"), [
    ("def helper():\n    return 1\n", "helper"),
    ("async def helper():\n    return 1\n", "helper"),
    ("class Container:\n    pass\n", "Container"),
    (
        "class Container:\n    def method(self):\n        return 1\n",
        "Container.method",
    ),
    (
        "class Container:\n    async def method(self):\n        return 1\n",
        "Container.method",
    ),
    ("EXPERT_SYSTEM = 'prompt'\n", "EXPERT_SYSTEM"),
    ("EXPERT_SYSTEM: str = 'prompt'\n", "EXPERT_SYSTEM"),
    ("class Container:\n    NESTED = 1\n", "Container.NESTED"),
])
def test_contract_selector_supports_existing_definition_shapes(
    source, selector
):
    assert isinstance(contract_node_from_source(source, selector), ast.AST)


def test_contract_appended_duplicate_definition_fails_fingerprint(
    monkeypatch, tmp_path
):
    with monkeypatch.context() as patch:
        append_module_source(
            patch, tmp_path, "app.config",
            "\n\ndef _parse_timestamp(value):\n    return value\n",
        )
        with pytest.raises(
            route_fingerprint.FingerprintUnavailable,
            match=r"ambiguous.*_parse_timestamp",
        ):
            fingerprint_for(*GROQ_20B)


@pytest.mark.parametrize("addition", [
    "(NonBlank, fixture_other) = (None, None)\n",
    "[fixture_other, NonBlank] = (None, None)\n",
    "fixture_head, *NonBlank = (None,)\n",
    (
        "fixture_outer, (fixture_inner, [fixture_nested, *NonBlank]) = "
        "(None, (None, [None]))\n"
    ),
])
def test_contract_appended_destructuring_shadowing_fails_fingerprint(
    monkeypatch, tmp_path, addition
):
    with monkeypatch.context() as patch:
        append_module_source(
            patch, tmp_path, "app.config", "\n\n" + addition,
        )
        with pytest.raises(
            route_fingerprint.FingerprintUnavailable,
            match=r"ambiguous.*NonBlank",
        ):
            fingerprint_for(*GROQ_20B)


def test_contract_appended_parent_shadowing_fails_fingerprint(
    monkeypatch, tmp_path
):
    with monkeypatch.context() as patch:
        append_module_source(
            patch, tmp_path, "app.orchestrator",
            "\n\n(Orchestrator, fixture_other) = (None, None)\n",
        )
        with pytest.raises(
            route_fingerprint.FingerprintUnavailable,
            match=r"ambiguous.*Orchestrator",
        ):
            fingerprint_for(*GROQ_20B)


def test_contract_duplicate_async_method_fails_fingerprint(
    monkeypatch, tmp_path
):
    with monkeypatch.context() as patch:
        patch_module_source(
            patch,
            tmp_path,
            "app.orchestrator",
            "    async def _run(self, sid, start):\n",
            "    async def _run(self, sid, start):\n"
            "        return None\n\n"
            "    async def _run(self, sid, start):\n",
        )
        with pytest.raises(
            route_fingerprint.FingerprintUnavailable,
            match=r"ambiguous.*_run",
        ):
            fingerprint_for(*GROQ_20B)


def test_contract_missing_timestamp_helper_fails_fingerprint(
    monkeypatch, tmp_path
):
    with monkeypatch.context() as patch:
        patch_module_source(
            patch, tmp_path, "app.config",
            "def _parse_timestamp(value):",
            "def _renamed_parse_timestamp(value):",
        )
        with pytest.raises(
            route_fingerprint.FingerprintUnavailable,
            match="_parse_timestamp",
        ):
            fingerprint_for(*GROQ_20B)


@pytest.mark.parametrize("module_name", [
    "app.reviews",
    "app.orchestrator",
    "freelm._types",
    "freelm.providers.groq",
])
def test_contract_digest_normalizes_line_endings(
    monkeypatch, tmp_path, module_name
):
    current = fingerprint_for(*GROQ_20B)
    module = import_module(module_name)
    raw = Path(module.__file__).resolve().read_bytes().decode("utf-8-sig")
    normalized = raw.replace("\r\n", "\n").replace("\r", "\n")
    lf_path = tmp_path / "lf.py"
    crlf_path = tmp_path / "crlf.py"
    lf_path.write_bytes(normalized.encode("utf-8"))
    crlf_path.write_bytes(normalized.replace("\n", "\r\n").encode("utf-8"))

    with monkeypatch.context() as patch:
        patch.setattr(module, "__file__", str(lf_path))
        assert fingerprint_for(*GROQ_20B) == current
    with monkeypatch.context() as patch:
        patch.setattr(module, "__file__", str(crlf_path))
        assert fingerprint_for(*GROQ_20B) == current


def test_contract_digest_detects_in_place_source_change(monkeypatch, tmp_path):
    module = import_module("app.reviews")
    current = fingerprint_for(*GROQ_20B)
    source = Path(module.__file__).resolve().read_bytes().decode("utf-8-sig")
    target = tmp_path / "reviews_in_place.py"
    target.write_bytes(source.encode("utf-8"))

    with monkeypatch.context() as patch:
        patch.setattr(module, "__file__", str(target))
        assert fingerprint_for(*GROQ_20B) == current
        changed = source.replace("\n", "\n# in-place source change\n", 1)
        assert len(changed.encode("utf-8")) != len(source.encode("utf-8"))
        target.write_bytes(changed.encode("utf-8"))
        assert fingerprint_for(*GROQ_20B) != current


def test_contract_digest_hashes_current_bytes_not_stat_metadata(
    monkeypatch, tmp_path
):
    module = import_module("app.reviews")
    current = fingerprint_for(*GROQ_20B)
    source = Path(module.__file__).resolve().read_bytes().decode("utf-8-sig")
    target = tmp_path / "reviews_same_size.py"
    target.write_bytes(source.encode("utf-8"))
    before = target.stat()

    with monkeypatch.context() as patch:
        patch.setattr(module, "__file__", str(target))
        assert fingerprint_for(*GROQ_20B) == current

        changed = source.replace("Pure rules", "Pvre rules", 1)
        assert changed != source
        assert len(changed.encode("utf-8")) == len(source.encode("utf-8"))
        target.write_bytes(changed.encode("utf-8"))
        os.utime(target, ns=(before.st_atime_ns, before.st_mtime_ns))

        after = target.stat()
        assert after.st_size == before.st_size
        assert after.st_mtime_ns == before.st_mtime_ns
        assert fingerprint_for(*GROQ_20B) != current


def test_contract_digest_rejects_invalid_syntax_in_full_source_module(
    monkeypatch, tmp_path
):
    module = import_module("app.reviews")
    target = tmp_path / "invalid_syntax.py"
    target.write_bytes(b"def broken(:\n")
    monkeypatch.setattr(module, "__file__", str(target))
    with pytest.raises(route_fingerprint.FingerprintUnavailable):
        fingerprint_for(*GROQ_20B)


def test_contract_digest_reads_source_on_every_derivation(
    monkeypatch, tmp_path
):
    module = import_module("app.reviews")
    source = Path(module.__file__).resolve().read_bytes()
    target = tmp_path / "reviews_fresh.py"
    target.write_bytes(source)
    original = Path.read_bytes
    reads = []

    def counting_read_bytes(path):
        if path.resolve() == target.resolve():
            reads.append(path.resolve())
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", counting_read_bytes)
    with monkeypatch.context() as patch:
        patch.setattr(module, "__file__", str(target))
        first = fingerprint_for(*GROQ_20B)
        assert len(reads) == 1
        second = fingerprint_for(*GROQ_20B)
        assert len(reads) == 2
        assert first == second


def test_contract_digest_is_deterministic_across_processes():
    current = fingerprint_for(*GROQ_20B)
    script = (
        "from pydantic_settings.sources import DotEnvSettingsSource;"
        "DotEnvSettingsSource._read_env_files=lambda self:{};"
        "from app.fingerprint import derive_configuration_fingerprint;"
        "print(derive_configuration_fingerprint('groq', 'openai/gpt-oss-20b', "
        "route_parameters={'key_name':'groq_api_key','account_id_key':None,"
        "'keyless':False,'dynamic':False}))"
    )
    env = {
        name: os.environ[name]
        for name in ("PATH", "SYSTEMROOT", "TEMP", "TMP")
        if name in os.environ
    }
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    root = Path(__file__).resolve().parents[1]
    for _ in range(2):
        completed = subprocess.run(
            [sys.executable, "-B", "-c", script],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=60,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr
        assert completed.stdout.strip() == current


def test_contract_digest_ignores_unrelated_docs_and_frontend(monkeypatch):
    current = fingerprint_for(*GROQ_20B)
    root = Path(__file__).resolve().parents[1]
    unrelated = {
        (root / "README.md").resolve(),
        (root / "app" / "static" / "app.js").resolve(),
        (root / "app" / "static" / "index.html").resolve(),
        (root / "app" / "static" / "style.css").resolve(),
    }
    assert all(path.is_file() for path in unrelated)
    original = Path.read_bytes
    read_paths = []

    def changed_read_bytes(path):
        resolved = path.resolve()
        read_paths.append(resolved)
        if resolved in unrelated:
            return b"changed unrelated documentation or frontend content"
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", changed_read_bytes)
    route_fingerprint._clear_contract_source_cache()
    assert fingerprint_for(*GROQ_20B) == current
    assert not (unrelated & set(read_paths))


def test_request_roles_are_exact_shared_validated_values(monkeypatch):
    import app.ai as ai_module

    current = fingerprint_for(*GROQ_20B)
    assert ai_module.request_messages("system prompt", "question") == [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "question"},
    ]
    monkeypatch.setattr(
        route_fingerprint, "REQUEST_MESSAGE_ROLES", ("user", "system")
    )
    assert fingerprint_for(*GROQ_20B) != current
    assert ai_module.request_messages("system prompt", "question") == [
        {"role": "user", "content": "system prompt"},
        {"role": "system", "content": "question"},
    ]


@pytest.mark.parametrize("roles", [
    (" system ", "user"),
    ("system", " user "),
    (" system ", " user "),
    ("", "user"),
    ("system", ""),
    ("   ", "user"),
    (None, "user"),
    ("system", None),
    ("system", "assistant"),
    ("system", "tool"),
    ("system", "SYSTEM"),
    ("system",),
    ("system", "user", "assistant"),
    [],
    "systemuser",
])
def test_invalid_request_roles_fail_closed_without_messages(monkeypatch, roles):
    import app.ai as ai_module

    monkeypatch.setattr(route_fingerprint, "REQUEST_MESSAGE_ROLES", roles)
    with pytest.raises(route_fingerprint.FingerprintUnavailable):
        fingerprint_for(*GROQ_20B)
    with pytest.raises(route_fingerprint.FingerprintUnavailable):
        ai_module.request_messages("system prompt", "question")


def test_fingerprints_exclude_credential_values(monkeypatch):
    secret_a = "SECRET-GROQ-CREDENTIAL-A"
    secret_b = "SECRET-GROQ-CREDENTIAL-B"
    settings_a = make_settings(credentials={"groq_api_key": secret_a})
    settings_b = make_settings(credentials={"groq_api_key": secret_b})
    captured = []
    original = route_fingerprint._canonical_json

    def capture(payload):
        text = original(payload)
        captured.append(text)
        return text

    monkeypatch.setattr(route_fingerprint, "_canonical_json", capture)
    fp_a = settings_a.configuration_fingerprint_for(route(*GROQ_20B))
    fp_b = settings_b.configuration_fingerprint_for(route(*GROQ_20B))
    assert fp_a == fp_b
    assert len(captured) >= 2
    assert all(secret_a not in text and secret_b not in text for text in captured)
    assert secret_a not in fp_a and secret_b not in fp_a


def test_implementation_fingerprint_excludes_runtime_evidence_configuration(
    monkeypatch,
):
    base = make_settings()
    route_fingerprint._clear_contract_source_cache()
    base_fp = base.configuration_fingerprint_for(route(*GROQ_20B))
    secret_identity = "Authorization: Bearer SECRET_RUNTIME_IDENTITY_EVIDENCE"
    secret_capability = "password=SECRET_RUNTIME_CAPABILITY_EVIDENCE"
    changed_identity = tuple(
        entry.model_copy(update={"source": secret_identity})
        for entry in base.model_identity_catalog
    )
    changed_capabilities = tuple(
        entry.model_copy(
            update={"source": secret_capability, "context_window": 1234}
        )
        for entry in base.model_route_capabilities
    )
    changed = base.model_copy(update={
        "model_identity_catalog": changed_identity,
        "model_route_capabilities": changed_capabilities,
    })
    captured = []
    original = route_fingerprint._canonical_json

    def capture(payload):
        text = original(payload)
        captured.append(text)
        return text

    monkeypatch.setattr(route_fingerprint, "_canonical_json", capture)
    changed_fp = changed.configuration_fingerprint_for(route(*GROQ_20B))
    assert changed_fp == base_fp
    assert all(
        secret_identity not in text and secret_capability not in text
        for text in captured
    )


@pytest.mark.parametrize("case", [
    "stale_identity",
    "stale_calibration",
    "mismatched_fingerprints",
    "wrong_identity_suite",
    "wrong_calibration_suite",
    "compatible_but_unsupported_suite",
])
def test_current_fingerprint_and_probe_suite_required(case):
    identity = live_evidence(*GROQ_20B, requested=GROQ_20B)
    calibration_evidence = calibration(requested=GROQ_20B)
    if case == "stale_identity":
        identity = identity.model_copy(
            update={"configuration_fingerprint": "stale-identity-fingerprint"}
        )
        expected = {"live_identity_unverified"}
    elif case == "stale_calibration":
        calibration_evidence = calibration_evidence.model_copy(
            update={"configuration_fingerprint": "stale-calibration-fingerprint"}
        )
        expected = {"calibration_invalid"}
    elif case == "mismatched_fingerprints":
        identity = identity.model_copy(
            update={"configuration_fingerprint": "old-identity-fingerprint"}
        )
        calibration_evidence = calibration_evidence.model_copy(
            update={"configuration_fingerprint": "old-calibration-fingerprint"}
        )
        expected = {"live_identity_unverified", "calibration_invalid"}
    elif case == "wrong_identity_suite":
        identity = identity.model_copy(
            update={"probe_suite_version": "unsupported-probe-suite"}
        )
        expected = {"live_identity_unverified"}
    elif case == "wrong_calibration_suite":
        calibration_evidence = calibration_evidence.model_copy(
            update={"probe_suite_version": "unsupported-probe-suite"}
        )
        expected = {"calibration_invalid"}
    else:
        identity = identity.model_copy(
            update={"probe_suite_version": "unsupported-probe-suite"}
        )
        calibration_evidence = calibration_evidence.model_copy(
            update={"probe_suite_version": "unsupported-probe-suite"}
        )
        expected = {"live_identity_unverified", "calibration_invalid"}

    caps = _single_route_caps(
        GROQ_20B,
        reported_identities=(identity,),
        input_calibration=calibration_evidence,
    )
    settings = make_settings(route_capabilities=caps)
    qualification = settings.qualify_route(route(*GROQ_20B))
    assert not qualification.qualified
    assert expected <= set(qualification.reasons)


def _single_route_caps(provider_model, **overrides):
    return tuple(
        route_cap(provider, model, **overrides)
        if (provider, model) == provider_model
        else route_cap(provider, model)
        for provider, model in FIXED_ROUTES
    )


def test_unavailable_current_fingerprint_fails_closed(monkeypatch):
    settings = make_settings()

    def unavailable():
        raise route_fingerprint.FingerprintUnavailable("fixture metadata missing")

    with monkeypatch.context() as patch:
        patch.setattr(route_fingerprint, "_freelm_version", unavailable)
        qualification = settings.qualify_route(route(*GROQ_20B))
    assert not qualification.qualified
    assert "configuration_fingerprint_unavailable" in qualification.reasons


@pytest.mark.asyncio
@pytest.mark.parametrize("case,expected_reason", [
    ("documented", "live_identity_unverified"),
    ("historical", "live_identity_unverified"),
    ("stale_identity", "live_identity_unverified"),
    ("stale_calibration", "calibration_invalid"),
    ("wrong_suite", "live_identity_unverified"),
    ("undersized_output", "output_capacity_insufficient"),
])
async def test_unqualified_routes_never_call_provider(case, expected_reason):
    cap_kwargs = {}
    if case in ("documented", "historical"):
        data = dict(
            provider=GROQ_20B[0],
            model=GROQ_20B[1],
            evidence_kind=(
                "documented" if case == "documented"
                else "historical_local_observation"
            ),
            source="test fixture non-live identity evidence",
        )
        if case == "historical":
            data["observed_at"] = OBSERVED_AT
        cap_kwargs["reported_identities"] = (ReportedIdentityEvidence(**data),)
    elif case == "stale_identity":
        cap_kwargs["reported_identities"] = (
            live_evidence(*GROQ_20B, requested=GROQ_20B,
                          configuration_fingerprint="stale-identity-fingerprint"),
        )
    elif case == "stale_calibration":
        cap_kwargs["input_calibration"] = calibration(
            requested=GROQ_20B,
            configuration_fingerprint="stale-calibration-fingerprint",
        )
    elif case == "wrong_suite":
        cap_kwargs["reported_identities"] = (
            live_evidence(*GROQ_20B, requested=GROQ_20B,
                          probe_suite_version="unsupported-probe-suite"),
        )
    else:
        cap_kwargs["max_output_tokens"] = 4095

    grouped = {GEMMA_31B: DEFAULT_CANONICALS[GROQ_20B]}
    settings = make_settings(
        route_capabilities=_single_route_caps(GROQ_20B, **cap_kwargs),
        canonicals=grouped,
    )
    qualification = settings.qualify_route(route(*GROQ_20B))
    assert not qualification.qualified
    assert expected_reason in qualification.reasons
    ai = CollectiveFake()
    dispatch = CollectiveAI(settings, ai, asyncio.Semaphore(1))
    with pytest.raises(AIError) as caught:
        await dispatch.generate(
            (route(*GROQ_20B),), "generation", "system", "Q", 512,
            participant="groq_expert",
        )
    assert caught.value.code == "route_evidence_unavailable"
    assert ai.calls == []


@pytest.mark.asyncio
async def test_valid_fallback_stays_bound_to_selected_canonical_identity():
    grouped = {GEMMA_31B: DEFAULT_CANONICALS[GROQ_20B]}
    settings = make_settings(canonicals=grouped)
    status = settings.readiness_status()
    assignment = next(
        item for item in status.assignments if item.slot == "groq_expert"
    )
    assert assignment.canonical_id == DEFAULT_CANONICALS[GROQ_20B]
    assert (settings.confirmed_canonical_id(*GROQ_20B)
            == settings.confirmed_canonical_id(*GEMMA_31B)
            == assignment.canonical_id)
    assert settings.qualify_route(route(*GROQ_20B)).qualified
    assert settings.qualify_route(route(*GEMMA_31B)).qualified

    ai = CollectiveFake()
    ai.outcomes["groq"] = AIError("rate_limit", "fixture primary failure")
    dispatch = CollectiveAI(settings, ai, asyncio.Semaphore(1))
    slot = settings.collective_participants[0]
    result = await dispatch.generate(
        settings.available_routes(slot),
        "generation",
        "system",
        "Q",
        512,
        participant="groq_expert",
    )
    assert result.text == "saved-openrouter"
    assert [(call[0], call[4]) for call in ai.calls] == [GROQ_20B, GEMMA_31B]


@pytest.mark.asyncio
async def test_fallback_to_canonical_assigned_to_another_participant_is_blocked():
    settings = make_settings()
    status = settings.readiness_status()
    by_slot = {item.slot: item for item in status.assignments}
    assert by_slot["groq_expert"].canonical_id == DEFAULT_CANONICALS[GROQ_20B]
    assert by_slot["participant_d"].canonical_id == DEFAULT_CANONICALS[GEMMA_31B]
    ai = CollectiveFake()
    ai.outcomes["groq"] = AIError("rate_limit", "fixture primary failure")
    dispatch = CollectiveAI(settings, ai, asyncio.Semaphore(1))
    slot = settings.collective_participants[0]
    with pytest.raises(AIError) as caught:
        await dispatch.generate(
            settings.available_routes(slot),
            "generation",
            "system",
            "Q",
            512,
            participant="groq_expert",
        )
    assert caught.value.code == "rate_limit"
    assert [(call[0], call[4]) for call in ai.calls] == [GROQ_20B]

    ai_other = CollectiveFake()
    dispatch_other = CollectiveAI(settings, ai_other, asyncio.Semaphore(1))
    with pytest.raises(AIError) as caught_other:
        await dispatch_other.generate(
            (route(*GEMMA_31B),),
            "generation",
            "system",
            "Q",
            512,
            participant="groq_expert",
        )
    assert caught_other.value.code == "route_evidence_unavailable"
    assert ai_other.calls == []


@pytest.mark.asyncio
async def test_per_stage_output_capacity_skips_insufficient_qualified_route():
    grouped = {GEMMA_31B: DEFAULT_CANONICALS[GROQ_20B]}
    caps = tuple(
        route_cap(provider, model, max_output_tokens=4096)
        if (provider, model) == GROQ_20B
        else route_cap(provider, model)
        for provider, model in FIXED_ROUTES
    )
    settings = make_settings(route_capabilities=caps, canonicals=grouped)
    assert settings.qualify_route(route(*GROQ_20B)).qualified
    assert settings.qualify_route(route(*GEMMA_31B)).qualified

    ai = CollectiveFake()
    dispatch = CollectiveAI(settings, ai, asyncio.Semaphore(1))
    result = await dispatch.generate(
        (route(*GROQ_20B), route(*GEMMA_31B)),
        "generation",
        "system",
        "Q",
        5000,
        participant="groq_expert",
    )
    assert result.text == "saved-openrouter"
    assert ai.calls == [("openrouter", 5000, "Q", "generation", GEMMA_31B[1])]

    ai_insufficient = CollectiveFake()
    dispatch_insufficient = CollectiveAI(
        settings, ai_insufficient, asyncio.Semaphore(1)
    )
    with pytest.raises(AIError) as caught:
        await dispatch_insufficient.generate(
            (route(*GROQ_20B),),
            "generation",
            "system",
            "Q",
            5000,
            participant="groq_expert",
        )
    assert caught.value.code == "route_evidence_unavailable"
    assert ai_insufficient.calls == []


@pytest.mark.asyncio
async def test_three_of_four_readiness_allows_public_council_creation(tmp_path):
    caps = tuple(
        route_cap(provider, model)
        for provider, model in FIXED_ROUTES
        if (provider, model) != CLOUDFLARE_120B
    )
    settings = make_settings(
        route_capabilities=caps,
        database_url=f"sqlite+aiosqlite:///{tmp_path}/partial.db",
    )
    status = settings.readiness_status()
    assert status.admission_ready is True
    assert status.complete_ready is False
    assert len(status.assignments) == 3
    assert settings.readiness() == (True, None)

    ai = CollectiveFake()
    app = create_app(settings, ai)
    async with app.router.lifespan_context(app):
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://127.0.0.1:8000",
        ) as client:
            response = await client.post(
                "/api/council",
                json={"question": "Q"},
            )
            async with app.state.sessions() as db:
                sessions = await db.scalar(
                    select(func.count()).select_from(CouncilSession)
                )
    assert response.status_code == 202
    assert sessions == 1


@pytest.mark.asyncio
async def test_dispatch_requires_explicit_unique_participant_before_provider(monkeypatch):
    from app.ai import AIError

    settings = make_settings()
    ai = CollectiveFake()
    dispatch = CollectiveAI(settings, ai, asyncio.Semaphore(1))
    slot = settings.collective_participants[0]

    with pytest.raises(TypeError):
        await dispatch.generate(
            settings.available_routes(slot), "generation", "system", "Q", 512
        )
    assert ai.calls == []

    for participant in (None, "", "unknown_expert", " "):
        with pytest.raises(AIError) as caught:
            await dispatch.generate(
                settings.available_routes(slot),
                "generation",
                "system",
                "Q",
                512,
                participant=participant,
            )
        assert caught.value.code == "route_evidence_unavailable"
        assert ai.calls == []

    with monkeypatch.context() as patch:
        patch.setattr(
            type(settings),
            "collective_participants",
            property(lambda self: (slot, slot)),
        )
        with pytest.raises(AIError) as caught:
            await dispatch.generate(
                settings.available_routes(slot),
                "generation",
                "system",
                "Q",
                512,
                participant=slot.name,
            )
        assert caught.value.code == "route_evidence_unavailable"
        assert ai.calls == []


@pytest.mark.asyncio
async def test_dispatch_synthesis_requires_matching_explicit_winner():
    from app.ai import AIError
    from app.peer_review import SYNTHESIS_SYSTEM

    settings = make_settings()
    ai = CollectiveFake()
    dispatch = CollectiveAI(settings, ai, asyncio.Semaphore(1))
    slot = settings.collective_participants[0]
    routes = settings.available_routes(slot)
    assignment = dispatch._selected_assignments()[slot.name]

    with pytest.raises(AIError) as caught:
        await dispatch.generate(
            routes, "synthesis", SYNTHESIS_SYSTEM, "Q", 512,
            participant=slot.name,
        )
    assert caught.value.code == "route_evidence_unavailable"
    assert ai.calls == []

    with pytest.raises(AIError) as caught:
        await dispatch.generate(
            routes, "synthesis", SYNTHESIS_SYSTEM, "Q", 512,
            participant=slot.name, winner="different-canonical-id",
        )
    assert caught.value.code == "winner_identity_mismatch"
    assert ai.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["generation", "peer_review"])
@pytest.mark.parametrize("winner", ["unexpected-winner", None])
async def test_dispatch_rejects_winner_outside_synthesis_before_provider(
    stage, winner
):
    from app.ai import AIError

    settings = make_settings()
    ai = CollectiveFake()
    dispatch = CollectiveAI(settings, ai, asyncio.Semaphore(1))
    slot = settings.collective_participants[0]
    with pytest.raises(AIError) as caught:
        await dispatch.generate(
            settings.available_routes(slot), stage, "system", "Q", 512,
            participant=slot.name, winner=winner,
        )
    assert caught.value.code == "route_evidence_unavailable"
    assert ai.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("case", [
    "missing_current_fingerprint",
    "stale_identity",
    "stale_calibration",
    "missing_live_identity",
    "wrong_probe_suite",
    "undersized_output",
])
async def test_dispatch_stale_or_missing_evidence_never_calls_provider(
    case, monkeypatch
):
    from app.ai import AIError

    grouped = {GEMMA_31B: DEFAULT_CANONICALS[GROQ_20B]}
    cap_kwargs = {}
    if case == "stale_identity":
        cap_kwargs["reported_identities"] = (
            live_evidence(
                *GROQ_20B,
                requested=GROQ_20B,
                configuration_fingerprint="stale-identity-fingerprint",
            ),
        )
    elif case == "stale_calibration":
        cap_kwargs["input_calibration"] = calibration(
            requested=GROQ_20B,
            configuration_fingerprint="stale-calibration-fingerprint",
        )
    elif case == "missing_live_identity":
        cap_kwargs["reported_identities"] = ()
    elif case == "wrong_probe_suite":
        cap_kwargs["reported_identities"] = (
            live_evidence(
                *GROQ_20B,
                requested=GROQ_20B,
                probe_suite_version="unsupported-probe-suite",
            ),
        )
    elif case == "undersized_output":
        cap_kwargs["max_output_tokens"] = 4095

    caps = _single_route_caps(GROQ_20B, **cap_kwargs)
    settings = make_settings(route_capabilities=caps, canonicals=grouped)
    ai = CollectiveFake()
    dispatch = CollectiveAI(settings, ai, asyncio.Semaphore(1))
    assert dispatch._selected_assignments().get("groq_expert") is not None

    if case == "missing_current_fingerprint":
        def unavailable():
            raise route_fingerprint.FingerprintUnavailable("fixture missing metadata")

        monkeypatch.setattr(route_fingerprint, "_freelm_version", unavailable)

    with pytest.raises(AIError) as caught:
        await dispatch.generate(
            (route(*GROQ_20B),),
            "generation",
            "system",
            "Q",
            512,
            participant="groq_expert",
        )
    assert caught.value.code == "route_evidence_unavailable"
    assert ai.calls == []


@pytest.mark.asyncio
async def test_dispatch_assignment_snapshot_prevents_reassignment_between_stages():
    from app.ai import AIError

    settings = make_settings()
    ai = CollectiveFake()
    dispatch = CollectiveAI(settings, ai, asyncio.Semaphore(1))
    before = dispatch._selected_assignments()
    assignment = before["groq_expert"]
    assert assignment.canonical_id == DEFAULT_CANONICALS[GROQ_20B]

    settings.model_identity_catalog = tuple(
        entry.model_copy(update={"canonical_id": "canonical/reassigned"})
        if (entry.provider, entry.model)
        == (assignment.route.provider, assignment.route.model)
        else entry
        for entry in settings.model_identity_catalog
    )
    assert settings.readiness_status().assignments != tuple(before.values())
    assert dispatch._selected_assignments() == before

    slot = settings.collective_participants[0]
    with pytest.raises(AIError) as caught:
        await dispatch.generate(
            settings.available_routes(slot),
            "generation",
            "system",
            "Q",
            512,
            participant=slot.name,
        )
    assert caught.value.code == "route_evidence_unavailable"
    assert ai.calls == []


_DYNAMIC_GENERATE_ACCESSORS = frozenset({
    "getattr",
    "__getattribute__",
    "__getattr__",
    "attrgetter",
    "methodcaller",
})


def _callable_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _is_dynamic_generate_access(node):
    if not isinstance(node, ast.Call):
        return False
    if _callable_name(node.func) not in _DYNAMIC_GENERATE_ACCESSORS:
        return False
    arguments = [*node.args, *(keyword.value for keyword in node.keywords)]
    return any(
        isinstance(argument, ast.Constant) and argument.value == "generate"
        for argument in arguments
    )


def application_transport_scan(app_dir):
    """Static codebase invariant scan, not a Python security sandbox.

    Recursively inspects application source and reports every generate
    attribute outside the two intentional dispatch boundaries plus dynamic
    getattr/attrgetter/methodcaller access to a literal "generate" name.
    Obfuscated run-time computed names are outside this source invariant.
    """
    allowed = []
    violations = []
    for path in sorted(Path(app_dir).rglob("*.py")):
        relative = path.relative_to(app_dir).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        parents = {
            child: parent
            for parent in ast.walk(tree)
            for child in ast.iter_child_nodes(parent)
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "generate":
                functions = []
                classes = []
                current = parents.get(node)
                while current is not None:
                    if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        functions.append(current.name)
                    elif isinstance(current, ast.ClassDef):
                        classes.append(current.name)
                    current = parents.get(current)
                parent = parents.get(node)
                receiver = ast.unparse(node.value)
                direct_call = (
                    isinstance(parent, ast.Call) and parent.func is node
                )
                if (direct_call and relative == "collective_ai.py"
                        and "CollectiveAI" in classes
                        and "generate" in functions
                        and receiver == "self.ai"):
                    allowed.append(
                        (relative, "CollectiveAI.generate", receiver)
                    )
                elif (direct_call and relative == "orchestrator.py"
                        and "Orchestrator" in classes
                        and "_run" in functions
                        and receiver == "dispatch"):
                    allowed.append(
                        (relative, "Orchestrator._run", receiver)
                    )
                else:
                    violations.append(
                        f"{relative}:{node.lineno}: generate attribute "
                        f"receiver={receiver!r}"
                    )
            elif _is_dynamic_generate_access(node):
                violations.append(
                    f"{relative}:{node.lineno}: dynamic generate access"
                )
    return sorted(allowed), violations


def test_application_orchestration_cannot_call_transport_generate_directly():
    app_dir = Path(__file__).resolve().parents[1] / "app"
    allowed, violations = application_transport_scan(app_dir)
    assert violations == []
    assert allowed == [
        ("collective_ai.py", "CollectiveAI.generate", "self.ai"),
        ("orchestrator.py", "Orchestrator._run", "dispatch"),
        ("orchestrator.py", "Orchestrator._run", "dispatch"),
        ("orchestrator.py", "Orchestrator._run", "dispatch"),
    ]


@pytest.mark.parametrize("case,sources", [
    (
        "direct_call",
        {"direct.py": (
            "from app.ai import FreeLMClient\n"
            "async def bypass(client, *args):\n"
            "    return await client.generate(*args)\n"
        )},
    ),
    (
        "aliased_import",
        {"aliased_import.py": (
            "from app.ai import FreeLMClient as Transport\n"
            "async def bypass(client, *args):\n"
            "    return await Transport.generate(client, *args)\n"
        )},
    ),
    (
        "aliased_method_reference",
        {"aliased_method.py": (
            "async def bypass(client, *args):\n"
            "    method = client.generate\n"
            "    return await method(*args)\n"
        )},
    ),
    (
        "getattr_access",
        {"getattr_bypass.py": (
            "async def bypass(client, *args):\n"
            "    method = getattr(client, 'generate')\n"
            "    return await method(*args)\n"
        )},
    ),
    (
        "reexported_transport_callable",
        {
            "bridge.py": (
                "from app.ai import FreeLMClient\n"
                "transport_generate = FreeLMClient.generate\n"
            ),
            "nested/caller.py": (
                "from ..bridge import transport_generate\n"
                "async def bypass(client, *args):\n"
                "    return await transport_generate(client, *args)\n"
            ),
        },
    ),
    (
        "indirect_subpackage_call",
        {"nested/deeper/helper.py": (
            "async def invoke(client, *args):\n"
            "    return await client.generate(*args)\n"
        )},
    ),
])
def test_transport_architecture_check_rejects_bypass_forms(tmp_path, case, sources):
    for relative, text in sources.items():
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    _allowed, violations = application_transport_scan(tmp_path)
    assert violations, case


@pytest.mark.asyncio
async def test_four_of_four_readiness_still_admits_public_council(tmp_path):
    settings = make_settings(
        database_url=f"sqlite+aiosqlite:///{tmp_path}/complete.db"
    )
    assert settings.readiness() == (True, None)
    ai = CollectiveFake()
    app = create_app(settings, ai)
    async with app.router.lifespan_context(app):
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://127.0.0.1:8000",
        ) as client:
            response = await client.post(
                "/api/council",
                json={"question": "Q"},
            )
            async with app.state.sessions() as db:
                sessions = await db.scalar(
                    select(func.count()).select_from(CouncilSession)
                )
    assert response.status_code == 202
    assert sessions == 1
