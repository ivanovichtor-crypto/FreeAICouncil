import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

import freelm.discovery as freelm_discovery
from app import fingerprint as route_fingerprint
from app.ai import AIError, AIResult, FreeLMClient
from app.budget import estimate_input
from app.config import (
    ModelIdentityEntry,
    ModelRouteCapabilities,
    Settings,
)
from app.qualification.cli import main
from app.qualification.inventory import (
    DynamicRouteError,
    UnknownRouteError,
    build_inventory,
    select_fixed_route,
)
from app.qualification.models import QualificationReport
from app.qualification.probe_suite import (
    OUTPUT_CAP_TOKENS,
    PROBE_CASES,
    probe_cases,
    probe_suite_version,
)
from app.qualification.report import (
    default_report_path,
    prepare_output_path,
    report_json,
    report_schema,
    write_report,
)
from app.qualification.runner import (
    LOCAL_ESTIMATE_SOURCE,
    run_probe,
)
from collective_fakes import configured


FIXED_AT = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
GROQ_20B = ("groq", "openai/gpt-oss-20b")
FIXED_ROUTES = {
    ("groq", "openai/gpt-oss-20b"),
    ("groq", "openai/gpt-oss-120b"),
    ("openrouter", "google/gemma-4-31b-it:free"),
    ("openrouter", "google/gemma-4-26b-a4b-it:free"),
    ("cloudflare", "@cf/openai/gpt-oss-120b"),
    ("zai", "glm-4.7-flash"),
}
SECRETS = {
    "groq_api_key": "SECRET_GROQ_VALUE",
    "openrouter_api_key": "SECRET_OPENROUTER_VALUE",
    "cloudflare_api_token": "SECRET_CLOUDFLARE_VALUE",
    "cloudflare_account_id": "a" * 32,
    "zai_api_key": "SECRET_ZAI_VALUE",
}


def make_settings(**overrides):
    options = dict(SECRETS)
    options.update(overrides)
    return configured(**options)


def result_for(settings, route, **overrides):
    canonical = settings.confirmed_canonical_id(route.provider, route.model)
    values = dict(
        text="READY",
        provider=route.provider,
        model=route.model,
        requested_provider=route.provider,
        requested_model=route.model,
        actual_provider=route.provider,
        actual_model=route.model,
        identity_source="fixture",
        canonical_model_id=canonical,
        identity_confirmed=True,
        prompt_tokens=100,
        completion_tokens=1,
        total_tokens=101,
        usage_source="provider_response",
        latency_ms=12.5,
        finish_reason="stop",
        http_status=200,
    )
    values.update(overrides)
    return AIResult(**values)


class FakeProbeClient:
    def __init__(self, outcomes=None, *, close_error=None):
        self.outcomes = dict(outcomes or {})
        self.calls = []
        self.closed = False
        self.close_error = close_error

    async def probe(self, route, settings, system, prompt, max_tokens):
        index = len(self.calls)
        self.calls.append({
            "route": route,
            "system": system,
            "prompt": prompt,
            "max_tokens": max_tokens,
        })
        if index in self.outcomes:
            outcome = self.outcomes[index]
            if isinstance(outcome, BaseException):
                raise outcome
            if callable(outcome):
                return outcome(route, settings, system, prompt, max_tokens, index)
            return outcome
        base = len((system + prompt).encode("utf-8"))
        return result_for(
            settings,
            route,
            prompt_tokens=base + 7,
            completion_tokens=1,
            total_tokens=base + 8,
        )

    async def close(self):
        self.closed = True
        if self.close_error is not None:
            raise self.close_error


def local_tokens(case):
    return estimate_input(
        case.system,
        case.prompt,
        framing_tokens=0,
        source=LOCAL_ESTIMATE_SOURCE,
    ).tokens


def make_outcome(offset):
    def build(route, settings, system, prompt, max_tokens, index):
        base = len((system + prompt).encode("utf-8"))
        prompt_tokens = base + offset
        return result_for(
            settings,
            route,
            prompt_tokens=prompt_tokens,
            completion_tokens=1,
            total_tokens=prompt_tokens + 1,
        )

    return build


async def report_for(settings, client, provider="groq", model="openai/gpt-oss-20b"):
    entry = select_fixed_route(settings, provider=provider, model=model)
    return await run_probe(settings, entry, client, created_at=FIXED_AT)


def assert_no_secrets(text):
    for secret in SECRETS.values():
        if secret == "a" * 32:
            continue
        assert secret not in text


def test_list_excludes_dynamic_kilo_and_never_needs_network(monkeypatch, capsys):
    settings = make_settings()

    def fail(*args, **kwargs):
        raise AssertionError("list must not open a client or HTTP connection")

    monkeypatch.setattr(httpx, "AsyncClient", fail)
    assert main(["list"], settings=settings) == 0
    output = capsys.readouterr().out
    payload = json.loads(output)

    assert payload["mode"] == "list"
    assert payload["probe_suite_version"] == route_fingerprint.current_probe_suite_version()
    assert {
        (item["provider"], item["model"]) for item in payload["fixed_routes"]
    } == FIXED_ROUTES
    assert all(item["provider"] != "kilo" for item in payload["fixed_routes"])
    assert payload["dynamic_routes_excluded"] == [{
        "provider": "kilo",
        "model": "kilo-auto/free",
        "route": "kilo/kilo-auto/free",
        "reason": "dynamic_route",
    }]
    assert_no_secrets(output)


def test_inventory_preserves_existing_routes_and_slot_memberships():
    settings = make_settings()
    inventory = build_inventory(settings)
    by_key = {(entry.route.provider, entry.route.model): entry for entry in inventory}

    assert set(by_key) == FIXED_ROUTES
    assert len(inventory) == 6
    assert by_key[("openrouter", "google/gemma-4-31b-it:free")].slots == (
        "groq_expert", "participant_d"
    )
    assert all(entry.route.dynamic is False for entry in inventory)
    assert all(entry.qualified for entry in inventory)


def test_dry_run_reports_route_probes_fingerprint_request_and_destination(
    monkeypatch, capsys, tmp_path
):
    settings = make_settings()
    monkeypatch.chdir(tmp_path)
    destination = tmp_path / "qualification-reports" / "nested" / "report.json"

    def fail(*args, **kwargs):
        raise AssertionError("dry-run must not create a provider client")

    rc = main(
        [
            "dry-run",
            "--route",
            "groq/openai/gpt-oss-20b",
            "--output",
            str(destination),
        ],
        settings=settings,
        client_factory=fail,
    )
    assert rc == 0
    output = capsys.readouterr().out
    payload = json.loads(output)
    assert payload["mode"] == "dry-run"
    assert payload["network_requests"] == 0
    assert payload["route"]["provider"] == "groq"
    assert payload["route"]["model"] == "openai/gpt-oss-20b"
    assert payload["fingerprint"] == settings.configuration_fingerprint_for(
        select_fixed_route(settings, route="groq/openai/gpt-oss-20b").route
    )
    assert payload["probe_suite"]["version"] == "qualification-probe-suite.v1"
    assert [case["case_id"] for case in payload["probe_suite"]["cases"]] == [
        "minimal_text", "medium_text", "larger_text"
    ]
    assert all(case["max_tokens"] == OUTPUT_CAP_TOKENS == 32
               for case in payload["probe_suite"]["cases"])
    assert payload["request"]["discovery"] is False
    assert payload["request"]["fallback"] is False
    assert payload["request"]["max_tokens"] == 32
    assert payload["request"]["message_roles"] == ["system", "user"]
    assert payload["output"] == str(destination)
    assert payload["live_requires_flag"] == "--live"
    assert not destination.exists()
    assert not (tmp_path / "qualification-reports").exists()
    assert_no_secrets(output)


def test_probe_requires_live_flag_and_exactly_one_fixed_selection(
    monkeypatch, capsys
):
    settings = make_settings()
    fake = FakeProbeClient()

    def factory():
        return fake

    assert main(
        ["probe", "--provider", "groq", "--model", "openai/gpt-oss-20b"],
        settings=settings,
        client_factory=factory,
    ) == 2
    assert fake.calls == []
    assert "--live" in capsys.readouterr().err

    assert main(
        ["probe", "--live"],
        settings=settings,
        client_factory=factory,
    ) == 2
    assert fake.calls == []
    capsys.readouterr()

    assert main(
        ["probe", "--live", "--route", "kilo/kilo-auto/free"],
        settings=settings,
        client_factory=factory,
    ) == 2
    assert fake.calls == []
    assert "dynamic" in capsys.readouterr().err

    assert main(
        [
            "dry-run",
            "--route",
            "groq/openai/gpt-oss-20b",
            "--provider",
            "groq",
            "--model",
            "openai/gpt-oss-20b",
        ],
        settings=settings,
        client_factory=factory,
    ) == 2
    assert fake.calls == []
    assert "not both" in capsys.readouterr().err

    assert main(
        ["dry-run", "--provider", "groq", "--model", "missing/model"],
        settings=settings,
    ) == 2
    assert "not a configured" in capsys.readouterr().err


def test_selection_errors_are_typed_and_do_not_expand_to_all_routes():
    settings = make_settings()
    with pytest.raises(DynamicRouteError):
        select_fixed_route(settings, route="kilo/kilo-auto/free")
    with pytest.raises(UnknownRouteError):
        select_fixed_route(settings, provider="groq", model="missing")
    with pytest.raises(ValueError):
        select_fixed_route(settings, route="groq/openai/gpt-oss-20b", provider="x")


def test_probe_suite_is_versioned_deterministic_and_synthetic():
    assert probe_suite_version() == "qualification-probe-suite.v1"
    assert probe_cases() == PROBE_CASES
    assert len(PROBE_CASES) == 3
    assert len({case.case_id for case in PROBE_CASES}) == 3
    assert all(case.max_tokens == 32 for case in PROBE_CASES)
    assert all(case.system and case.prompt for case in PROBE_CASES)
    assert all("Synthetic" in case.prompt for case in PROBE_CASES[1:])
    assert all(case.case_id == again.case_id and case.prompt == again.prompt
               for case, again in zip(PROBE_CASES, probe_cases()))
    assert all("SECRET" not in case.system + case.prompt for case in PROBE_CASES)


def test_cli_probe_writes_strict_report_and_summary_without_activation(
    monkeypatch, capsys, tmp_path
):
    settings = make_settings()
    fake = FakeProbeClient()
    monkeypatch.chdir(tmp_path)
    destination = tmp_path / "qualification-reports" / "report.json"

    assert main(
        [
            "probe",
            "--provider",
            "groq",
            "--model",
            "openai/gpt-oss-20b",
            "--live",
            "--output",
            str(destination),
        ],
        settings=settings,
        client_factory=lambda: fake,
        now=FIXED_AT,
    ) == 0
    captured = capsys.readouterr()
    summary = json.loads(captured.out)
    assert summary["mode"] == "probe"
    assert summary["report_path"] == str(destination)
    assert summary["activation"] == "not_performed"
    assert summary["result"] == "pending_manual_review"
    assert "warning:" in captured.err
    assert "quota" in captured.err and "charges" in captured.err
    assert "does not qualify or activate" in captured.err

    report_text = destination.read_text(encoding="utf-8")
    report = QualificationReport.model_validate_json(report_text)
    assert report.schema_version == 2
    assert report.probe_suite_version == "qualification-probe-suite.v1"
    assert report.created_at == FIXED_AT
    assert report.route.provider == "groq"
    assert report.route.model == "openai/gpt-oss-20b"
    assert report.fingerprint_valid is True
    assert report.fingerprint == report.fingerprint_after
    assert report.identity.verified is True
    assert report.calibration.status == "measured"
    assert report.calibration.allowance_tokens == 7
    assert report.result == "pending_manual_review"
    assert report.activation == "not_performed"
    assert report.manual_import.status == "ready_for_review"
    assert report.manual_import.reported_identity is not None
    assert report.manual_import.input_calibration is not None
    assert len(report.probes) == 3
    assert all(probe.max_tokens == 32 for probe in report.probes)
    assert all(probe.status == "completed" for probe in report.probes)
    assert all(probe.http_status == 200 for probe in report.probes)
    assert all(probe.finish_reason == "stop" for probe in report.probes)
    assert len(fake.calls) == 3
    assert all(call["route"].provider == "groq" and
               call["route"].model == "openai/gpt-oss-20b"
               for call in fake.calls)
    assert all(call["max_tokens"] == 32 for call in fake.calls)
    assert fake.closed is True
    assert_no_secrets(report_text)


def test_probe_refuses_to_overwrite_without_explicit_permission_before_network(
    monkeypatch, tmp_path
):
    settings = make_settings()
    monkeypatch.chdir(tmp_path)
    destination = tmp_path / "qualification-reports" / "existing.json"
    destination.parent.mkdir(parents=True)
    destination.write_text("old report", encoding="utf-8")
    fake = FakeProbeClient()

    rc = main(
        [
            "probe",
            "--route",
            "groq/openai/gpt-oss-20b",
            "--live",
            "--output",
            str(destination),
        ],
        settings=settings,
        client_factory=lambda: fake,
        now=FIXED_AT,
    )
    assert rc == 1
    assert fake.calls == []
    assert destination.read_text(encoding="utf-8") == "old report"

    rc = main(
        [
            "probe",
            "--route",
            "groq/openai/gpt-oss-20b",
            "--live",
            "--overwrite",
            "--output",
            str(destination),
        ],
        settings=settings,
        client_factory=lambda: fake,
        now=FIXED_AT,
    )
    assert rc == 0
    assert len(fake.calls) == 3
    QualificationReport.model_validate_json(destination.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "overrides, expected_reason, expected_result",
    [
        ({}, None, "pending_manual_review"),
        (
            {
                "actual_model": None,
                "identity_source": "unknown",
                "canonical_model_id": None,
                "identity_confirmed": False,
            },
            "missing_raw_model",
            "incomplete",
        ),
        (
            {
                "actual_provider": "openrouter",
                "identity_confirmed": False,
                "canonical_model_id": None,
            },
            "response_provider_mismatch",
            "incomplete",
        ),
        (
            {
                "actual_model": "unexpected/alias",
                "identity_confirmed": False,
                "canonical_model_id": None,
            },
            "raw_model_matches_requested",
            "incomplete",
        ),
        (
            {
                "canonical_model_id": "canonical/other",
            },
            "canonical_identity_mismatch",
            "incomplete",
        ),
    ],
)
def test_identity_requires_response_metadata_and_matching_catalog(
    overrides, expected_reason, expected_result
):
    settings = make_settings()
    entry = select_fixed_route(settings, provider=GROQ_20B[0], model=GROQ_20B[1])
    outcome = result_for(settings, entry.route, **overrides)
    fake = FakeProbeClient({index: outcome for index in range(3)})
    report = asyncio.run(run_probe(settings, entry, fake, created_at=FIXED_AT))

    if expected_reason is None:
        assert report.identity.verified is True
        assert report.result == expected_result
    else:
        assert report.identity.verified is False
        if expected_reason == "raw_model_matches_requested":
            assert report.identity.raw_model_matches_requested is False
        else:
            assert expected_reason in report.identity.reasons
        assert report.result == expected_result
        assert report.calibration.status == "identity_unverified"
        assert report.calibration.allowance_tokens is None
        assert report.manual_import.reported_identity is None


def test_missing_requested_catalog_identity_cannot_be_positive_evidence():
    settings = Settings(_env_file=None, groq_api_key="SECRET_GROQ_VALUE")
    entry = select_fixed_route(settings, provider=GROQ_20B[0], model=GROQ_20B[1])
    result = result_for(
        settings,
        entry.route,
        canonical_model_id="unconfirmed/canonical",
        identity_confirmed=True,
    )
    fake = FakeProbeClient({index: result for index in range(3)})
    report = asyncio.run(run_probe(settings, entry, fake, created_at=FIXED_AT))

    assert report.identity.verified is False
    assert "requested_identity_unconfirmed" in report.identity.reasons
    assert report.calibration.status == "identity_unverified"
    assert report.calibration.allowance_tokens is None
    assert report.manual_import.reported_identity is None
    assert report.result == "incomplete"


def test_reported_alias_with_same_canonical_is_accepted_but_not_raw_exact():
    settings = make_settings()
    entry = select_fixed_route(settings, provider=GROQ_20B[0], model=GROQ_20B[1])
    canonical = settings.confirmed_canonical_id(*GROQ_20B)
    alias = "reported/alias"
    settings.model_identity_catalog = settings.model_identity_catalog + (
        ModelIdentityEntry(
            provider=GROQ_20B[0],
            model=alias,
            canonical_id=canonical,
            source="fixture alias evidence",
        ),
    )
    result = result_for(
        settings,
        entry.route,
        actual_model=alias,
        canonical_model_id=canonical,
        identity_confirmed=True,
    )
    fake = FakeProbeClient({index: result for index in range(3)})
    report = asyncio.run(run_probe(settings, entry, fake, created_at=FIXED_AT))

    assert report.identity.verified is True
    assert report.identity.raw_model_matches_requested is False
    assert report.identity.raw_model == alias
    assert report.result == "pending_manual_review"


def test_missing_usage_remains_unavailable_and_never_zero_allowance():
    settings = make_settings()
    entry = select_fixed_route(settings, provider=GROQ_20B[0], model=GROQ_20B[1])
    result = result_for(
        settings,
        entry.route,
        prompt_tokens=None,
        completion_tokens=None,
        total_tokens=None,
        usage_source="unavailable",
    )
    fake = FakeProbeClient({index: result for index in range(3)})
    report = asyncio.run(run_probe(settings, entry, fake, created_at=FIXED_AT))

    assert all(probe.status == "usage_unavailable" for probe in report.probes)
    assert all(probe.usage.status == "unavailable" for probe in report.probes)
    assert report.usage.status == "unavailable"
    assert report.calibration.status == "insufficient_measurements"
    assert report.calibration.allowance_tokens is None
    assert report.calibration.source is None
    assert report.manual_import.input_calibration is None
    assert report.result == "incomplete"


def test_invalid_usage_is_distinct_from_missing_and_never_zero_allowance():
    settings = make_settings()
    entry = select_fixed_route(settings, provider=GROQ_20B[0], model=GROQ_20B[1])
    result = result_for(
        settings,
        entry.route,
        prompt_tokens=None,
        completion_tokens=None,
        total_tokens=None,
        usage_source="invalid",
    )
    fake = FakeProbeClient({index: result for index in range(3)})
    report = asyncio.run(run_probe(settings, entry, fake, created_at=FIXED_AT))

    assert all(probe.status == "usage_invalid" for probe in report.probes)
    assert all(probe.usage.status == "invalid" for probe in report.probes)
    assert report.usage.status == "invalid"
    assert report.calibration.status == "insufficient_measurements"
    assert report.calibration.allowance_tokens is None
    assert report.manual_import.input_calibration is None
    assert report.result == "incomplete"


def test_partial_usage_cannot_calibrate_and_is_preserved_as_diagnostic():
    settings = make_settings()
    entry = select_fixed_route(settings, provider=GROQ_20B[0], model=GROQ_20B[1])
    outcomes = {}
    for index, case in enumerate(probe_cases()):
        outcomes[index] = result_for(
            settings,
            entry.route,
            prompt_tokens=local_tokens(case) + 7,
            completion_tokens=None,
            total_tokens=None,
            usage_source="provider_response",
        )
    fake = FakeProbeClient(outcomes)
    report = asyncio.run(run_probe(settings, entry, fake, created_at=FIXED_AT))

    assert all(probe.status == "usage_partial" for probe in report.probes)
    assert all(probe.usage.status == "partial" for probe in report.probes)
    assert all("completion_tokens_missing" in probe.usage.reasons
               for probe in report.probes)
    assert report.usage.status == "partial"
    assert report.usage.cases_with_complete_usage == 0
    assert report.calibration.status == "insufficient_measurements"
    assert report.calibration.valid_measurements == 0
    assert report.calibration.allowance_tokens is None
    assert report.calibration.source is None
    assert all(item.status == "usage_partial" for item in report.calibration.measurements)
    assert all(item.prompt_tokens is None and item.difference_tokens is None
               for item in report.calibration.measurements)
    assert report.manual_import.input_calibration is None
    assert report.manual_import.status == "incomplete"
    assert report.result == "incomplete"


def test_calibration_allowance_is_max_residual_and_zero_only_when_measured():
    settings = make_settings()
    entry = select_fixed_route(settings, provider=GROQ_20B[0], model=GROQ_20B[1])
    fake = FakeProbeClient({
        0: make_outcome(-5),
        1: make_outcome(7),
        2: make_outcome(2),
    })
    report = asyncio.run(run_probe(settings, entry, fake, created_at=FIXED_AT))

    assert report.calibration.status == "measured"
    assert report.calibration.valid_measurements == 3
    assert report.calibration.case_count == 3
    assert report.calibration.allowance_tokens == 7
    assert [item.difference_tokens for item in report.calibration.measurements] == [
        -5, 7, 2
    ]
    assert "max(provider prompt_tokens" in report.calibration.source
    assert report.calibration.observed_at == FIXED_AT
    assert report.calibration.configuration_fingerprint == report.fingerprint
    assert report.calibration.probe_suite_version == report.probe_suite_version

    zero_fake = FakeProbeClient({
        0: make_outcome(-10),
        1: make_outcome(-5),
        2: make_outcome(-1),
    })
    zero_report = asyncio.run(
        run_probe(settings, entry, zero_fake, created_at=FIXED_AT)
    )
    assert zero_report.calibration.status == "measured"
    assert zero_report.calibration.allowance_tokens == 0
    assert zero_report.manual_import.input_calibration is not None


@pytest.mark.parametrize(
    "error, expected_code, expected_status",
    [
        (AIError("rate_limit", "SECRET_PROVIDER_BODY", provider_status=429),
         "rate_limit", 429),
        (AIError("timeout", "SECRET_PROVIDER_BODY"), "timeout", None),
        (ConnectionError("SECRET_PROVIDER_BODY"), "connection_failure", None),
    ],
)
def test_one_probe_error_does_not_hide_completed_results_or_leak_error_text(
    error, expected_code, expected_status
):
    settings = make_settings()
    entry = select_fixed_route(settings, provider=GROQ_20B[0], model=GROQ_20B[1])
    fake = FakeProbeClient({1: error})
    report = asyncio.run(run_probe(settings, entry, fake, created_at=FIXED_AT))

    assert [probe.status for probe in report.probes] == [
        "completed", "provider_error", "completed"
    ]
    failed = report.probes[1]
    assert failed.error_code == expected_code
    assert failed.http_status == expected_status
    assert failed.identity.verified is False
    assert report.calibration.status == "probe_failures"
    assert report.calibration.allowance_tokens is None
    assert report.result == "incomplete"
    assert fake.closed is True
    text = report_json(report)
    assert "SECRET_PROVIDER_BODY" not in text
    assert_no_secrets(text)


def test_empty_response_is_reported_without_crashing_or_hiding_others():
    settings = make_settings()
    entry = select_fixed_route(settings, provider=GROQ_20B[0], model=GROQ_20B[1])
    fake = FakeProbeClient({
        0: result_for(settings, entry.route, text="   "),
        1: AIError("empty_response", "no text", provider_status=200),
    })
    report = asyncio.run(run_probe(settings, entry, fake, created_at=FIXED_AT))

    assert report.probes[0].status == "empty_response"
    assert report.probes[1].status == "empty_response"
    assert report.probes[1].http_status == 200
    assert report.probes[2].status == "completed"
    assert report.calibration.status == "probe_failures"
    assert report.calibration.allowance_tokens is None
    assert report.result == "incomplete"


@pytest.mark.parametrize("after_kind", ["changed", "unavailable"])
def test_fingerprint_change_or_unavailability_invalidates_evidence(
    monkeypatch, after_kind
):
    settings = make_settings()
    entry = select_fixed_route(settings, provider=GROQ_20B[0], model=GROQ_20B[1])
    fake = FakeProbeClient()
    calls = []

    def derive(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            return "a" * 64
        if after_kind == "unavailable":
            raise route_fingerprint.FingerprintUnavailable("fixture unavailable")
        return "b" * 64

    monkeypatch.setattr(
        route_fingerprint, "derive_configuration_fingerprint", derive
    )
    report = asyncio.run(run_probe(settings, entry, fake, created_at=FIXED_AT))

    assert report.fingerprint == "a" * 64
    assert report.fingerprint_valid is False
    assert report.calibration.status == "fingerprint_mismatch"
    assert report.calibration.allowance_tokens is None
    assert report.manual_import.status == "invalid"
    assert report.result == "invalid"
    if after_kind == "changed":
        assert report.fingerprint_after == "b" * 64
    else:
        assert report.fingerprint_after is None


def test_capabilities_preserve_configured_values_and_do_not_infer_limits():
    settings = make_settings()
    entry = select_fixed_route(settings, provider=GROQ_20B[0], model=GROQ_20B[1])
    fake = FakeProbeClient()
    report = asyncio.run(run_probe(settings, entry, fake, created_at=FIXED_AT))

    assert report.capabilities.context_window == 1_000_000
    assert report.capabilities.max_output_tokens == 10_000
    assert report.capabilities.context_window_status == "configured_operator_evidence"
    assert report.capabilities.max_output_tokens_status == "configured_operator_evidence"
    assert report.capabilities.context_window_provenance == "configured_operator_evidence"
    assert report.capabilities.max_output_tokens_provenance == "configured_operator_evidence"
    assert report.capabilities.evidence_kind == "configured_operator_evidence"
    assert report.capabilities.source == "configured_operator_evidence"
    assert report.capabilities.unknown == ()
    assert report.capabilities.output_cap_probe.max_tokens == 32
    assert report.capabilities.output_cap_probe.proves_chat_completion_at_cap is True
    assert report.capabilities.output_cap_probe.proves_max_output is False
    assert report.capabilities.max_output_tokens != 32


def test_unknown_and_partial_capabilities_remain_null():
    settings = make_settings()
    entry = select_fixed_route(settings, provider=GROQ_20B[0], model=GROQ_20B[1])
    settings.model_route_capabilities = tuple(
        ModelRouteCapabilities(
            provider=entry.route.provider,
            model=entry.route.model,
            context_window=1000,
            source="fixture documented context only",
        )
        if (item.provider, item.model) == (GROQ_20B[0], GROQ_20B[1])
        else item
        for item in settings.model_route_capabilities
    )
    report = asyncio.run(
        run_probe(settings, entry, FakeProbeClient(), created_at=FIXED_AT)
    )

    assert report.capabilities.context_window == 1000
    assert report.capabilities.context_window_status == "configured_operator_evidence"
    assert report.capabilities.context_window_provenance == "configured_operator_evidence"
    assert report.capabilities.max_output_tokens is None
    assert report.capabilities.max_output_tokens_status == "unknown"
    assert report.capabilities.max_output_tokens_provenance == "unknown"
    assert report.capabilities.evidence_kind == "configured_operator_evidence"
    assert report.capabilities.unknown == ("max_output_tokens",)
    assert report.capabilities.output_cap_probe.proves_max_output is False

    unknown_settings = Settings(
        _env_file=None, groq_api_key="SECRET_GROQ_VALUE"
    )
    unknown_entry = select_fixed_route(
        unknown_settings, provider=GROQ_20B[0], model=GROQ_20B[1]
    )
    unknown_result = result_for(
        unknown_settings,
        unknown_entry.route,
        canonical_model_id=None,
        identity_confirmed=False,
        identity_source="unknown",
    )
    unknown_fake = FakeProbeClient({0: unknown_result, 1: unknown_result, 2: unknown_result})
    unknown_report = asyncio.run(
        run_probe(unknown_settings, unknown_entry, unknown_fake, created_at=FIXED_AT)
    )
    assert unknown_report.capabilities.context_window is None
    assert unknown_report.capabilities.max_output_tokens is None
    assert unknown_report.capabilities.evidence_kind == "unknown"
    assert unknown_report.capabilities.unknown == (
        "context_window", "max_output_tokens"
    )


def test_report_schema_is_closed_and_declares_no_activation():
    schema = report_schema()
    root = schema
    assert root["additionalProperties"] is False
    assert "activation" in root["required"]
    assert "result" in root["required"]
    assert "manual_import" in root["required"]

    settings = make_settings()
    entry = select_fixed_route(settings, provider=GROQ_20B[0], model=GROQ_20B[1])
    report = asyncio.run(
        run_probe(settings, entry, FakeProbeClient(), created_at=FIXED_AT)
    )
    text = report_json(report)
    QualificationReport.model_validate_json(text)
    assert "SECRET_" not in text
    assert '"activation": "not_performed"' in text
    with pytest.raises(ValidationError):
        QualificationReport.model_validate_json(
            json.dumps({**json.loads(text), "unexpected": True})
        )


def test_write_report_refuses_existing_file_and_overwrite_is_explicit(
    monkeypatch, tmp_path
):
    settings = make_settings()
    monkeypatch.chdir(tmp_path)
    entry = select_fixed_route(settings, provider=GROQ_20B[0], model=GROQ_20B[1])
    report = asyncio.run(
        run_probe(settings, entry, FakeProbeClient(), created_at=FIXED_AT)
    )
    destination = tmp_path / "qualification-reports" / "report.json"
    write_report(report, destination)
    first = destination.read_text(encoding="utf-8")
    QualificationReport.model_validate_json(first)
    with pytest.raises(FileExistsError):
        write_report(report, destination)
    write_report(report, destination, overwrite=True)
    assert QualificationReport.model_validate_json(
        destination.read_text(encoding="utf-8")
    ).result == "pending_manual_review"


def test_prepare_output_path_fails_before_clients_and_default_path_is_local(
    monkeypatch, capsys, tmp_path
):
    settings = make_settings()
    monkeypatch.chdir(tmp_path)
    existing = tmp_path / "qualification-reports" / "existing.json"
    existing.parent.mkdir(parents=True)
    existing.write_text("old", encoding="utf-8")
    with pytest.raises(FileExistsError):
        prepare_output_path(existing)
    assert default_report_path("groq", "openai/gpt-oss-20b") == (
        Path("qualification-reports") / "groq--openai_gpt-oss-20b.json"
    )
    assert ":" not in default_report_path("groq", "model:free").name

    fake = FakeProbeClient()
    selected = select_fixed_route(settings, provider=GROQ_20B[0], model=GROQ_20B[1])
    assert main(
        [
            "probe",
            "--route",
            f"{GROQ_20B[0]}/{GROQ_20B[1]}",
            "--live",
            "--output",
            str(existing),
        ],
        settings=settings,
        client_factory=lambda: fake,
    ) == 1
    assert fake.calls == []
    assert selected.qualified is True


def test_cli_does_not_touch_sqlite_or_mutate_settings(monkeypatch, tmp_path):
    settings = make_settings()
    original_catalog = settings.model_identity_catalog
    original_capabilities = settings.model_route_capabilities
    original_database_url = settings.database_url
    monkeypatch.chdir(tmp_path)
    destination = tmp_path / "qualification-reports" / "evidence.json"
    fake = FakeProbeClient()

    assert main(
        [
            "probe",
            "--route",
            f"{GROQ_20B[0]}/{GROQ_20B[1]}",
            "--live",
            "--output",
            str(destination),
        ],
        settings=settings,
        client_factory=lambda: fake,
        now=FIXED_AT,
    ) == 0
    assert destination.exists()
    assert list(tmp_path.glob("*.sqlite3")) == []
    assert list(tmp_path.glob("*.db")) == []
    assert list(tmp_path.glob("*.db-wal")) == []
    assert list(tmp_path.glob("*.db-shm")) == []
    assert settings.model_identity_catalog == original_catalog
    assert settings.model_route_capabilities == original_capabilities
    assert settings.database_url == original_database_url
    assert fake.closed is True


@pytest.mark.asyncio
async def test_client_is_closed_on_cancellation_without_partial_report():
    settings = make_settings()
    entry = select_fixed_route(settings, provider=GROQ_20B[0], model=GROQ_20B[1])
    fake = FakeProbeClient({0: asyncio.CancelledError()})
    with pytest.raises(asyncio.CancelledError):
        await run_probe(settings, entry, fake, created_at=FIXED_AT)
    assert fake.closed is True
    assert len(fake.calls) == 1


def test_cli_cancellation_returns_130_and_writes_no_report(
    monkeypatch, tmp_path
):
    settings = make_settings()
    monkeypatch.chdir(tmp_path)
    cli_fake = FakeProbeClient({0: asyncio.CancelledError()})
    destination = tmp_path / "qualification-reports" / "cancelled.json"
    rc = main(
        [
            "probe",
            "--route",
            f"{GROQ_20B[0]}/{GROQ_20B[1]}",
            "--live",
            "--output",
            str(destination),
        ],
        settings=settings,
        client_factory=lambda: cli_fake,
    )
    assert rc == 130
    assert destination.exists() is False
    assert cli_fake.closed is True


@pytest.mark.asyncio
async def test_freelm_client_probe_uses_mock_transport_and_exact_request(
    monkeypatch,
):
    settings = make_settings()
    entry = select_fixed_route(settings, provider=GROQ_20B[0], model=GROQ_20B[1])
    requests = []

    async def handler(request):
        body = json.loads(request.content)
        requests.append((request.method, request.url.path, body))
        if (request.method != "POST"
                or not request.url.path.endswith("/chat/completions")):
            return httpx.Response(500, json={"error": "unexpected request"})
        index = len(requests)
        return httpx.Response(200, json={
            "model": entry.route.model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "READY"},
                "finish_reason": "stop",
            }],
            "usage": {
                "prompt_tokens": 200 + index * 100,
                "completion_tokens": 1,
                "total_tokens": 201 + index * 100,
                "prompt_tokens_details": {"cached_tokens": 0},
            },
        })

    real_async_client = httpx.AsyncClient

    def make_async_client(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_async_client(*args, **kwargs)

    async def fail_async(*args, **kwargs):
        raise AssertionError("discovery must not run in a qualification probe")

    def fail_sync(*args, **kwargs):
        raise AssertionError("discovery must not run in a qualification probe")

    monkeypatch.setattr(httpx, "AsyncClient", make_async_client)
    monkeypatch.setattr(freelm_discovery, "discover_async", fail_async)
    monkeypatch.setattr(freelm_discovery, "discover_sync", fail_sync)

    report = await run_probe(
        settings, entry, FreeLMClient(), created_at=FIXED_AT
    )

    assert len(requests) == 3
    for method, path, body in requests:
        assert method == "POST"
        assert path.endswith("/chat/completions")
        assert body["model"] == entry.route.model
        assert body["max_tokens"] == 32
        assert [message["role"] for message in body["messages"]] == [
            "system", "user"
        ]
    assert report.result == "pending_manual_review"
    assert report.identity.verified is True
    assert report.fingerprint_valid is True
    assert report.usage.status == "complete"
    assert report.calibration.status == "measured"
    assert all(
        probe.usage.additional_fields
        == {"prompt_tokens_details": {"cached_tokens": 0}}
        for probe in report.probes
    )
    assert all(probe.http_status == 200 for probe in report.probes)
    assert all(probe.finish_reason == "stop" for probe in report.probes)
    assert all(probe.latency_ms is not None and probe.latency_ms >= 0
               for probe in report.probes)
    assert_no_secrets(report_json(report))


@pytest.mark.asyncio
async def test_freelm_client_probe_classifies_http_429_without_leaking_body(
    monkeypatch,
):
    settings = make_settings()
    entry = select_fixed_route(settings, provider=GROQ_20B[0], model=GROQ_20B[1])

    async def handler(request):
        return httpx.Response(
            429,
            json={"error": {"message": "SECRET_RATE_LIMIT_BODY"}},
            headers={"retry-after": "1"},
        )

    real_async_client = httpx.AsyncClient

    def make_async_client(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_async_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", make_async_client)
    client = FreeLMClient()
    with pytest.raises(AIError) as caught:
        await client.probe(entry.route, settings, "system", "prompt", 32)
    assert caught.value.code == "rate_limited"
    assert caught.value.provider_status == 429
    assert "SECRET_RATE_LIMIT_BODY" not in str(caught.value)


def test_schema_command_does_not_need_settings(capsys, monkeypatch):
    monkeypatch.setattr(
        "app.qualification.cli.Settings",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("schema must not load settings")
        ),
    )
    assert main(["schema"]) == 0
    schema = json.loads(capsys.readouterr().out)
    assert schema["additionalProperties"] is False
