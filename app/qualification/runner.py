"""Execute synthetic probes and turn observations into a report.

This module never imports the database, API, orchestrator or cohort lifecycle.
It only reads Settings, uses the existing transport adapter and derives evidence.
"""
import asyncio
import inspect
import math
import re
import time
from datetime import datetime, timezone
from importlib import metadata
from typing import Protocol

from app import fingerprint as route_fingerprint
from app.ai import AIError, safe_usage_details
from app.config import ModelRoute, Settings

from .inventory import RouteInventoryEntry
from .models import (
    REPORT_SCHEMA_VERSION,
    CalibrationMeasurement,
    CalibrationReport,
    CapabilitiesReport,
    IdentityReport,
    ImplementationReport,
    InputCalibrationPreview,
    ManualImportReport,
    OutputCapProbe,
    ProbeCaseReport,
    QualificationReport,
    ReportedIdentityPreview,
    RouteReport,
    UsageReport,
    UsageSummary,
)
from .probe_suite import (
    CALIBRATION_SOURCE,
    IDENTITY_SOURCE,
    IDENTITY_SOURCE_CONFIGURED_CATALOG,
    IDENTITY_SOURCE_PROVIDER_RESPONSE,
    IDENTITY_SOURCE_UNKNOWN,
    LOCAL_ESTIMATE_SOURCE,
    OUTPUT_CAP_TOKENS,
    ProbeCase,
    derive_calibration,
    measurement_outcome as _measurement_outcome,
    probe_cases,
    probe_suite_version,
)

KNOWN_ERROR_CODES = frozenset({
    "provider_error",
    "rate_limit",
    "rate_limited",
    "timeout",
    "connection_failure",
    "authentication_failed",
    "provider_unavailable",
    "empty_response",
    "unknown_provider",
    "transport_hook_unavailable",
    "invalid_response",
})
FINISH_REASONS = frozenset({
    "stop",
    "length",
    "content_filter",
    "tool_calls",
    "function_call",
    "error",
    "other",
})
_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9@][A-Za-z0-9._/@:+-]{0,199}$")
_USAGE_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens")


class ProbeClient(Protocol):
    async def probe(self, route, settings, system, prompt, max_tokens):
        ...

    async def close(self):
        ...


def _nonblank(value):
    return value if isinstance(value, str) and value.strip() else None


def _safe_identifier(value):
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or not _IDENTIFIER_RE.fullmatch(text):
        return None
    return text


def _safe_finish_reason(value):
    if not isinstance(value, str):
        return None
    text = value.strip().lower()
    if not text:
        return None
    return text if text in FINISH_REASONS else "other"


def _nonnegative_int(value):
    return value if type(value) is int and value >= 0 else None


def _safe_status(exc):
    for name in ("provider_status", "status"):
        value = getattr(exc, name, None)
        if type(value) is int and value >= 0:
            return value
    return None


def _fallback_error_code(exc):
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return "timeout"
    if isinstance(exc, ConnectionError):
        return "connection_failure"
    name = type(exc).__name__.lower()
    if "timeout" in name:
        return "timeout"
    if "connect" in name:
        return "connection_failure"
    return "provider_error"


def _error_code(exc):
    code = getattr(exc, "code", None)
    if isinstance(code, str) and code.strip() in KNOWN_ERROR_CODES:
        return code.strip()
    return _fallback_error_code(exc)


def _usage_report(result) -> UsageReport:
    raw_source = getattr(result, "usage_source", None)
    reasons = []
    source = "unavailable"
    source_invalid = False
    if raw_source in ("provider_response", "invalid"):
        source = raw_source
    elif raw_source not in (None, "", "unavailable", "provider_response", "invalid"):
        source_invalid = True
        reasons.append("usage_source_invalid")

    values = {}
    invalid_fields = []
    for name in _USAGE_FIELDS:
        raw = getattr(result, name, None)
        if raw is None:
            values[name] = None
        elif type(raw) is int and raw >= 0:
            values[name] = raw
        else:
            values[name] = None
            invalid_fields.append(name)
            if type(raw) is int and raw < 0:
                reasons.append(f"{name}_negative")
            else:
                reasons.append(f"{name}_invalid")

    if raw_source == "invalid":
        reasons.append("provider_usage_invalid")
    prompt = values["prompt_tokens"]
    completion = values["completion_tokens"]
    total = values["total_tokens"]

    if source == "invalid":
        status = "invalid"
    elif source_invalid:
        if invalid_fields:
            source = "invalid"
            status = "invalid"
        else:
            status = "unavailable"
    elif invalid_fields:
        status = "invalid"
    elif source != "provider_response":
        status = "unavailable"
    elif prompt is None and completion is None and total is None:
        status = "unavailable"
        source = "unavailable"
        reasons.append("usage_missing")
    elif total is not None and (
        (prompt is not None and total < prompt)
        or (completion is not None and total < completion)
    ):
        status = "invalid"
        reasons.append("total_tokens_inconsistent")
    elif prompt is not None and completion is not None and total is not None:
        if total != prompt + completion:
            status = "invalid"
            reasons.append("total_tokens_mismatch")
        else:
            status = "complete"
    else:
        status = "partial"
        for name in _USAGE_FIELDS:
            if values[name] is None:
                reasons.append(f"{name}_missing")

    if status == "unavailable":
        values = {name: None for name in _USAGE_FIELDS}
        prompt = completion = total = None
        if not reasons:
            reasons.append("usage_missing")
    elif status == "invalid" and source == "unavailable":
        source = "invalid"

    return UsageReport(
        status=status,
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=total,
        source=source,
        additional_fields=safe_usage_details(
            getattr(result, "usage_details", None)
        ),
        reasons=tuple(dict.fromkeys(reasons)),
    )


def _configured_provider_names(settings, route):
    providers = {route.provider}
    for slot in settings.collective_participants:
        for configured_route in slot.routes:
            providers.add(configured_route.provider)
    for entry in settings.model_identity_catalog:
        providers.add(entry.provider)
    return providers


def _identity_report(settings, route: ModelRoute, result) -> IdentityReport:
    reasons = []
    raw_provider = _safe_identifier(getattr(result, "actual_provider", None))
    response_provider = raw_provider
    if response_provider is None:
        reasons.append("missing_response_provider")
    elif response_provider not in _configured_provider_names(settings, route):
        response_provider = None
        reasons.append("unrecognized_response_provider")
    elif response_provider != route.provider:
        reasons.append("response_provider_mismatch")

    raw_model = _safe_identifier(getattr(result, "actual_model", None))
    configured_models = {route.model} | {
        entry.model for entry in settings.model_identity_catalog
    }
    for slot in settings.collective_participants:
        for configured_route in slot.routes:
            configured_models.add(configured_route.model)
    raw_model_matches_requested = (
        raw_model == route.model if raw_model is not None else None
    )
    stored_raw_model = raw_model
    if raw_model is None:
        reasons.append("missing_raw_model")
    elif raw_model not in configured_models:
        stored_raw_model = None
        reasons.append("unrecognized_raw_model")

    requested_canonical = _safe_identifier(
        settings.confirmed_canonical_id(route.provider, route.model)
    )
    raw_canonical = _safe_identifier(
        getattr(result, "canonical_model_id", None)
    )
    configured_canonicals = {
        entry.canonical_id for entry in settings.model_identity_catalog
    }
    if requested_canonical is not None:
        configured_canonicals.add(requested_canonical)
    canonical = raw_canonical
    if raw_canonical is not None and raw_canonical not in configured_canonicals:
        canonical = None
        reasons.append("canonical_identity_unrecognized")

    if requested_canonical is None:
        reasons.append("requested_identity_unconfirmed")
    if not bool(getattr(result, "identity_confirmed", False)):
        reasons.append("response_identity_unconfirmed")
    elif raw_canonical is None:
        reasons.append("canonical_identity_missing")
    elif requested_canonical is not None and raw_canonical != requested_canonical:
        reasons.append("canonical_identity_mismatch")

    # Configured catalog provenance can contain operator-supplied text.  Only
    # fixed semantic labels cross into qualification reports: verified
    # identity is catalog-backed, while unconfirmed observations may retain a
    # fixed provider-response/unknown distinction.  Arbitrary values are dropped.
    raw_identity_source = getattr(result, "identity_source", None)
    if not reasons:
        identity_source = IDENTITY_SOURCE_CONFIGURED_CATALOG
    elif raw_identity_source in (
        IDENTITY_SOURCE_PROVIDER_RESPONSE,
        IDENTITY_SOURCE_UNKNOWN,
    ):
        identity_source = raw_identity_source
    else:
        identity_source = None

    return IdentityReport(
        requested_provider=route.provider,
        requested_model=route.model,
        response_provider=response_provider,
        raw_model=stored_raw_model,
        canonical_model_id=canonical,
        verified=not reasons,
        raw_model_matches_requested=raw_model_matches_requested,
        identity_source=identity_source,
        reasons=tuple(reasons),
    )


def _failure_identity(route: ModelRoute, error_code: str) -> IdentityReport:
    return IdentityReport(
        requested_provider=route.provider,
        requested_model=route.model,
        verified=False,
        reasons=(error_code,),
    )


def _probe_status(identity, usage, text):
    if not text.strip():
        return "empty_response", ("empty_response",)
    if not identity.verified:
        return "identity_unverified", identity.reasons
    if usage.status == "invalid":
        return "usage_invalid", tuple(dict.fromkeys(
            ("usage_invalid", *usage.reasons)
        ))
    if usage.status == "unavailable":
        reasons = ("usage_unavailable", *usage.reasons)
        if usage.prompt_tokens is None:
            reasons = (*reasons, "prompt_usage_unavailable")
        return "usage_unavailable", tuple(dict.fromkeys(reasons))
    if usage.status == "partial":
        return "usage_partial", tuple(dict.fromkeys(
            ("usage_partial", *usage.reasons)
        ))
    return "completed", ()


def _success_report(settings, route, case, result, elapsed_ms) -> ProbeCaseReport:
    identity = _identity_report(settings, route, result)
    usage = _usage_report(result)
    text = getattr(result, "text", None)
    text = text if isinstance(text, str) else ""
    status, reasons = _probe_status(identity, usage, text)
    latency = getattr(result, "latency_ms", None)
    if (type(latency) not in (int, float)
            or isinstance(latency, bool)
            or not math.isfinite(float(latency))
            or latency < 0):
        latency = max(0.0, float(elapsed_ms))
    finish_reason = _safe_finish_reason(getattr(result, "finish_reason", None))
    http_status = _nonnegative_int(getattr(result, "http_status", None))
    return ProbeCaseReport(
        case_id=case.case_id,
        description=case.description,
        system=case.system,
        prompt=case.prompt,
        max_tokens=case.max_tokens,
        status=status,
        reasons=tuple(reasons),
        provider_status="success",
        http_status=http_status,
        latency_ms=float(latency),
        finish_reason=finish_reason,
        identity=identity,
        usage=usage,
        response_chars=len(text),
    )


def _failure_report(route, case, exc, elapsed_ms) -> ProbeCaseReport:
    code = _error_code(exc)
    status = "empty_response" if code == "empty_response" else "provider_error"
    return ProbeCaseReport(
        case_id=case.case_id,
        description=case.description,
        system=case.system,
        prompt=case.prompt,
        max_tokens=case.max_tokens,
        # A missing response is explicitly represented, not charged as an
        # ordinary transport failure in the diagnostic status.
        status=status,
        reasons=(code,),
        provider_status=code,
        http_status=_safe_status(exc),
        latency_ms=max(0.0, float(elapsed_ms)),
        identity=_failure_identity(route, code),
        usage=UsageReport(
            status="unavailable",
            source="unavailable",
            reasons=("usage_unavailable",),
        ),
        response_chars=0,
        error_code=code,
    )


async def collect_probes(
    settings: Settings,
    route: ModelRoute,
    client: ProbeClient,
    cases: tuple[ProbeCase, ...] | None = None,
) -> tuple[ProbeCaseReport, ...]:
    """Run every case once; one provider failure never hides earlier results."""
    reports = []
    for case in cases or probe_cases():
        started = time.perf_counter()
        try:
            result = await client.probe(
                route, settings, case.system, case.prompt, case.max_tokens
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            reports.append(_failure_report(
                route, case, exc, (time.perf_counter() - started) * 1000.0
            ))
            continue
        reports.append(_success_report(
            settings,
            route,
            case,
            result,
            (time.perf_counter() - started) * 1000.0,
        ))
    return tuple(reports)


def _identity_summary(route, probes) -> IdentityReport:
    first = probes[0].identity if probes else None
    reasons = []
    for probe in probes:
        reasons.extend(probe.identity.reasons)
    unique_reasons = tuple(dict.fromkeys(reasons))
    verified = bool(probes) and all(probe.identity.verified for probe in probes)
    canonicals = {
        probe.identity.canonical_model_id for probe in probes
        if probe.identity.canonical_model_id is not None
    }
    if len(canonicals) > 1:
        verified = False
        unique_reasons += ("canonical_identity_inconsistent",)
    if probes and any(
        probe.identity.canonical_model_id is None for probe in probes
    ):
        verified = False
        unique_reasons += ("canonical_identity_missing",)
    if verified and len(canonicals) != 1:
        verified = False
        unique_reasons += ("canonical_identity_missing",)
    if not probes:
        verified = False
        unique_reasons += ("no_probe_observations",)
    unique_reasons = tuple(dict.fromkeys(unique_reasons))

    raw_matches = [probe.identity.raw_model_matches_requested for probe in probes]
    if raw_matches and all(value is True for value in raw_matches):
        raw_match = True
    elif any(value is False for value in raw_matches):
        raw_match = False
    else:
        raw_match = None
    if verified:
        identity_source = IDENTITY_SOURCE_CONFIGURED_CATALOG
    else:
        observed_sources = {
            probe.identity.identity_source for probe in probes
        }
        if IDENTITY_SOURCE_PROVIDER_RESPONSE in observed_sources:
            identity_source = IDENTITY_SOURCE_PROVIDER_RESPONSE
        elif IDENTITY_SOURCE_UNKNOWN in observed_sources:
            identity_source = IDENTITY_SOURCE_UNKNOWN
        else:
            identity_source = None
    return IdentityReport(
        requested_provider=route.provider,
        requested_model=route.model,
        response_provider=first.response_provider if first else None,
        raw_model=first.raw_model if first else None,
        canonical_model_id=first.canonical_model_id if first else None,
        verified=verified,
        raw_model_matches_requested=raw_match,
        identity_source=identity_source,
        reasons=unique_reasons,
    )


def _usage_summary(probes) -> UsageSummary:
    total = len(probes)
    prompt_cases = sum(
        probe.usage.prompt_tokens is not None for probe in probes
    )
    complete_cases = sum(
        probe.usage.status == "complete" for probe in probes
    )
    statuses = [probe.usage.status for probe in probes]
    if not statuses:
        status = "unavailable"
    elif all(item == "complete" for item in statuses):
        status = "complete"
    elif all(item == "unavailable" for item in statuses):
        status = "unavailable"
    elif all(item == "invalid" for item in statuses):
        status = "invalid"
    elif all(item in ("complete", "partial") for item in statuses):
        status = "partial"
    else:
        status = "mixed"
    return UsageSummary(
        status=status,
        cases_with_prompt_usage=prompt_cases,
        cases_with_complete_usage=complete_cases,
        total_cases=max(total, 1),
    )


def _calibration(
    route, probes, identity, fingerprint, fingerprint_valid, created_at
):
    derivation = derive_calibration(
        probe_cases(),
        probes,
        identity_verified=identity.verified,
        identity_canonical_id=identity.canonical_model_id,
        fingerprint_valid=fingerprint_valid,
    )
    measurements = tuple(
        CalibrationMeasurement(
            case_id=item.case_id,
            system_utf8_bytes=item.system_utf8_bytes,
            prompt_utf8_bytes=item.prompt_utf8_bytes,
            local_estimate_tokens=item.local_estimate_tokens,
            prompt_tokens=item.prompt_tokens,
            difference_tokens=item.difference_tokens,
            status=item.status,
            reason=item.reason,
        )
        for item in derivation.measurements
    )
    return CalibrationReport(
        status=derivation.status,
        measurements=measurements,
        valid_measurements=derivation.valid_measurements,
        case_count=derivation.case_count,
        allowance_tokens=derivation.allowance_tokens,
        source=derivation.source,
        observed_at=created_at,
        configuration_fingerprint=fingerprint,
        probe_suite_version=probe_suite_version(),
    )


def _capabilities(settings, route, probes) -> CapabilitiesReport:
    capability = settings.route_capability_for(route.provider, route.model)
    context = (
        capability.context_window
        if capability is not None and type(capability.context_window) is int
        and capability.context_window > 0
        else None
    )
    maximum = (
        capability.max_output_tokens
        if capability is not None and type(capability.max_output_tokens) is int
        and capability.max_output_tokens > 0
        else None
    )
    # MODEL_ROUTE_CAPABILITIES only has an unstructured operator source.  It is
    # intentionally never copied into reports: only this fixed provenance label
    # is persisted.  Its presence is not proof of external provider
    # documentation, so every supplied value stays operator-configured
    # evidence; nothing is measured or transferred from another route.
    context_provenance = (
        "configured_operator_evidence" if context is not None else "unknown"
    )
    max_provenance = (
        "configured_operator_evidence" if maximum is not None else "unknown"
    )
    evidence_kind = (
        "configured_operator_evidence"
        if context is not None or maximum is not None
        else "unknown"
    )
    source = (
        evidence_kind if capability is not None else None
    )
    successful = sum(probe.status == "completed" for probe in probes)
    unknown = tuple(
        name for name, value in (
            ("context_window", context),
            ("max_output_tokens", maximum),
        ) if value is None
    )
    return CapabilitiesReport(
        context_window=context,
        max_output_tokens=maximum,
        source=source,
        evidence_kind=evidence_kind,
        context_window_provenance=context_provenance,
        max_output_tokens_provenance=max_provenance,
        unknown=unknown,
        output_cap_probe=OutputCapProbe(
            max_tokens=OUTPUT_CAP_TOKENS,
            successful_cases=successful,
            total_cases=max(len(probes), 1),
            proves_chat_completion_at_cap=bool(probes) and successful == len(probes),
        ),
    )


def _implementation(route) -> ImplementationReport:
    try:
        freelm_version = metadata.version("freelm")
    except Exception:
        freelm_version = "unavailable"
    return ImplementationReport(
        freelm_version=freelm_version or "unavailable",
        provider_adapter=(
            route_fingerprint.PROVIDER_ADAPTER_IDENTITIES.get(
                route.provider, "unavailable"
            )
        ),
        provider_adapter_contract_version=(
            route_fingerprint.PROVIDER_ADAPTER_CONTRACT_VERSION
        ),
        request_format_version=route_fingerprint.FREELM_REQUEST_FORMAT_VERSION,
        fingerprint_schema_version=route_fingerprint.FINGERPRINT_SCHEMA_VERSION,
        prompt_format_contract_version=(
            route_fingerprint.PROMPT_FORMAT_CONTRACT_VERSION
        ),
    )


def _manual_import(
    route,
    probes,
    identity,
    calibration,
    capabilities,
    result,
    fingerprint,
    fingerprint_valid,
):
    notes = [
        "Diagnostic success does not activate a route; Stage 6.9 manual import "
        "and review are required."
    ]
    if capabilities.context_window is None or capabilities.max_output_tokens is None:
        notes.append(
            "Context window and/or maximum output remain unknown; a 32-token "
            "probe does not prove either limit."
        )
    if not identity.verified:
        notes.append("Identity evidence is not eligible for manual import.")
    if calibration.status != "measured":
        notes.append(
            "Calibration evidence is incomplete; no zero allowance was substituted."
        )
    if not fingerprint_valid:
        notes.append(
            "Configuration fingerprint changed or became unavailable; the report "
            "is invalid for qualification."
        )

    if result == "invalid":
        status = "invalid"
    elif result == "pending_manual_review":
        status = "ready_for_review"
    else:
        status = "incomplete"

    reported = None
    if identity.verified and probes:
        first = probes[0].identity
        reported = ReportedIdentityPreview(
            provider=first.response_provider,
            model=first.raw_model,
            canonical_id=first.canonical_model_id,
            source=IDENTITY_SOURCE,
            observed_at=calibration.observed_at,
            configuration_fingerprint=fingerprint,
            probe_suite_version=calibration.probe_suite_version,
        )
    input_calibration = None
    if calibration.status == "measured" and calibration.allowance_tokens is not None:
        input_calibration = InputCalibrationPreview(
            allowance_tokens=calibration.allowance_tokens,
            source=calibration.source,
            observed_at=calibration.observed_at,
            configuration_fingerprint=fingerprint,
            probe_suite_version=calibration.probe_suite_version,
        )
    return ManualImportReport(
        status=status,
        reported_identity=reported,
        input_calibration=input_calibration,
        context_window=capabilities.context_window,
        max_output_tokens=capabilities.max_output_tokens,
        capability_source=capabilities.source,
        notes=tuple(notes),
    )


def build_report(
    settings: Settings,
    entry: RouteInventoryEntry,
    probes: tuple[ProbeCaseReport, ...],
    *,
    fingerprint: str,
    fingerprint_after: str | None,
    created_at: datetime | None = None,
) -> QualificationReport:
    route = entry.route
    created_at = created_at or datetime.now(timezone.utc)
    probes = tuple(probes)
    fingerprint_valid = (
        fingerprint_after is not None and fingerprint_after == fingerprint
    )
    identity = _identity_summary(route, probes)
    calibration = _calibration(
        route, probes, identity, fingerprint, fingerprint_valid, created_at
    )
    capabilities = _capabilities(settings, route, probes)
    if not fingerprint_valid:
        result = "invalid"
    elif (not probes
          or any(probe.status != "completed" for probe in probes)
          or not identity.verified
          or calibration.status != "measured"):
        result = "incomplete"
    else:
        result = "pending_manual_review"
    manual_import = _manual_import(
        route,
        probes,
        identity,
        calibration,
        capabilities,
        result,
        fingerprint,
        fingerprint_valid,
    )
    return QualificationReport(
        schema_version=REPORT_SCHEMA_VERSION,
        probe_suite_version=probe_suite_version(),
        created_at=created_at,
        route=RouteReport(provider=route.provider, model=route.model),
        fingerprint=fingerprint,
        fingerprint_after=fingerprint_after,
        fingerprint_valid=fingerprint_valid,
        implementation=_implementation(route),
        identity=identity,
        usage=_usage_summary(probes),
        calibration=calibration,
        capabilities=capabilities,
        probes=probes,
        manual_import=manual_import,
        result=result,
        activation="not_performed",
    )


async def run_probe(
    settings: Settings,
    entry: RouteInventoryEntry,
    client: ProbeClient,
    *,
    created_at: datetime | None = None,
) -> QualificationReport:
    """Run one selected route and always close the injected client."""
    route = entry.route
    try:
        fingerprint = settings.configuration_fingerprint_for(route)
        probes = await collect_probes(settings, route, client)
        try:
            fingerprint_after = settings.configuration_fingerprint_for(route)
        except route_fingerprint.FingerprintUnavailable:
            fingerprint_after = None
        return build_report(
            settings,
            entry,
            probes,
            fingerprint=fingerprint,
            fingerprint_after=fingerprint_after,
            created_at=created_at,
        )
    finally:
        close = getattr(client, "close", None)
        if close is not None:
            try:
                outcome = close()
                if inspect.isawaitable(outcome):
                    await outcome
            except Exception:
                pass
