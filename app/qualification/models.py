"""Strict, non-secret JSON report schema for Stage 6.8 qualification evidence."""
from datetime import datetime
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.config import NonBlank

from .probe_suite import (
    CALIBRATION_SOURCE,
    IDENTITY_SOURCE,
    OUTPUT_CAP_TOKENS,
    PROBE_CASES,
    derive_calibration,
    probe_suite_version,
)


REPORT_SCHEMA_VERSION = 2

NonNegativeInt = Annotated[int, Field(ge=0)]
PositiveInt = Annotated[int, Field(gt=0)]

CapabilityProvenance = Literal[
    "documented",
    "configured_operator_evidence",
    "measured",
    "unknown",
]
FinishReason = Literal[
    "stop",
    "length",
    "content_filter",
    "tool_calls",
    "function_call",
    "error",
    "other",
]
ErrorCode = Literal[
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
]


class ReportModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class PromptTokensDetails(TypedDict, total=False):
    cached_tokens: NonNegativeInt
    audio_tokens: NonNegativeInt


class CompletionTokensDetails(TypedDict, total=False):
    audio_tokens: NonNegativeInt
    reasoning_tokens: NonNegativeInt
    accepted_prediction_tokens: NonNegativeInt
    rejected_prediction_tokens: NonNegativeInt


class UsageAdditionalFields(TypedDict, total=False):
    prompt_tokens_details: PromptTokensDetails
    completion_tokens_details: CompletionTokensDetails


class RouteReport(ReportModel):
    provider: NonBlank
    model: NonBlank


class ImplementationReport(ReportModel):
    freelm_version: NonBlank
    provider_adapter: NonBlank
    provider_adapter_contract_version: NonBlank
    request_format_version: NonBlank
    fingerprint_schema_version: NonBlank
    prompt_format_contract_version: NonBlank


class IdentityReport(ReportModel):
    requested_provider: NonBlank
    requested_model: NonBlank
    response_provider: NonBlank | None = None
    raw_model: NonBlank | None = None
    canonical_model_id: NonBlank | None = None
    verified: bool = False
    raw_model_matches_requested: bool | None = None
    identity_source: Literal[
        "configured_identity_catalog",
        "provider_response",
        "unknown",
    ] | None = None
    reasons: tuple[NonBlank, ...] = ()

    @model_validator(mode="after")
    def validate_identity_consistency(self):
        if self.verified:
            if self.reasons:
                raise ValueError("verified identity must not carry failure reasons")
            if self.response_provider is None or self.raw_model is None:
                raise ValueError("verified identity requires provider and model")
            if self.canonical_model_id is None:
                raise ValueError("verified identity requires a canonical model")
            if self.response_provider != self.requested_provider:
                raise ValueError("verified identity provider must match request")
            if self.raw_model_matches_requested is None:
                raise ValueError("verified identity requires raw model comparison")
            if self.raw_model_matches_requested != (
                self.raw_model == self.requested_model
            ):
                raise ValueError(
                    "verified identity raw model comparison contradicts models"
                )
            if self.identity_source != "configured_identity_catalog":
                raise ValueError(
                    "verified identity requires fixed configured catalog provenance"
                )
        else:
            if not self.reasons:
                raise ValueError("unverified identity requires diagnostic reasons")
            if self.identity_source == "configured_identity_catalog":
                raise ValueError(
                    "unverified identity cannot claim configured catalog confirmation"
                )
        return self


class UsageReport(ReportModel):
    status: Literal["complete", "partial", "unavailable", "invalid"]
    prompt_tokens: NonNegativeInt | None = None
    completion_tokens: NonNegativeInt | None = None
    total_tokens: NonNegativeInt | None = None
    source: Literal["provider_response", "unavailable", "invalid"]
    additional_fields: UsageAdditionalFields = Field(default_factory=dict)
    reasons: tuple[NonBlank, ...] = ()

    @model_validator(mode="after")
    def validate_usage_consistency(self):
        values = (
            ("prompt_tokens", self.prompt_tokens),
            ("completion_tokens", self.completion_tokens),
            ("total_tokens", self.total_tokens),
        )
        if self.status == "complete":
            if self.source != "provider_response":
                raise ValueError(
                    "complete usage must originate from provider_response"
                )
            if any(value is None for _, value in values):
                raise ValueError("complete usage requires all token counts")
            if self.total_tokens != (
                self.prompt_tokens + self.completion_tokens
            ):
                raise ValueError("complete usage total must equal prompt plus completion")
            if self.reasons:
                raise ValueError("complete usage must not carry failure reasons")
        elif self.status == "partial":
            if self.source != "provider_response":
                raise ValueError(
                    "partial usage must originate from provider_response"
                )
            if all(value is None for _, value in values):
                raise ValueError("partial usage requires at least one token count")
            if all(value is not None for _, value in values):
                raise ValueError("partial usage requires a missing token count")
            if not self.reasons:
                raise ValueError("partial usage requires missing-field reasons")
            for name, value in values:
                if value is None and f"{name}_missing" not in self.reasons:
                    raise ValueError(f"partial usage is missing {name}_missing reason")
            if self.total_tokens is not None and (
                (self.prompt_tokens is not None
                 and self.total_tokens < self.prompt_tokens)
                or (self.completion_tokens is not None
                    and self.total_tokens < self.completion_tokens)
            ):
                raise ValueError("partial usage total is inconsistent")
        elif self.status == "unavailable":
            if self.source != "unavailable":
                raise ValueError("unavailable usage must use unavailable source")
            if any(value is not None for _, value in values):
                raise ValueError("unavailable usage must not carry token counts")
            if not self.reasons:
                raise ValueError("unavailable usage requires reasons")
        else:
            if self.source not in ("provider_response", "invalid"):
                raise ValueError("invalid usage requires provider or invalid source")
            if not self.reasons:
                raise ValueError("invalid usage requires diagnostic reasons")
            if (self.source == "provider_response"
                    and all(value is not None for _, value in values)
                    and self.total_tokens == (
                        self.prompt_tokens + self.completion_tokens
                    )):
                raise ValueError(
                    "consistent provider usage cannot be marked invalid without a defect"
                )
        return self


class ProbeCaseReport(ReportModel):
    case_id: NonBlank
    description: NonBlank
    system: NonBlank
    prompt: NonBlank
    max_tokens: PositiveInt
    status: Literal[
        "completed",
        "identity_unverified",
        "usage_partial",
        "usage_unavailable",
        "usage_invalid",
        "empty_response",
        "provider_error",
    ]
    reasons: tuple[NonBlank, ...] = ()
    provider_status: NonBlank
    http_status: NonNegativeInt | None = None
    latency_ms: Annotated[float, Field(ge=0, allow_inf_nan=False)] | None = None
    finish_reason: FinishReason | None = None
    identity: IdentityReport
    usage: UsageReport
    response_chars: NonNegativeInt = 0
    error_code: ErrorCode | None = None

    @model_validator(mode="after")
    def validate_probe_semantics(self):
        if self.max_tokens != OUTPUT_CAP_TOKENS:
            raise ValueError("probe max_tokens must equal the fixed output cap")
        if self.status == "completed":
            if not self.identity.verified:
                raise ValueError("completed probe requires verified identity")
            if self.usage.status != "complete":
                raise ValueError("completed probe requires complete usage")
            if self.error_code is not None or self.reasons:
                raise ValueError("completed probe must not carry failure markers")
            if self.response_chars <= 0:
                raise ValueError("completed probe requires nonempty response")
        elif self.status == "identity_unverified":
            if self.identity.verified:
                raise ValueError("identity_unverified probe contradicts identity")
            if self.error_code is not None:
                raise ValueError("identity_unverified probe is not a provider error")
            if self.reasons != self.identity.reasons:
                raise ValueError("probe identity reasons must match identity report")
            if self.response_chars <= 0:
                raise ValueError("identity_unverified probe requires response text")
        elif self.status in ("usage_partial", "usage_unavailable", "usage_invalid"):
            expected_usage = {
                "usage_partial": "partial",
                "usage_unavailable": "unavailable",
                "usage_invalid": "invalid",
            }[self.status]
            if not self.identity.verified:
                raise ValueError("usage diagnostic probe requires verified identity")
            if self.usage.status != expected_usage:
                raise ValueError("probe usage status contradicts usage report")
            if self.error_code is not None:
                raise ValueError("usage diagnostic probe is not a provider error")
            if self.reasons[:1] != (self.status,):
                raise ValueError("usage diagnostic probe requires matching reason")
            if self.response_chars <= 0:
                raise ValueError("usage diagnostic probe requires response text")
        elif self.status == "empty_response":
            if "empty_response" not in self.reasons:
                raise ValueError("empty_response requires diagnostic reason")
        else:
            if (self.error_code is None or self.identity.verified
                    or self.usage.status != "unavailable"
                    or self.response_chars != 0):
                raise ValueError("provider_error probe has inconsistent diagnostics")
        return self


class CalibrationMeasurement(ReportModel):
    case_id: NonBlank
    system_utf8_bytes: NonNegativeInt
    prompt_utf8_bytes: NonNegativeInt
    local_estimate_tokens: NonNegativeInt
    prompt_tokens: NonNegativeInt | None = None
    difference_tokens: int | None = None
    status: Literal[
        "measured",
        "usage_partial",
        "usage_unavailable",
        "usage_invalid",
        "probe_failed",
    ]
    reason: NonBlank | None = None

    @model_validator(mode="after")
    def validate_measurement_consistency(self):
        if self.status == "measured":
            if self.prompt_tokens is None or self.prompt_tokens <= 0:
                raise ValueError("measured case requires positive prompt tokens")
            if self.difference_tokens is None:
                raise ValueError("measured case requires a token difference")
            if self.difference_tokens != (
                self.prompt_tokens - self.local_estimate_tokens
            ):
                raise ValueError("measurement difference must match token counts")
            if self.reason is not None:
                raise ValueError("measured case must not carry a failure reason")
        else:
            if self.prompt_tokens is not None or self.difference_tokens is not None:
                raise ValueError(
                    "diagnostic calibration case must not carry measured tokens"
                )
            if self.reason is None:
                raise ValueError("diagnostic calibration case requires a reason")
        return self


class CalibrationReport(ReportModel):
    status: Literal[
        "measured",
        "insufficient_measurements",
        "identity_unverified",
        "fingerprint_mismatch",
        "probe_failures",
    ]
    measurements: tuple[CalibrationMeasurement, ...]
    valid_measurements: NonNegativeInt
    case_count: PositiveInt
    allowance_tokens: NonNegativeInt | None = None
    source: NonBlank | None = None
    observed_at: datetime
    configuration_fingerprint: NonBlank
    probe_suite_version: NonBlank

    @model_validator(mode="after")
    def validate_calibration_consistency(self):
        if self.probe_suite_version != probe_suite_version():
            raise ValueError("calibration probe suite version must match fixed suite")
        if self.case_count != len(PROBE_CASES):
            raise ValueError("calibration case_count must match fixed probe suite")
        measured_count = sum(
            item.status == "measured" for item in self.measurements
        )
        if self.valid_measurements != measured_count:
            raise ValueError(
                "valid_measurements must equal the measured case count"
            )
        if self.valid_measurements > self.case_count:
            raise ValueError("valid_measurements must not exceed case_count")
        if len(self.measurements) > self.case_count:
            raise ValueError("measurements must not exceed case_count")
        if self.status == "measured":
            if (self.allowance_tokens is None
                    or self.source != CALIBRATION_SOURCE):
                raise ValueError(
                    "measured calibration requires allowance and fixed source"
                )
            if (self.valid_measurements != self.case_count
                    or len(self.measurements) != self.case_count
                    or measured_count != self.case_count):
                raise ValueError(
                    "measured calibration requires every case to be measured"
                )
        elif self.allowance_tokens is not None or self.source is not None:
            raise ValueError("incomplete calibration must not carry an allowance")
        return self


class OutputCapProbe(ReportModel):
    max_tokens: PositiveInt
    successful_cases: NonNegativeInt
    total_cases: PositiveInt
    proves_chat_completion_at_cap: bool
    proves_max_output: Literal[False] = False
    max_output_tokens_not_inferred: Literal[True] = True

    @model_validator(mode="after")
    def validate_output_cap_consistency(self):
        if self.max_tokens != OUTPUT_CAP_TOKENS:
            raise ValueError("output cap probe must use the fixed output cap")
        if self.successful_cases > self.total_cases:
            raise ValueError("successful_cases must not exceed total_cases")
        if (self.proves_chat_completion_at_cap
                and self.successful_cases != self.total_cases):
            raise ValueError(
                "output cap proof requires every probe case to succeed"
            )
        return self


class CapabilitiesReport(ReportModel):
    context_window: PositiveInt | None = None
    max_output_tokens: PositiveInt | None = None
    source: CapabilityProvenance | None = None
    evidence_kind: CapabilityProvenance
    context_window_provenance: CapabilityProvenance
    max_output_tokens_provenance: CapabilityProvenance
    unknown: tuple[NonBlank, ...] = ()
    output_cap_probe: OutputCapProbe

    @model_validator(mode="after")
    def validate_provenance_values(self):
        if self.context_window is None:
            if self.context_window_provenance != "unknown":
                raise ValueError("missing context_window must have unknown provenance")
        elif self.context_window_provenance == "unknown":
            raise ValueError(
                "present context_window cannot have unknown provenance"
            )
        elif self.context_window_provenance != self.evidence_kind:
            raise ValueError(
                "present context_window provenance must match evidence_kind"
            )
        if self.max_output_tokens is None:
            if self.max_output_tokens_provenance != "unknown":
                raise ValueError(
                    "missing max_output_tokens must have unknown provenance"
                )
        elif self.max_output_tokens_provenance == "unknown":
            raise ValueError(
                "present max_output_tokens cannot have unknown provenance"
            )
        elif self.max_output_tokens_provenance != self.evidence_kind:
            raise ValueError(
                "present max_output_tokens provenance must match evidence_kind"
            )
        if self.evidence_kind == "unknown":
            if (self.context_window is not None
                    or self.max_output_tokens is not None):
                raise ValueError(
                    "unknown capability evidence must not carry capability values"
                )
            if self.source not in (None, "unknown"):
                raise ValueError(
                    "unknown capability evidence may omit source or use unknown"
                )
        else:
            if self.source != self.evidence_kind:
                raise ValueError(
                    "known capability evidence requires source matching evidence_kind"
                )
            if (self.context_window is None
                    and self.max_output_tokens is None):
                raise ValueError(
                    "known capability evidence requires a capability value"
                )
        expected_unknown = tuple(
            name for name, value in (
                ("context_window", self.context_window),
                ("max_output_tokens", self.max_output_tokens),
            ) if value is None
        )
        if self.unknown != expected_unknown:
            raise ValueError("unknown capability names must match missing values")
        return self

    @property
    def context_window_status(self):
        """Compatibility alias for the per-field provenance."""
        return self.context_window_provenance

    @property
    def max_output_tokens_status(self):
        """Compatibility alias for the per-field provenance."""
        return self.max_output_tokens_provenance


class UsageSummary(ReportModel):
    status: Literal["complete", "partial", "mixed", "unavailable", "invalid"]
    cases_with_prompt_usage: NonNegativeInt
    cases_with_complete_usage: NonNegativeInt
    total_cases: PositiveInt


class ReportedIdentityPreview(ReportModel):
    provider: NonBlank
    model: NonBlank
    canonical_id: NonBlank
    evidence_kind: Literal["live_verified"] = "live_verified"
    source: NonBlank
    observed_at: datetime
    configuration_fingerprint: NonBlank
    probe_suite_version: NonBlank

    @model_validator(mode="after")
    def validate_generated_source(self):
        if self.source != IDENTITY_SOURCE:
            raise ValueError("reported identity source must be fixed generated label")
        return self


class InputCalibrationPreview(ReportModel):
    allowance_tokens: NonNegativeInt
    source: NonBlank
    observed_at: datetime
    configuration_fingerprint: NonBlank
    probe_suite_version: NonBlank

    @model_validator(mode="after")
    def validate_generated_source(self):
        if self.source != CALIBRATION_SOURCE:
            raise ValueError("input calibration source must be fixed generated label")
        return self


class ManualImportReport(ReportModel):
    status: Literal["ready_for_review", "incomplete", "invalid"]
    reported_identity: ReportedIdentityPreview | None = None
    input_calibration: InputCalibrationPreview | None = None
    context_window: PositiveInt | None = None
    max_output_tokens: PositiveInt | None = None
    capability_source: CapabilityProvenance | None = None
    notes: tuple[NonBlank, ...] = ()

    @model_validator(mode="after")
    def validate_manual_import_consistency(self):
        if self.status == "ready_for_review":
            if self.reported_identity is None or self.input_calibration is None:
                raise ValueError(
                    "ready_for_review requires identity and calibration evidence"
                )
        elif self.input_calibration is not None:
            raise ValueError(
                "non-ready manual import must not carry positive calibration"
            )
        return self


class QualificationReport(ReportModel):
    schema_version: Literal[2]
    probe_suite_version: NonBlank
    created_at: datetime
    route: RouteReport
    fingerprint: NonBlank
    fingerprint_after: NonBlank | None = None
    fingerprint_valid: bool
    implementation: ImplementationReport
    identity: IdentityReport
    usage: UsageSummary
    calibration: CalibrationReport
    capabilities: CapabilitiesReport
    probes: tuple[ProbeCaseReport, ...]
    manual_import: ManualImportReport
    result: Literal["pending_manual_review", "incomplete", "invalid"]
    activation: Literal["not_performed"]

    @model_validator(mode="after")
    def validate_cross_field_evidence(self):
        if self.probe_suite_version != probe_suite_version():
            raise ValueError("report probe suite version must match fixed suite")
        if self.identity.requested_provider != self.route.provider:
            raise ValueError("identity requested_provider must match route")
        if self.identity.requested_model != self.route.model:
            raise ValueError("identity requested_model must match route")
        observed_identity_sources = {
            probe.identity.identity_source for probe in self.probes
        }
        if self.identity.verified:
            expected_identity_source = "configured_identity_catalog"
        elif "provider_response" in observed_identity_sources:
            expected_identity_source = "provider_response"
        elif "unknown" in observed_identity_sources:
            expected_identity_source = "unknown"
        else:
            expected_identity_source = None
        if self.identity.identity_source != expected_identity_source:
            raise ValueError(
                "summary identity source contradicts probe identity sources"
            )
        expected_fingerprint_valid = (
            self.fingerprint_after is not None
            and self.fingerprint_after == self.fingerprint
        )
        if self.fingerprint_valid != expected_fingerprint_valid:
            raise ValueError("fingerprint_valid contradicts fingerprint fields")
        if self.calibration.configuration_fingerprint != self.fingerprint:
            raise ValueError("calibration fingerprint must match report fingerprint")
        if self.calibration.probe_suite_version != self.probe_suite_version:
            raise ValueError("calibration probe suite version must match report")
        if self.calibration.observed_at != self.created_at:
            raise ValueError("calibration observed_at must match report created_at")
        if self.manual_import.capability_source != self.capabilities.source:
            raise ValueError("manual import capability source must match capabilities")

        cap_probe = self.capabilities.output_cap_probe
        completed_probes = sum(
            probe.status == "completed" for probe in self.probes
        )
        if (cap_probe.total_cases != max(len(self.probes), 1)
                or cap_probe.successful_cases != completed_probes):
            raise ValueError(
                "output cap probe counts must match completed probes"
            )
        if cap_probe.proves_chat_completion_at_cap != (
            bool(self.probes) and completed_probes == len(self.probes)
        ):
            raise ValueError(
                "output cap probe proof contradicts probe outcomes"
            )
        if len(self.probes) > len(PROBE_CASES):
            raise ValueError("report cannot exceed fixed probe suite count")
        canonical_case_ids = {case.case_id for case in PROBE_CASES}
        for index, probe in enumerate(self.probes):
            case = PROBE_CASES[index]
            if (probe.description != case.description
                    or probe.system != case.system
                    or probe.prompt != case.prompt
                    or probe.max_tokens != case.max_tokens):
                raise ValueError("probe must match fixed canonical suite case")
            if (probe.case_id != case.case_id
                    and probe.case_id in canonical_case_ids):
                raise ValueError(
                    "probe case order must match fixed canonical suite"
                )
        if any(probe.max_tokens != cap_probe.max_tokens for probe in self.probes):
            raise ValueError("output cap probe max_tokens contradicts probes")

        case_ids = [probe.case_id for probe in self.probes]
        if len(case_ids) != len(set(case_ids)):
            raise ValueError("probe case identifiers must be unique")
        for probe in self.probes:
            if (probe.identity.requested_provider != self.route.provider
                    or probe.identity.requested_model != self.route.model):
                raise ValueError("probe identity request must match report route")

        probe_canonicals = {
            probe.identity.canonical_model_id for probe in self.probes
            if probe.identity.canonical_model_id is not None
        }
        if self.identity.verified:
            if not self.probes or not all(
                probe.identity.verified for probe in self.probes
            ):
                raise ValueError("verified summary requires verified probes")
            if len(probe_canonicals) != 1:
                raise ValueError("verified summary requires one canonical identity")
            if self.identity.canonical_model_id not in probe_canonicals:
                raise ValueError("summary canonical identity contradicts probes")
            if any(probe.identity.canonical_model_id
                   != self.identity.canonical_model_id for probe in self.probes):
                raise ValueError("verified probes must share canonical identity")
        else:
            if self.probes and all(
                probe.identity.verified for probe in self.probes
            ) and probe_canonicals and len(probe_canonicals) == 1:
                raise ValueError(
                    "consistent verified probes require verified summary"
                )
            if len(probe_canonicals) > 1 and (
                "canonical_identity_inconsistent" not in self.identity.reasons
            ):
                raise ValueError(
                    "mixed canonical identities require inconsistency reason"
                )
            if not self.probes and (
                "no_probe_observations" not in self.identity.reasons
            ):
                raise ValueError("empty probes require no_probe_observations reason")

        expected_total_cases = max(len(self.probes), 1)
        if self.usage.total_cases != expected_total_cases:
            raise ValueError("usage total_cases must match probe count")
        expected_prompt_cases = sum(
            probe.usage.prompt_tokens is not None for probe in self.probes
        )
        expected_complete_cases = sum(
            probe.usage.status == "complete" for probe in self.probes
        )
        if self.usage.cases_with_prompt_usage != expected_prompt_cases:
            raise ValueError("usage prompt case count contradicts probes")
        if self.usage.cases_with_complete_usage != expected_complete_cases:
            raise ValueError("usage complete case count contradicts probes")
        statuses = [probe.usage.status for probe in self.probes]
        if not statuses:
            expected_usage_status = "unavailable"
        elif all(item == "complete" for item in statuses):
            expected_usage_status = "complete"
        elif all(item == "unavailable" for item in statuses):
            expected_usage_status = "unavailable"
        elif all(item == "invalid" for item in statuses):
            expected_usage_status = "invalid"
        elif all(item in ("complete", "partial") for item in statuses):
            expected_usage_status = "partial"
        else:
            expected_usage_status = "mixed"
        if self.usage.status != expected_usage_status:
            raise ValueError("usage summary status contradicts probes")

        derivation = derive_calibration(
            PROBE_CASES,
            self.probes,
            identity_verified=self.identity.verified,
            identity_canonical_id=self.identity.canonical_model_id,
            fingerprint_valid=self.fingerprint_valid,
        )
        calibration = self.calibration
        if calibration.case_count != derivation.case_count:
            raise ValueError("calibration case_count must match fixed suite")
        if calibration.status != derivation.status:
            raise ValueError(
                "calibration status contradicts canonical suite and probes"
            )
        if calibration.valid_measurements != derivation.valid_measurements:
            raise ValueError("calibration valid_measurements contradicts probes")
        if calibration.allowance_tokens != derivation.allowance_tokens:
            raise ValueError(
                "calibration allowance contradicts canonical suite and probes"
            )
        if calibration.source != derivation.source:
            raise ValueError("calibration source contradicts calibration status")
        if len(calibration.measurements) != len(derivation.measurements):
            raise ValueError("calibration measurements must align with probes")
        for measurement, derived in zip(
            calibration.measurements, derivation.measurements, strict=True
        ):
            actual_values = (
                measurement.case_id,
                measurement.system_utf8_bytes,
                measurement.prompt_utf8_bytes,
                measurement.local_estimate_tokens,
                measurement.prompt_tokens,
                measurement.difference_tokens,
                measurement.status,
                measurement.reason,
            )
            derived_values = (
                derived.case_id,
                derived.system_utf8_bytes,
                derived.prompt_utf8_bytes,
                derived.local_estimate_tokens,
                derived.prompt_tokens,
                derived.difference_tokens,
                derived.status,
                derived.reason,
            )
            if actual_values != derived_values:
                raise ValueError(
                    "calibration measurement contradicts canonical suite and probe"
                )

        if self.result == "pending_manual_review":
            if (not self.fingerprint_valid
                    or not self.probes
                    or any(probe.status != "completed" for probe in self.probes)
                    or not self.identity.verified
                    or calibration.status != "measured"):
                raise ValueError(
                    "pending_manual_review requires complete valid evidence"
                )
        elif self.result == "invalid":
            if self.fingerprint_valid:
                raise ValueError("invalid result requires invalid fingerprint")
        else:
            if not self.fingerprint_valid:
                raise ValueError("incomplete result cannot have invalid fingerprint")
            if (self.probes
                    and all(probe.status == "completed" for probe in self.probes)
                    and self.identity.verified
                    and calibration.status == "measured"):
                raise ValueError(
                    "complete evidence cannot be reported as incomplete"
                )

        manual = self.manual_import
        expected_manual_status = {
            "invalid": "invalid",
            "pending_manual_review": "ready_for_review",
            "incomplete": "incomplete",
        }[self.result]
        if manual.status != expected_manual_status:
            raise ValueError("manual import status contradicts report result")
        has_import_identity = bool(self.probes and self.identity.verified)
        if has_import_identity != (manual.reported_identity is not None):
            raise ValueError("manual import identity presence contradicts identity")
        if manual.reported_identity is not None:
            first = self.probes[0].identity
            preview = manual.reported_identity
            if (preview.provider != first.response_provider
                    or preview.model != first.raw_model
                    or preview.canonical_id != self.identity.canonical_model_id
                    or preview.observed_at != calibration.observed_at
                    or preview.configuration_fingerprint != self.fingerprint
                    or preview.probe_suite_version != self.probe_suite_version):
                raise ValueError("manual import identity preview contradicts report")
        has_input_calibration = calibration.status == "measured"
        if has_input_calibration != (manual.input_calibration is not None):
            raise ValueError(
                "manual import calibration presence contradicts calibration"
            )
        if manual.input_calibration is not None:
            preview = manual.input_calibration
            if (preview.allowance_tokens != calibration.allowance_tokens
                    or preview.source != calibration.source
                    or preview.observed_at != calibration.observed_at
                    or preview.configuration_fingerprint != self.fingerprint
                    or preview.probe_suite_version != self.probe_suite_version):
                raise ValueError(
                    "manual import calibration preview contradicts calibration"
                )
        if (manual.context_window != self.capabilities.context_window
                or manual.max_output_tokens != self.capabilities.max_output_tokens):
            raise ValueError("manual import capabilities contradict capabilities")
        return self
