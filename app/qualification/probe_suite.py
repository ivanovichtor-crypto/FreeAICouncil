"""Versioned synthetic probes and shared calibration derivation.

Both the runner that creates qualification evidence and the strict report
validator that re-checks it use this single authoritative suite definition.
The fixed cases, generated provenance labels and pure derivation helpers here
are implementation code covered by the route fingerprint; observed provider
usage and configured capability/catalog values remain runtime evidence.
"""
from dataclasses import dataclass

from app import fingerprint as route_fingerprint
from app.budget import estimate_input


OUTPUT_CAP_TOKENS = 32
SYSTEM_PROMPT = (
    "You are a deterministic synthetic diagnostic endpoint. "
    "Follow the user's instruction exactly and do not ask questions."
)

# Fixed generated provenance labels.  Configured arbitrary source text is
# never copied into qualification reports.
LOCAL_ESTIMATE_SOURCE = (
    "Stage 6.8 local UTF-8 byte estimate; route calibration allowance excluded"
)
CALIBRATION_SOURCE = (
    "Stage 6.8 empirical max(provider prompt_tokens - local UTF-8 byte estimate); "
    "not a mathematical upper bound"
)
IDENTITY_SOURCE = "Stage 6.8 live qualification probe report"
IDENTITY_SOURCE_CONFIGURED_CATALOG = "configured_identity_catalog"
IDENTITY_SOURCE_PROVIDER_RESPONSE = "provider_response"
IDENTITY_SOURCE_UNKNOWN = "unknown"
IDENTITY_SOURCE_LABELS = frozenset({
    IDENTITY_SOURCE_CONFIGURED_CATALOG,
    IDENTITY_SOURCE_PROVIDER_RESPONSE,
    IDENTITY_SOURCE_UNKNOWN,
})

_USAGE_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens")


def _synthetic_block(count: int, label: str) -> str:
    return "\n".join(
        f"Synthetic {label} line {index:03d}: "
        "alpha beta gamma delta epsilon zeta eta theta."
        for index in range(1, count + 1)
    )


@dataclass(frozen=True)
class ProbeCase:
    case_id: str
    description: str
    system: str
    prompt: str
    max_tokens: int = OUTPUT_CAP_TOKENS

    def public(self):
        return {
            "case_id": self.case_id,
            "description": self.description,
            "system_chars": len(self.system),
            "prompt_chars": len(self.prompt),
            "max_tokens": self.max_tokens,
        }


PROBE_CASES = (
    ProbeCase(
        case_id="minimal_text",
        description="Minimal deterministic chat-completion probe.",
        system=SYSTEM_PROMPT,
        prompt="Reply with the single word READY.",
    ),
    ProbeCase(
        case_id="medium_text",
        description="Medium synthetic context probe.",
        system=SYSTEM_PROMPT,
        prompt=(
            "Read the synthetic block and reply with the single word MEDIUM.\n\n"
            + _synthetic_block(40, "medium")
        ),
    ),
    ProbeCase(
        case_id="larger_text",
        description="Larger synthetic context probe for input calibration.",
        system=SYSTEM_PROMPT,
        prompt=(
            "Read the synthetic block and reply with the single word LARGE.\n\n"
            + _synthetic_block(160, "large")
        ),
    ),
)


def probe_suite_version() -> str:
    """Use the single version already bound into the route fingerprint."""
    return route_fingerprint.current_probe_suite_version()


def probe_cases() -> tuple[ProbeCase, ...]:
    return PROBE_CASES


def probe_case(case_id: str) -> ProbeCase:
    for case in PROBE_CASES:
        if case.case_id == case_id:
            return case
    raise KeyError(case_id)


def suite_public() -> dict:
    return {
        "version": probe_suite_version(),
        "output_cap_tokens": OUTPUT_CAP_TOKENS,
        "cases": [case.public() for case in PROBE_CASES],
    }


def _first_reason(reasons, default):
    return reasons[0] if reasons else default


def measurement_outcome(probe):
    """Pure per-probe calibration outcome classification."""
    if probe.status in ("provider_error", "empty_response"):
        return "probe_failed", "probe_failed"
    if probe.status == "identity_unverified":
        return "probe_failed", "identity_unverified"
    usage = probe.usage
    if usage.source != "provider_response":
        return "usage_invalid", "usage_source_invalid"
    prompt = usage.prompt_tokens
    completion = usage.completion_tokens
    total = usage.total_tokens
    for name, value in zip(
        _USAGE_FIELDS, (prompt, completion, total), strict=True
    ):
        if value is not None and (type(value) is not int or value < 0):
            return "usage_invalid", f"{name}_invalid"
    if usage.status == "invalid":
        return "usage_invalid", _first_reason(usage.reasons, "usage_invalid")
    if total is not None and (
        (prompt is not None and total < prompt)
        or (completion is not None and total < completion)
    ):
        return "usage_invalid", "total_tokens_inconsistent"
    if prompt is None and completion is None and total is None:
        return "usage_unavailable", _first_reason(
            usage.reasons, "usage_unavailable"
        )
    if prompt is None or completion is None or total is None:
        if usage.status == "unavailable":
            return "usage_unavailable", _first_reason(
                usage.reasons, "usage_unavailable"
            )
        return "usage_partial", _first_reason(usage.reasons, "usage_partial")
    if usage.status != "complete":
        if usage.status == "partial":
            return "usage_partial", _first_reason(
                usage.reasons, "usage_partial"
            )
        return "usage_invalid", _first_reason(usage.reasons, "usage_invalid")
    if total != prompt + completion:
        return "usage_invalid", "total_tokens_mismatch"
    if prompt <= 0:
        return "usage_invalid", "prompt_tokens_not_positive"
    if probe.status != "completed":
        return "probe_failed", "probe_status_invalid"
    return "measured", None


@dataclass(frozen=True)
class DerivedMeasurement:
    case_id: str
    system_utf8_bytes: int
    prompt_utf8_bytes: int
    local_estimate_tokens: int
    prompt_tokens: int | None
    difference_tokens: int | None
    status: str
    reason: str | None


@dataclass(frozen=True)
class CalibrationDerivation:
    measurements: tuple[DerivedMeasurement, ...]
    valid_measurements: int
    case_count: int
    status: str
    allowance_tokens: int | None
    source: str | None


def derive_measurement(case: ProbeCase, observation) -> DerivedMeasurement:
    base = estimate_input(
        case.system,
        case.prompt,
        framing_tokens=0,
        source=LOCAL_ESTIMATE_SOURCE,
    )
    system_bytes = len(case.system.encode("utf-8"))
    prompt_bytes = len(case.prompt.encode("utf-8"))
    if observation.case_id != case.case_id:
        status, reason = "probe_failed", "probe_case_mismatch"
    else:
        status, reason = measurement_outcome(observation)
    actual = (
        observation.usage.prompt_tokens
        if status == "measured"
        else None
    )
    difference = actual - base.tokens if actual is not None else None
    return DerivedMeasurement(
        case_id=case.case_id,
        system_utf8_bytes=system_bytes,
        prompt_utf8_bytes=prompt_bytes,
        local_estimate_tokens=base.tokens,
        prompt_tokens=actual,
        difference_tokens=difference,
        status=status,
        reason=reason,
    )


def derive_calibration(
    expected_cases,
    observations,
    *,
    identity_verified,
    identity_canonical_id,
    fingerprint_valid,
) -> CalibrationDerivation:
    expected_cases = tuple(expected_cases)
    observations = tuple(observations)
    canonical_ids = {
        probe.identity.canonical_model_id for probe in observations
    }
    identity_consistent = (
        bool(observations)
        and identity_verified
        and all(probe.identity.verified for probe in observations)
        and canonical_ids == {identity_canonical_id}
        and identity_canonical_id is not None
    )
    measurements = tuple(
        derive_measurement(case, probe)
        for case, probe in zip(expected_cases, observations)
    )
    valid = sum(item.status == "measured" for item in measurements)
    well_formed = (
        len(observations) == len(expected_cases)
        and all(
            probe.case_id == case.case_id
            for case, probe in zip(expected_cases, observations, strict=True)
        )
    )
    if not fingerprint_valid:
        status = "fingerprint_mismatch"
    elif any(probe.status in ("provider_error", "empty_response")
             for probe in observations):
        status = "probe_failures"
    elif not observations or not well_formed:
        status = "insufficient_measurements"
    elif not identity_consistent:
        status = "identity_unverified"
    elif any(probe.status != "completed" for probe in observations):
        status = "insufficient_measurements"
    elif valid != len(expected_cases) or len(measurements) != len(expected_cases):
        status = "insufficient_measurements"
    else:
        status = "measured"

    allowance = None
    source = None
    if status == "measured":
        measured_differences = [
            item.difference_tokens for item in measurements
            if item.status == "measured" and item.difference_tokens is not None
        ]
        if measured_differences and len(measured_differences) == len(expected_cases):
            allowance = max(0, max(measured_differences))
            source = CALIBRATION_SOURCE
        else:
            status = "insufficient_measurements"
    return CalibrationDerivation(
        measurements=measurements,
        valid_measurements=valid,
        case_count=max(len(expected_cases), 1),
        status=status,
        allowance_tokens=allowance,
        source=source,
    )
