
from dataclasses import dataclass
from datetime import date, datetime
import math

from typing import Annotated, Literal, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator


from pydantic_settings import BaseSettings, SettingsConfigDict

from . import fingerprint as route_fingerprint


NonBlank = Annotated[str, StringConstraints(strict=True, min_length=1, pattern=r"\S")]


def _parse_timestamp(value):
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError("timestamp must not be blank")
        try:
            return datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError("timestamp must be an ISO-8601 datetime") from exc
    raise ValueError("timestamp must be a datetime or ISO-8601 string")


class ModelIdentityEntry(BaseModel):
    """Explicit route alias evidence; never infer identity from provider names."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    provider: NonBlank
    model: NonBlank
    canonical_id: NonBlank
    source: NonBlank


class ModelCapabilities(BaseModel):
    """Legacy canonical-keyed capacity record retained for internal budget tests.

    ``Settings.model_capabilities`` remains only as a migration detector and
    rejects non-empty legacy configuration.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    canonical_model_id: NonBlank
    context_window: Annotated[int, Field(gt=0)] | None = None
    max_output_tokens: Annotated[int, Field(gt=0)] | None = None
    source: NonBlank
    tokenizer: NonBlank | None = None
    estimation_source: NonBlank | None = None
    framing_tokens: Annotated[int, Field(ge=0)] = 0

    @model_validator(mode="after")
    def validate_limits(self):
        if (self.context_window is not None and self.max_output_tokens is not None
                and self.max_output_tokens > self.context_window):
            raise ValueError("output limit exceeds context window")
        return self


class ReportedIdentityEvidence(BaseModel):
    """Route-scoped report of an alias seen from or documented for a route."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    provider: NonBlank
    model: NonBlank
    evidence_kind: Literal["documented", "historical_local_observation", "live_verified"]
    source: NonBlank
    observed_at: datetime | None = None
    configuration_fingerprint: NonBlank | None = None
    probe_suite_version: NonBlank | None = None

    @field_validator("observed_at", mode="before")
    @classmethod
    def parse_observed_at(cls, value):
        return None if value is None else _parse_timestamp(value)

    @model_validator(mode="after")
    def validate_required_metadata(self):
        if self.evidence_kind == "historical_local_observation" and self.observed_at is None:
            raise ValueError("historical_local_observation evidence requires observed_at")
        if self.evidence_kind == "live_verified":
            missing = [name for name in (
                "observed_at", "configuration_fingerprint", "probe_suite_version"
            ) if getattr(self, name) is None]
            if missing:
                raise ValueError("live_verified evidence requires " + ", ".join(missing))
        return self


class InputCalibrationEvidence(BaseModel):
    """Operator-supplied empirical input allowance for a route; never defaulted."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    allowance_tokens: Annotated[int, Field(ge=0)]
    source: NonBlank
    observed_at: datetime
    configuration_fingerprint: NonBlank
    probe_suite_version: NonBlank

    @field_validator("observed_at", mode="before")
    @classmethod
    def parse_observed_at(cls, value):
        return _parse_timestamp(value)


class ModelRouteCapabilities(BaseModel):
    """Route-keyed capability and identity/calibration evidence entry.

    Partial entries may be loaded for diagnostics, but qualification requires
    both limits, live-verified identity evidence and input calibration.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    provider: NonBlank
    model: NonBlank
    context_window: Annotated[int, Field(gt=0)] | None = None
    max_output_tokens: Annotated[int, Field(gt=0)] | None = None
    source: NonBlank
    reported_identities: tuple[ReportedIdentityEvidence, ...] = ()
    input_calibration: InputCalibrationEvidence | None = None

    @field_validator("reported_identities", mode="before")
    @classmethod
    def tuple_identities(cls, value):
        if isinstance(value, list):
            return tuple(value)
        return value

    @model_validator(mode="after")
    def validate_route_capabilities(self):
        if (self.context_window is not None and self.max_output_tokens is not None
                and self.max_output_tokens > self.context_window):
            raise ValueError("output limit exceeds context window")
        aliases = [(item.provider, item.model) for item in self.reported_identities]
        if len(aliases) != len(set(aliases)):
            raise ValueError("duplicate reported identity alias within route")
        return self


class CapabilityRating(BaseModel):
    """Operator-supplied evidence, not an automatically verified benchmark."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    canonical_id: NonBlank
    task_type: NonBlank
    value: float
    higher_is_better: bool
    methodology: NonBlank
    scale: NonBlank
    source: NonBlank
    observed_on: date

    @field_validator("value")
    @classmethod
    def finite_value(cls, value):
        if not math.isfinite(value):
            raise ValueError("rating must be finite")
        return value


@dataclass(frozen=True)
class ModelRoute:
    provider: str
    model: str
    key_name: str | None = None
    account_id_key: str | None = None
    keyless: bool = False
    dynamic: bool = False


@dataclass(frozen=True)
class ModelSlot:
    name: str
    routes: tuple[ModelRoute, ...]

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("slot name must be a nonblank string")

    @property
    def provider(self):
        return self.routes[0].provider

    @property
    def model(self):
        return self.routes[0].model

    @property
    def key_name(self):
        return self.routes[0].key_name


@dataclass(frozen=True)
class RouteQualification:
    route: ModelRoute
    qualified: bool
    canonical_id: str | None = None
    reasons: tuple[str, ...] = ()

    @property
    def failure_reasons(self):
        return self.reasons


@dataclass(frozen=True)
class SlotAssignment:
    slot: str
    route: ModelRoute
    canonical_id: str


@dataclass(frozen=True)
class ReadinessStatus:
    admission_ready: bool
    complete_ready: bool
    validated_slots: tuple[str, ...]
    missing_slots: tuple[str, ...]
    assignments: tuple[SlotAssignment, ...]
    reason: str | None = None
    details: tuple[str, ...] = ()

    @property
    def selected_assignments(self):
        return self.assignments

    @property
    def failure_reason(self):
        return self.reason


ReadinessResult = ReadinessStatus


def match_distinct_canonical_identities(
    slot_names: Sequence[str],
    candidates_by_slot: Mapping[str, Sequence[tuple[str, ModelRoute]]],
) -> tuple[SlotAssignment, ...]:
    """Deterministically assign distinct canonical IDs to participant slots.

    Priority maximizes the number of assigned slots, then earlier slots in
    configured participant order, then earlier candidate routes/canonical IDs
    in configured route order.  Candidate lists should already be limited to
    eligible routes; repeated canonical IDs in one slot keep the first route.
    """
    names = tuple(slot_names)
    options: dict[str, tuple[tuple[str, ModelRoute], ...]] = {}
    for name in names:
        seen = set()
        selected = []
        for canonical_id, route in candidates_by_slot.get(name, ()):
            if canonical_id in seen:
                continue
            seen.add(canonical_id)
            selected.append((canonical_id, route))
        options[name] = tuple(selected)

    best_assignment: dict[str, tuple[int, str, ModelRoute]] | None = None
    best_score = None
    current: dict[str, tuple[int, str, ModelRoute]] = {}

    def visit(position, used):
        nonlocal best_assignment, best_score
        if position == len(names):
            flags = tuple(1 if name in current else 0 for name in names)
            choices = tuple(-current[name][0] if name in current else 0 for name in names)
            score = (len(current), flags, choices)
            if best_score is None or score > best_score:
                best_score = score
                best_assignment = dict(current)
            return
        name = names[position]
        for index, (canonical_id, route) in enumerate(options[name]):
            if canonical_id in used:
                continue
            current[name] = (index, canonical_id, route)
            used.add(canonical_id)
            visit(position + 1, used)
            used.remove(canonical_id)
            del current[name]
        visit(position + 1, used)

    visit(0, set())
    selected = best_assignment or {}
    return tuple(
        SlotAssignment(slot=name, route=selected[name][2], canonical_id=selected[name][1])
        for name in names
        if name in selected
    )


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
    )

    database_url: str = "sqlite+aiosqlite:///./freeaicouncil.sqlite3"
    host: str = "127.0.0.1"
    port: int = 8000

    groq_api_key: str = ""
    openrouter_api_key: str = ""
    cloudflare_api_token: str = ""
    cloudflare_account_id: str = ""
    zai_api_key: str = ""
    kilo_api_key: str = ""

    # Evidence catalogs for collective execution; no invented model limits.
    # JSON environment values: MODEL_IDENTITY_CATALOG, MODEL_ROUTE_CAPABILITIES
    # and CAPABILITY_RATINGS.
    model_identity_catalog: tuple[ModelIdentityEntry, ...] = ()
    capability_ratings: tuple[CapabilityRating, ...] = ()
    # Legacy migration detector: only an empty value is accepted.
    model_capabilities: tuple[ModelCapabilities, ...] = ()
    model_route_capabilities: tuple[ModelRouteCapabilities, ...] = ()

    @model_validator(mode="after")
    def validate_collective_catalog(self):
        routes = [(e.provider, e.model) for e in self.model_identity_catalog]
        if len(routes) != len(set(routes)):
            raise ValueError("duplicate model identity route")
        ratings = [(e.canonical_id, e.task_type) for e in self.capability_ratings]
        if len(ratings) != len(set(ratings)):
            raise ValueError("duplicate capability rating")
        if self.model_capabilities:
            raise ValueError(
                "MODEL_CAPABILITIES is legacy and non-empty configuration is no longer "
                "supported; migrate route-keyed entries to MODEL_ROUTE_CAPABILITIES"
            )

        route_keys = [(e.provider, e.model) for e in self.model_route_capabilities]
        if len(route_keys) != len(set(route_keys)):
            raise ValueError("duplicate model route capability key")

        known_fixed = {}
        dynamic_routes = set()
        for slot in self.collective_participants:
            for route in slot.routes:
                key = (route.provider, route.model)
                if route.dynamic:
                    dynamic_routes.add(key)
                else:
                    known_fixed[key] = route

        catalog = {(e.provider, e.model): e for e in self.model_identity_catalog}
        for entry in self.model_route_capabilities:
            key = (entry.provider, entry.model)
            if key in dynamic_routes:
                raise ValueError(
                    f"model route capability entry for dynamic route "
                    f"{entry.provider}/{entry.model} is not allowed"
                )
            if key not in known_fixed:
                raise ValueError(
                    f"model route capability entry for unknown route "
                    f"{entry.provider}/{entry.model}"
                )
            requested = catalog.get(key)
            for alias in entry.reported_identities:
                resolved = catalog.get((alias.provider, alias.model))
                if resolved is None:
                    raise ValueError(
                        f"reported identity alias {alias.provider}/{alias.model} for route "
                        f"{entry.provider}/{entry.model} must resolve in MODEL_IDENTITY_CATALOG"
                    )
                if requested is None or resolved.canonical_id != requested.canonical_id:
                    raise ValueError(
                        f"reported identity alias {alias.provider}/{alias.model} must map to "
                        f"the same canonical_id as requested route {entry.provider}/{entry.model}"
                    )
        return self

    @property
    def collective_participants(self):
        """Four equal logical slots; former judge routes belong to participant D."""
        return tuple(self.experts) + (ModelSlot("participant_d", self.judge.routes),)

    expert_min_success: int = Field(default=2, ge=2, le=3)
    max_active_councils: int = Field(default=2, ge=1)
    max_ai_calls: int = Field(default=6, ge=1)

    expert_budget: float = 60.0
    judge_budget: float = 90.0
    council_budget: float = 180.0
    shutdown_grace: float = 10.0

    token_budget: int = Field(default=200000, gt=0)
    generation_token_budget: int = Field(default=60000, ge=0)
    review_token_budget: int = Field(default=100000, ge=0)
    synthesis_token_budget: int = Field(default=80000, ge=0)
    synthesis_token_reserve: int = Field(default=40000, ge=0)
    token_safety_margin: int = Field(default=128, ge=0)
    generation_output_tokens: int = Field(default=512, gt=0)
    review_output_tokens: int = Field(default=2048, gt=0)
    synthesis_output_tokens: int = Field(default=4096, gt=0)

    max_answer_chars: int = 20000
    max_judge_context_chars: int = 60000

    @model_validator(mode="after")
    def validate_db(self):
        if not self.database_url.startswith("sqlite+aiosqlite:///"):
            raise ValueError("DATABASE_URL must use sqlite+aiosqlite")
        if self.synthesis_token_reserve > min(self.token_budget,self.synthesis_token_budget):
            raise ValueError('synthesis token reserve exceeds budget')
        return self

    @property
    def experts(self):
        return [
            ModelSlot(
                "groq_expert",
                (
                    ModelRoute("groq", "openai/gpt-oss-20b", "groq_api_key"),
                    ModelRoute(
                        "openrouter",
                        "google/gemma-4-31b-it:free",
                        "openrouter_api_key",
                    ),
                ),
            ),
            ModelSlot(
                "cloudflare_expert",
                (
                    ModelRoute(
                        "cloudflare",
                        "@cf/openai/gpt-oss-120b",
                        "cloudflare_api_token",
                        "cloudflare_account_id",
                    ),
                    ModelRoute(
                        "kilo",
                        "kilo-auto/free",
                        "kilo_api_key",
                        keyless=True,
                        dynamic=True,
                    ),
                ),
            ),
            ModelSlot(
                "zai_expert",
                (
                    ModelRoute("zai", "glm-4.7-flash", "zai_api_key"),
                    ModelRoute(
                        "openrouter",
                        "google/gemma-4-26b-a4b-it:free",
                        "openrouter_api_key",
                    ),
                ),
            ),
        ]

    @property
    def judge(self):
        return ModelSlot(
            "judge",
            (
                ModelRoute(
                    "openrouter",
                    "google/gemma-4-31b-it:free",
                    "openrouter_api_key",
                ),
                ModelRoute(
                    "groq",
                    "openai/gpt-oss-120b",
                    "groq_api_key",
                ),
            ),
        )

    def route_available(self, route):
        if route.provider == "kilo" and route.keyless:
            return True

        if not route.key_name:
            return False

        if not getattr(self, route.key_name, ""):
            return False

        if route.account_id_key:
            return bool(getattr(self, route.account_id_key, ""))

        return True

    def available_routes(self, slot):
        return tuple(
            route for route in slot.routes
            if self.route_available(route)
        )

    def key_for(self, slot):
        route = slot.routes[0]
        return getattr(self, route.key_name, "") if route.key_name else ""

    @property
    def maximum_stage_output_tokens(self):
        return max(
            self.generation_output_tokens,
            self.review_output_tokens,
            self.synthesis_output_tokens,
        )

    def route_capability_for(self, provider, model):
        for capability in self.model_route_capabilities:
            if (capability.provider, capability.model) == (provider, model):
                return capability
        return None

    def _catalog_identity(self, provider, model):
        matches = [
            entry for entry in self.model_identity_catalog
            if (entry.provider, entry.model) == (provider, model)
        ]
        if len(matches) != 1:
            return None
        entry = matches[0]
        if not isinstance(entry.canonical_id, str) or not entry.canonical_id.strip():
            return None
        if not isinstance(entry.source, str) or not entry.source.strip():
            return None
        return entry

    def confirmed_canonical_id(self, provider, model):
        entry = self._catalog_identity(provider, model)
        return entry.canonical_id if entry is not None else None

    def configuration_fingerprint_for(self, route):
        return route_fingerprint.derive_configuration_fingerprint(
            route.provider,
            route.model,
            route_parameters={
                "key_name": route.key_name,
                "account_id_key": route.account_id_key,
                "keyless": route.keyless,
                "dynamic": route.dynamic,
            },
        )

    def qualify_route(self, route):
        if route.dynamic:
            return RouteQualification(
                route=route,
                qualified=False,
                canonical_id=None,
                reasons=("dynamic_route",),
            )

        failures = []
        if not self.route_available(route):
            failures.append("credentials_unavailable")

        requested = self._catalog_identity(route.provider, route.model)
        canonical = requested.canonical_id if requested is not None else None
        if canonical is None:
            failures.append("requested_identity_unconfirmed")

        current_fingerprint = None
        current_probe_suite = None
        try:
            current_fingerprint = self.configuration_fingerprint_for(route)
            current_probe_suite = route_fingerprint.current_probe_suite_version()
        except route_fingerprint.FingerprintUnavailable:
            failures.append("configuration_fingerprint_unavailable")

        capability = self.route_capability_for(route.provider, route.model)
        if capability is None:
            failures.append("capability_missing")
        else:
            if (capability.context_window is None
                    or capability.max_output_tokens is None
                    or type(capability.context_window) is not int
                    or capability.context_window <= 0
                    or type(capability.max_output_tokens) is not int
                    or capability.max_output_tokens <= 0
                    or capability.max_output_tokens > capability.context_window
                    or not isinstance(capability.source, str)
                    or not capability.source.strip()):
                failures.append("capability_incomplete")

            live_verified = False
            if current_fingerprint is not None and current_probe_suite is not None:
                for evidence in capability.reported_identities:
                    if evidence.evidence_kind != "live_verified":
                        continue
                    if (evidence.observed_at is None
                            or not isinstance(evidence.source, str)
                            or not evidence.source.strip()
                            or not isinstance(evidence.configuration_fingerprint, str)
                            or evidence.configuration_fingerprint != current_fingerprint
                            or not isinstance(evidence.probe_suite_version, str)
                            or evidence.probe_suite_version != current_probe_suite):
                        continue
                    alias_entry = self._catalog_identity(evidence.provider, evidence.model)
                    if alias_entry is None:
                        continue
                    if canonical is not None and alias_entry.canonical_id == canonical:
                        live_verified = True
                        break
            if not live_verified:
                failures.append("live_identity_unverified")

            calibration = capability.input_calibration
            if calibration is None:
                failures.append("calibration_missing")
            elif (type(calibration.allowance_tokens) is not int
                  or calibration.allowance_tokens < 0
                  or not isinstance(calibration.source, str)
                  or not calibration.source.strip()
                  or calibration.observed_at is None
                  or not isinstance(calibration.configuration_fingerprint, str)
                  or current_fingerprint is None
                  or calibration.configuration_fingerprint != current_fingerprint
                  or not isinstance(calibration.probe_suite_version, str)
                  or current_probe_suite is None
                  or calibration.probe_suite_version != current_probe_suite):
                failures.append("calibration_invalid")

            if (type(capability.max_output_tokens) is int
                    and capability.max_output_tokens < self.maximum_stage_output_tokens):
                failures.append("output_capacity_insufficient")

        return RouteQualification(
            route=route,
            qualified=not failures,
            canonical_id=canonical,
            reasons=tuple(failures),
        )

    def route_qualified(self, route):
        return self.qualify_route(route).qualified

    def is_route_qualified(self, route):
        return self.route_qualified(route)

    def qualified_candidates(self, slot):
        candidates = []
        seen = set()
        for route in slot.routes:
            result = self.qualify_route(route)
            if (result.qualified and result.canonical_id is not None
                    and result.canonical_id not in seen):
                seen.add(result.canonical_id)
                candidates.append((result.canonical_id, route))
        return tuple(candidates)

    def readiness_status(self):
        participants = self.collective_participants
        names = tuple(slot.name for slot in participants)
        credential_slots = tuple(
            slot.name for slot in participants
            if any(not route.dynamic and self.route_available(route)
                   for route in slot.routes)
        )
        candidates_by_slot = {}
        validated_slots = []
        details = []
        for slot in participants:
            candidates = self.qualified_candidates(slot)
            candidates_by_slot[slot.name] = candidates
            if candidates:
                validated_slots.append(slot.name)
            else:
                for route in slot.routes:
                    if route.dynamic:
                        continue
                    result = self.qualify_route(route)
                    for reason in result.reasons:
                        details.append(
                            f"{slot.name}:{route.provider}/{route.model}:{reason}"
                        )
        validated = tuple(validated_slots)
        missing = tuple(name for name in names if name not in validated)
        assignments = match_distinct_canonical_identities(
            names, candidates_by_slot
        )
        if len(credential_slots) < 3:
            return ReadinessStatus(
                admission_ready=False,
                complete_ready=False,
                validated_slots=validated,
                missing_slots=missing,
                assignments=assignments,
                reason="insufficient_provider_keys",
                details=tuple(details),
            )
        if len(validated) < 3:
            return ReadinessStatus(
                admission_ready=False,
                complete_ready=False,
                validated_slots=validated,
                missing_slots=missing,
                assignments=assignments,
                reason="insufficient_route_evidence",
                details=tuple(details),
            )
        if len(assignments) < 3:
            return ReadinessStatus(
                admission_ready=False,
                complete_ready=False,
                validated_slots=validated,
                missing_slots=missing,
                assignments=assignments,
                reason="canonical_identity_collision",
                details=tuple(details),
            )
        return ReadinessStatus(
            admission_ready=True,
            complete_ready=len(assignments) == 4,
            validated_slots=validated,
            missing_slots=missing,
            assignments=assignments,
            reason=None,
            details=tuple(details),
        )

    def readiness_result(self):
        return self.readiness_status()

    def evaluate_readiness(self):
        return self.readiness_status()

    def readiness(self):
        result = self.readiness_status()
        if not result.admission_ready:
            return False, result.reason
        return True, None
