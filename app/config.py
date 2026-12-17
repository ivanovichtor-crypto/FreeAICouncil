
from dataclasses import dataclass
from datetime import date
import math

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator


from pydantic_settings import BaseSettings, SettingsConfigDict


NonBlank = Annotated[str, StringConstraints(strict=True, min_length=1, pattern=r"\S")]


class ModelIdentityEntry(BaseModel):
    """Explicit route alias evidence; never infer identity from provider names."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    provider: NonBlank
    model: NonBlank
    canonical_id: NonBlank
    source: NonBlank


class ModelCapabilities(BaseModel):
    """Operator-supplied, evidenced limits; no inferred model defaults."""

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
    # JSON environment values: MODEL_IDENTITY_CATALOG and CAPABILITY_RATINGS.
    model_identity_catalog: tuple[ModelIdentityEntry, ...] = ()
    capability_ratings: tuple[CapabilityRating, ...] = ()
    model_capabilities: tuple[ModelCapabilities, ...] = ()

    @model_validator(mode="after")
    def validate_collective_catalog(self):
        routes = [(e.provider, e.model) for e in self.model_identity_catalog]
        if len(routes) != len(set(routes)):
            raise ValueError("duplicate model identity route")
        ratings = [(e.canonical_id, e.task_type) for e in self.capability_ratings]
        if len(ratings) != len(set(ratings)):
            raise ValueError("duplicate capability rating")
        capabilities = [e.canonical_model_id for e in self.model_capabilities]
        if len(capabilities) != len(set(capabilities)):
            raise ValueError("duplicate model capabilities")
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

    def readiness(self):
        if sum(bool(self.available_routes(slot)) for slot in self.collective_participants) < 3:
            return False, "insufficient_provider_keys"

        return True, None
