"""Fixed FreeAICouncil configuration.

The model roster, gateway URL and model IDs are code, not user configuration.
Only the Tooken credential is secret and supplied by the environment.
"""
from dataclasses import dataclass
from typing import Annotated

from pydantic import Field, StringConstraints
from pydantic_settings import BaseSettings, SettingsConfigDict

NonBlank = Annotated[str, StringConstraints(strict=True, min_length=1, pattern=r"\S")]

TOOKEN_API_BASE = "https://tooken.club/v1"
TOOKEN_CHAT_PATH = "/chat/completions"

MODEL_DEEPSEEK = "deepseek-v4.1-flash-1214"
MODEL_CLAUDE = "claude-haiku-5-5"
MODEL_GPT = "gpt-6-luna"
MODEL_GLM = "glm-5.3"


@dataclass(frozen=True)
class ModelRoute:
    """The one Tooken model permanently assigned to a logical participant."""

    provider: str
    model: str
    key_name: str | None = "tooken_api_key"


@dataclass(frozen=True)
class ModelSlot:
    name: str
    routes: tuple[ModelRoute, ...]

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("slot name must be a nonblank string")
        if len(self.routes) != 1:
            raise ValueError("each participant must have exactly one fixed model")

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
class RouteAssignment:
    slot: str
    route: ModelRoute
    canonical_id: str


@dataclass(frozen=True)
class ReadinessStatus:
    admission_ready: bool
    complete_ready: bool
    validated_slots: tuple[str, ...]
    missing_slots: tuple[str, ...]
    assignments: tuple[RouteAssignment, ...]
    reason: str | None = None
    details: tuple[str, ...] = ()


def fixed_participants():
    """Return the immutable, final four-participant roster."""
    return (
        ModelSlot("expert_a", (ModelRoute("tooken", MODEL_DEEPSEEK, "tooken_api_key"),)),
        ModelSlot("expert_b", (ModelRoute("tooken", MODEL_CLAUDE, "tooken_api_key"),)),
        ModelSlot("expert_c", (ModelRoute("tooken", MODEL_GPT, "tooken_api_key"),)),
        ModelSlot("expert_d", (ModelRoute("tooken", MODEL_GLM, "tooken_api_key"),)),
    )


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "sqlite+aiosqlite:///./freeaicouncil.sqlite3"
    host: str = "127.0.0.1"
    port: int = 8000

    tooken_api_key: str = ""

    expert_min_success: int = Field(default=2, ge=2, le=3)
    max_active_councils: int = Field(default=2, ge=1)
    max_ai_calls: int = Field(default=4, ge=1)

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
    generation_output_tokens: int = Field(default=4096, gt=0)
    review_output_tokens: int = Field(default=4096, gt=0)
    synthesis_output_tokens: int = Field(default=4096, gt=0)

    max_answer_chars: int = 20000
    max_judge_context_chars: int = 60000

    @property
    def collective_participants(self):
        return fixed_participants()

    def readiness_status(self):
        participants = self.collective_participants
        if not self.tooken_api_key.strip():
            return ReadinessStatus(
                admission_ready=False,
                complete_ready=False,
                validated_slots=(),
                missing_slots=tuple(slot.name for slot in participants),
                assignments=(),
                reason="missing_api_key",
            )
        assignments = tuple(
            RouteAssignment(slot.name, slot.routes[0], slot.model)
            for slot in participants
        )
        names = tuple(slot.name for slot in participants)
        return ReadinessStatus(
            admission_ready=True,
            complete_ready=True,
            validated_slots=names,
            missing_slots=(),
            assignments=assignments,
        )

    def readiness(self):
        status = self.readiness_status()
        return status.admission_ready, status.reason
