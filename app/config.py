
from dataclasses import dataclass

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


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

    expert_min_success: int = Field(default=2, ge=2, le=3)
    max_active_councils: int = Field(default=2, ge=1)
    max_ai_calls: int = Field(default=6, ge=1)

    expert_budget: float = 60.0
    judge_budget: float = 90.0
    council_budget: float = 180.0
    shutdown_grace: float = 10.0

    max_answer_chars: int = 20000
    max_judge_context_chars: int = 60000

    @model_validator(mode="after")
    def validate_db(self):
        if not self.database_url.startswith("sqlite+aiosqlite:///"):
            raise ValueError("DATABASE_URL must use sqlite+aiosqlite")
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
                        "@cf/openai/gpt-oss-20b",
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
        available_experts = sum(
            bool(self.available_routes(slot))
            for slot in self.experts
        )

        judge_available = bool(self.available_routes(self.judge))

        if available_experts < self.expert_min_success:
            return False, "insufficient_provider_keys"

        if not judge_available:
            return False, "judge_provider_unavailable"

        return True, None
