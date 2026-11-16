from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field, model_validator
from dataclasses import dataclass

@dataclass(frozen=True)
class ModelSlot:
    name: str
    provider: str
    model: str
    key_name: str

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file='.env', extra='ignore')
    database_url: str = 'sqlite+aiosqlite:///./freeaicouncil.sqlite3'
    host: str = '127.0.0.1'
    port: int = 8000
    groq_api_key: str = ''
    openrouter_api_key: str = ''
    gemini_api_key: str = ''
    expert_min_success: int = Field(default=2, ge=2, le=3)
    max_active_councils: int = Field(default=2, ge=1)
    max_ai_calls: int = Field(default=6, ge=1)
    expert_budget: float = 60.0
    judge_budget: float = 90.0
    council_budget: float = 180.0
    shutdown_grace: float = 10.0
    max_answer_chars: int = 20000
    max_judge_context_chars: int = 60000

    @model_validator(mode='after')
    def validate_db(self):
        if not self.database_url.startswith('sqlite+aiosqlite:///'):
            raise ValueError('DATABASE_URL must use sqlite+aiosqlite')
        return self

    @property
    def experts(self):
        return [
            ModelSlot('groq_expert', 'groq', 'openai/gpt-oss-20b', 'groq_api_key'),
            ModelSlot('openrouter_expert', 'openrouter', 'qwen/qwen3-4b:free', 'openrouter_api_key'),
            ModelSlot('google_expert', 'google', 'gemini-2.5-flash', 'gemini_api_key'),
        ]

    @property
    def judge(self):
        return ModelSlot('judge', 'google', 'gemini-2.5-flash', 'gemini_api_key')

    def key_for(self, slot):
        return getattr(self, slot.key_name)

    def readiness(self):
        # Judge reuses Google route; at least threshold experts and judge must be configured.
        available = sum(bool(self.key_for(s)) for s in self.experts)
        judge = bool(self.key_for(self.judge))
        if available < self.expert_min_success:
            return False, 'insufficient_provider_keys'
        if not judge:
            return False, 'judge_provider_key_missing'
        return True, None
