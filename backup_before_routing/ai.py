from dataclasses import dataclass
from typing import Protocol

@dataclass
class AIResult:
    text: str
    provider: str | None
    model: str | None

class AIError(Exception):
    def __init__(self, code='provider_error', message='AI provider request failed'):
        self.code=code; self.message=message
        super().__init__(message)

class AIClient(Protocol):
    async def generate(self, provider: str, model: str, api_key: str, system: str, prompt: str, max_tokens: int) -> AIResult: ...
    async def close(self) -> None: ...

class FreeLMClient:
    """Explicit single-provider freelm client; disables failover and hedging."""
    def __init__(self): self.clients={}
    async def generate(self, provider, model, api_key, system, prompt, max_tokens):
        try:
            import freelm
            from freelm import GoogleAIStudio, Groq, OpenRouter, AsyncFreeLLM
            cls={'groq':Groq, 'openrouter':OpenRouter, 'google':GoogleAIStudio}[provider]
            client=AsyncFreeLLM([cls(api_key)], strategy='priority', hedge=False, max_attempts=1, timeout=60)
            async with client:
                response=await client.chat([{'role':'system','content':system},{'role':'user','content':prompt}], model=model, max_tokens=max_tokens, temperature=0.2)
            text=(response.text or '').strip()
            if not text: raise AIError('empty_response','Provider returned an empty response')
            return AIResult(text, getattr(response,'provider',None), getattr(response,'model',None))
        except AIError: raise
        except Exception as exc:
            # Never propagate/log raw provider bodies or credentials.
            status=getattr(exc,'status',None)
            if status in (401,403): code='authentication_failed'
            elif status==429: code='rate_limited'
            elif isinstance(exc, (TimeoutError,)): code='timeout'
            else: code='provider_error'
            raise AIError(code, 'AI provider request failed') from None
    async def close(self): return None
