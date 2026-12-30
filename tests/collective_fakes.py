import asyncio
import json

from app.ai import AIError, AIResult
from app.config import MODEL_DEEPSEEK, Settings
from app.peer_review import REVIEW_SYSTEM, SYNTHESIS_SYSTEM


def configured(**kwargs):
    options = dict(_env_file=None, tooken_api_key="test")
    options.update(kwargs)
    return Settings(**options)


class CollectiveFake:
    """Deterministic protocol fake. No network, no credentials, no database."""

    def __init__(self):
        self.calls = []
        self.active = 0
        self.mode = "success"
        self.failures = {}
        self.scripts = {}
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.block_model = None
        self.finish_reason = "stop"

    def fail(self, model, error=None):
        self.failures.setdefault(model, []).append(
            error or AIError("provider_unavailable", "simulated failure", retryable=False)
        )

    async def generate(self, model, system, prompt, max_tokens):
        stage = ("peer_review" if system == REVIEW_SYSTEM
                 else "synthesis" if system == SYNTHESIS_SYSTEM else "generation")
        self.calls.append(dict(model=model, max_tokens=max_tokens, prompt=prompt, stage=stage))
        self.active += 1
        try:
            queue = self.scripts.get(model, [])
            if queue:
                error = queue.pop(0)
                if isinstance(error, BaseException):
                    raise error
            queue = self.failures.get(model)
            if queue:
                error = queue.pop(0) if len(queue) > 1 else queue[0]
                if isinstance(error, BaseException):
                    raise error
            if self.mode == "all_fail":
                raise AIError("provider_unavailable", "simulated failure", retryable=False)
            if self.block_model == model:
                self.entered.set()
                await self.release.wait()
            if stage == "generation":
                text = f"answer-{model}"
            elif stage == "peer_review":
                targets = json.loads(prompt)["answers"]
                text = json.dumps([
                    dict(target=item["target"],
                         correctness=80 if self.mode == "tie" else
                         95 if item["text"] == f"answer-{MODEL_DEEPSEEK}" else 60,
                         reasoning=80 if self.mode == "tie" else
                         90 if item["text"] == f"answer-{MODEL_DEEPSEEK}" else 60,
                         completeness=80 if self.mode == "tie" else
                         90 if item["text"] == f"answer-{MODEL_DEEPSEEK}" else 60,
                         instruction_adherence=80 if self.mode == "tie" else
                         90 if item["text"] == f"answer-{MODEL_DEEPSEEK}" else 60,
                         rationale="test evidence", errors=[], recommendations=[])
                    for item in targets
                ])
            else:
                text = "corrected synthesis"
            return AIResult(
                text, "tooken", model,
                requested_provider="tooken", requested_model=model,
                actual_provider="tooken", actual_model=model,
                identity_source="fixed_tooken_model", canonical_model_id=model,
                identity_confirmed=True, prompt_tokens=10, completion_tokens=20,
                total_tokens=30, usage_source="provider_response", http_status=200,
                finish_reason=self.finish_reason,
            )
        finally:
            self.active -= 1

    async def close(self):
        return None
