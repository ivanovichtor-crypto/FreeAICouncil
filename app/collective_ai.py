"""Per-session dispatch: budget every concrete fallback attempt, never DB retries."""
import asyncio

from .ai import AIError
from .budget import BudgetError, TokenBudgetManager, estimate_input
from .reviews import resolve_identity


class CollectiveAI:
    def __init__(self, settings, ai, semaphore):
        self.s, self.ai, self.sem = settings, ai, semaphore
        self.budget = TokenBudgetManager(
            settings.token_budget,
            dict(generation=settings.generation_token_budget,
                 peer_review=settings.review_token_budget,
                 synthesis=settings.synthesis_token_budget),
            settings.synthesis_token_reserve, safety_margin=settings.token_safety_margin)

    async def generate(self, routes, stage, system, prompt, output, winner=None, on_received=None):
        last = AIError('winner_route_unavailable' if winner else 'provider_unavailable', 'No eligible provider route')
        for route in routes:
            identity = resolve_identity(route.provider, route.model, self.s.model_identity_catalog)
            if winner is not None and (not identity.confirmed or identity.canonical_id != winner):
                continue
            capability = next((c for c in self.s.model_capabilities
                               if identity.confirmed and c.canonical_model_id == identity.canonical_id), None)
            try:
                if capability is None or not capability.estimation_source:
                    raise BudgetError('No evidenced capacity/input estimate for route')
                estimate = estimate_input(system, prompt, framing_tokens=capability.framing_tokens,
                                          source=capability.estimation_source)
                async with self.sem:
                    async with self.budget.attempt(stage, estimate, output, capability) as reservation:
                        await self.budget.mark_sent(reservation)
                        result = await self.ai.generate((route,), self.s, system, prompt, output)
                        if winner is not None and (not result.identity_confirmed
                                or result.canonical_model_id != winner):
                            raise AIError('winner_identity_mismatch', 'Synthesis model differs from winner')
                        if on_received is not None:
                            # No await between receipt and transfer to the cancellation-safe
                            # persistence owner. DB failure must escape, never retry the AI.
                            await on_received(result)
                        usage = (result.total_tokens if result.usage_source == 'provider_response'
                                 and type(result.total_tokens) is int and result.total_tokens >= 0 else None)
                        # Finish accounting before returning a received answer; repeated cancellation
                        # is handled by attempt's owned cleanup if this await is interrupted.
                        await self.budget.settle(reservation, usage)
                        return result
            except BudgetError:
                last = AIError('context_budget_exceeded', 'Route context or token budget is unsafe')
            except AIError as exc:
                last = exc
        raise last
