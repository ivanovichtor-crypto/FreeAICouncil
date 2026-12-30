"""Protocol v2 dispatch with one pinned model and bounded in-model retries."""
import asyncio
import random
import time

from .ai import AIError
from .budget import (BUDGET_LIMIT_CODES, BudgetError, TokenBudgetManager,
                     estimate_input)
from .db import utcnow


_WINNER_UNSET = object()


class CollectiveAI:
    max_attempts = 3
    retry_base_delay = 0.5
    retry_jitter = 0.25

    def __init__(self, settings, ai, semaphore, cohort=None, record_attempt=None,
                 session_id=None):
        self.s, self.ai, self.sem = settings, ai, semaphore
        self._cohort = cohort
        self._participants = (cohort.slots if cohort is not None
                              else tuple(self.s.collective_participants))
        self._assignments = (cohort.assignments if cohort is not None
                             else tuple(self.s.readiness_status().assignments))
        self._record_attempt = record_attempt
        self.session_id = session_id
        self.budget = TokenBudgetManager(
            settings.token_budget,
            dict(generation=settings.generation_token_budget,
                 peer_review=settings.review_token_budget,
                 synthesis=settings.synthesis_token_budget),
            settings.synthesis_token_reserve,
            safety_margin=settings.token_safety_margin,
        )

    def _selected_assignments(self):
        return {assignment.slot: assignment for assignment in self._assignments}

    def _resolve_participant(self, participant, assignments):
        if not isinstance(participant, str) or not participant.strip():
            return None
        matches = [slot for slot in self._participants if slot.name == participant]
        if len(matches) != 1:
            return None
        slot = matches[0]
        assignment = assignments.get(slot.name)
        return None if assignment is None else (slot, assignment)

    def _validate_context(self, stage, winner, participant, assignments):
        if stage not in {"generation", "peer_review", "synthesis"}:
            raise AIError("invalid_stage", "Unknown collective dispatch stage")
        resolved = self._resolve_participant(participant, assignments)
        if resolved is None:
            raise AIError("participant_unavailable",
                          "Participant is not part of this council")
        slot, assignment = resolved
        if stage == "synthesis":
            if (winner is _WINNER_UNSET or not isinstance(winner, str)
                    or not winner.strip()):
                raise AIError("invalid_winner", "Synthesis requires an explicit winner")
            if winner != assignment.canonical_id:
                raise AIError("winner_identity_mismatch",
                              "Synthesis winner differs from the selected participant")
        elif winner is not _WINNER_UNSET:
            raise AIError("invalid_winner", "Winner is only valid for synthesis")
        if len(slot.routes) != 1:
            raise AIError("invalid_configuration",
                          "Each participant must have exactly one pinned model")
        return slot, assignment

    async def _save_attempt(self, values):
        if self._record_attempt is not None:
            await self._record_attempt(values)

    @staticmethod
    def _retry_delay(error, attempt):
        base = CollectiveAI.retry_base_delay * (2 ** (attempt - 1))
        base += random.uniform(0, CollectiveAI.retry_jitter)
        if error.retry_after is not None:
            return max(base, error.retry_after)
        return base

    async def generate(self, participant, stage, system, prompt, output, *,
                       winner=_WINNER_UNSET, on_received=None, deadline=None):
        assignments = self._selected_assignments()
        slot, assignment = self._validate_context(stage, winner, participant, assignments)
        model = slot.routes[0].model
        estimate = estimate_input(
            system,
            prompt,
            framing_tokens=0,
            source=("UTF-8 byte fallback: ceil(bytes / 2) for the fixed Tooken "
                    "chat contract; not a model tokenizer"),
        )

        for attempt_number in range(1, self.max_attempts + 1):
            started_at = utcnow()
            started = time.monotonic()
            failure = None
            try:
                async with self.sem:
                    async with self.budget.attempt(stage, estimate, output) as reservation:
                        await self.budget.mark_sent(reservation)
                        result = None
                        try:
                            result = await self.ai.generate(model, system, prompt, output)
                        except AIError as exc:
                            failure = exc
                            if exc.dispatched is False:
                                await self.budget.release_before_dispatch(reservation)
                        duration_ms = int((time.monotonic() - started) * 1000)
                        usage = None
                        failure_metadata = (failure.metadata
                                            if failure is not None else {})

                        def response_value(name, default=None):
                            if failure is None:
                                return getattr(result, name, default)
                            return failure_metadata.get(name, default)

                        usage_source = (response_value("usage_source", "unavailable")
                                        or "unavailable")
                        provider_total = response_value("total_tokens")
                        if (usage_source == "provider_response"
                                and type(provider_total) is int
                                and provider_total >= 0):
                            usage = provider_total
                            await self.budget.record_usage(reservation, usage)
                        await self._save_attempt({
                            "session_id": self.session_id,
                            "expert_slot": participant,
                            "stage": stage,
                            "requested_model": model,
                            "attempt_number": attempt_number,
                            "succeeded": failure is None,
                            "http_status": (result.http_status if failure is None
                                            else failure.provider_status),
                            "actual_model": response_value("actual_model"),
                            "error_code": failure.code if failure is not None else None,
                            "error_message": (failure.message if failure is not None else None),
                            "response_id": response_value("response_id"),
                            "finish_reason": response_value("finish_reason"),
                            "response_metadata": response_value("response_metadata"),
                            "prompt_tokens": response_value("prompt_tokens"),
                            "completion_tokens": response_value("completion_tokens"),
                            "total_tokens": usage,
                            "usage_source": usage_source,
                            "cost": response_value("cost"),
                            "cost_unit": response_value("cost_unit"),
                            "dispatched": (failure.dispatched if failure is not None else True),
                            "consumption_uncertain": (
                                usage is None
                                and (failure is None or failure.dispatched is not False)
                            ),
                            "duration_ms": duration_ms,
                            "started_at": started_at,
                            "finished_at": utcnow(),
                        })
                        if failure is None:
                            await self.budget.settle(reservation, usage)
                            if on_received is not None:
                                await on_received(result)
                            return result
            except BudgetError as exc:
                if exc.code not in BUDGET_LIMIT_CODES:
                    raise
                await self._save_attempt({
                    "session_id": self.session_id,
                    "expert_slot": participant,
                    "stage": stage,
                    "requested_model": model,
                    "attempt_number": attempt_number,
                    "succeeded": False,
                    "http_status": None,
                    "actual_model": None,
                    "error_code": exc.code,
                    "error_message": exc.message,
                    "response_id": None,
                    "finish_reason": None,
                    "response_metadata": exc.diagnostics,
                    "prompt_tokens": None,
                    "completion_tokens": None,
                    "total_tokens": None,
                    "usage_source": "unavailable",
                    "cost": None,
                    "cost_unit": None,
                    "dispatched": False,
                    "consumption_uncertain": False,
                    "duration_ms": int((time.monotonic() - started) * 1000),
                    "started_at": started_at,
                    "finished_at": utcnow(),
                })
                raise AIError(
                    exc.code,
                    exc.message,
                    dispatched=False,
                    metadata=dict(exc.diagnostics),
                ) from None

            if (not failure.retryable or attempt_number >= self.max_attempts):
                raise failure
            delay = self._retry_delay(failure, attempt_number)
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or delay >= remaining:
                    raise failure
            # Retry sleeps outside the call semaphore so other participants can
            # use the slot. Cancellation interrupts this await and never retries.
            await asyncio.sleep(delay)

        raise failure
