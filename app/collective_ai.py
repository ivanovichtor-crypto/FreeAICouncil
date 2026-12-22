"""Per-session dispatch: budget every concrete fallback attempt, never DB retries."""
import asyncio

from .ai import AIError
from .budget import BudgetError, TokenBudgetManager, estimate_input


_WINNER_UNSET = object()


class _CandidateStale(Exception):
    """Selected route evidence changed before the provider attempt began."""

    def __init__(self, *, retry):
        super().__init__("candidate evidence changed before dispatch")
        self.retry = retry


class CollectiveAI:
    def __init__(self, settings, ai, semaphore, cohort=None):
        self.s, self.ai, self.sem = settings, ai, semaphore
        self._cohort = cohort
        # Freeze selected assignments for this dispatch owner. Qualification is
        # still re-derived before every attempt, but mutable Settings/catalog
        # changes cannot reassign a participant's canonical identity between
        # stages of one council.
        self._participants = (cohort.slots if cohort is not None
                              else tuple(self.s.collective_participants))
        self._assignments = (cohort.assignments if cohort is not None
                             else tuple(self.s.readiness_status().assignments))
        self.budget = TokenBudgetManager(
            settings.token_budget,
            dict(generation=settings.generation_token_budget,
                 peer_review=settings.review_token_budget,
                 synthesis=settings.synthesis_token_budget),
            settings.synthesis_token_reserve, safety_margin=settings.token_safety_margin)

    def _selected_assignments(self):
        return {assignment.slot: assignment for assignment in self._assignments}

    def _resolve_participant(self, participant, assignments):
        if not isinstance(participant, str) or not participant.strip():
            return None
        matches = [
            slot for slot in (self._participants if self._cohort is not None
                              else self.s.collective_participants)
            if slot.name == participant
        ]
        if len(matches) != 1:
            return None
        slot = matches[0]
        assignment = assignments.get(slot.name)
        return None if assignment is None else (slot, assignment)

    def _validate_context(self, stage, winner, participant, assignments):
        if not isinstance(stage, str) or stage not in {
            "generation", "peer_review", "synthesis"
        }:
            raise AIError(
                "route_evidence_unavailable",
                "Unknown collective dispatch stage",
            )
        resolved = self._resolve_participant(participant, assignments)
        if resolved is None:
            raise AIError(
                "route_evidence_unavailable",
                "A selected participant assignment is required",
            )
        slot, assignment = resolved
        if stage == "synthesis":
            if (winner is _WINNER_UNSET
                    or not isinstance(winner, str)
                    or not winner.strip()):
                raise AIError(
                    "route_evidence_unavailable",
                    "Synthesis requires an explicit winner canonical ID",
                )
            if winner != assignment.canonical_id:
                raise AIError(
                    "winner_identity_mismatch",
                    "Synthesis winner differs from selected participant",
                )
        elif winner is not _WINNER_UNSET:
            raise AIError(
                "route_evidence_unavailable",
                "Winner is only valid for synthesis",
            )
        return slot, assignment

    def _preflight_routes(self, routes, output, winner, slot, assignment):
        routes = tuple(routes)
        if not routes:
            return ()
        slot_keys = {(route.provider, route.model) for route in slot.routes}
        eligible = []
        for route in routes:
            key = (route.provider, route.model)
            if key not in slot_keys:
                continue
            qualification = self.s.qualify_route(route)
            if (not qualification.qualified
                    or qualification.canonical_id != assignment.canonical_id):
                continue
            if winner is not None and qualification.canonical_id != winner:
                continue
            capability = self.s.route_capability_for(*key)
            if capability is None:
                continue
            if (type(output) is int and output >= 1
                    and capability.max_output_tokens < output):
                continue
            eligible.append((route, capability))
        return tuple(eligible)

    def _revalidate_candidate(self, candidate, stage, winner, participant,
                              output, route_winner, assignments,
                              assignment_snapshot):
        if (self._assignments != assignment_snapshot
                or self._selected_assignments() != assignments):
            raise AIError(
                "route_evidence_unavailable",
                "Selected participant assignment changed during dispatch",
            )
        slot, assignment = self._validate_context(
            stage, winner, participant, assignments
        )
        eligible = self._preflight_routes(
            (candidate,), output, route_winner, slot, assignment
        )
        return eligible[0] if eligible else None

    async def generate(self, routes, stage, system, prompt, output, *,
                       participant, winner=_WINNER_UNSET, on_received=None):
        assignment_snapshot = self._assignments
        assignments = self._selected_assignments()
        slot, assignment = self._validate_context(
            stage, winner, participant, assignments
        )
        route_winner = winner if stage == "synthesis" else None
        eligible = self._preflight_routes(
            routes, output, route_winner, slot, assignment
        )
        if not eligible:
            raise AIError(
                "route_evidence_unavailable",
                "No fully qualified route evidence remains",
            )
        last = AIError(
            "route_evidence_unavailable",
            "No fully qualified route evidence remains",
        )
        for candidate, _ in eligible:
            accepted = False
            allow_capability_retry = True
            while True:
                try:
                    # Semaphore acquisition may wait while mutable evidence changes.
                    async with self.sem:
                        current = self._revalidate_candidate(
                            candidate, stage, winner, participant, output,
                            route_winner, assignments, assignment_snapshot,
                        )
                        if current is None:
                            break
                        route, capability = current
                        calibration = capability.input_calibration
                        if calibration is None:
                            raise BudgetError(
                                "qualified route is missing input calibration"
                            )
                        estimate = estimate_input(
                            system,
                            prompt,
                            framing_tokens=calibration.allowance_tokens,
                            source=calibration.source,
                        )
                        async with self.budget.attempt(
                            stage, estimate, output, capability
                        ) as reservation:
                            # Reservation lock acquisition may block. Never use a
                            # reservation based on capability data that changed.
                            fresh = self._revalidate_candidate(
                                candidate, stage, winner, participant, output,
                                route_winner, assignments, assignment_snapshot,
                            )
                            if fresh is None or fresh[1] != capability:
                                raise _CandidateStale(retry=fresh is not None)
                            await self.budget.mark_sent(reservation)
                            # mark_sent may also block on the budget lock. Perform
                            # the final authoritative validation after that await
                            # and with no further await before provider dispatch.
                            try:
                                fresh = self._revalidate_candidate(
                                    candidate, stage, winner, participant,
                                    output, route_winner, assignments,
                                    assignment_snapshot,
                                )
                            except BaseException:
                                await self.budget.release_before_dispatch(
                                    reservation
                                )
                                raise
                            if fresh is None or fresh[1] != capability:
                                await self.budget.release_before_dispatch(
                                    reservation
                                )
                                raise _CandidateStale(retry=fresh is not None)
                            try:
                                result = await self.ai.generate(
                                    (route,), self.s, system, prompt, output
                                )
                            except AIError as exc:
                                # A proven pre-dispatch failure must not consume the reserve.
                                if exc.dispatched is False:
                                    await self.budget.release_before_dispatch(
                                        reservation
                                    )
                                raise
                            # The provider has answered. Preserve actual usage before any
                            # persistence, identity check, delivery or accounting await.
                            accepted = True
                            usage = (
                                result.total_tokens
                                if result.usage_source == "provider_response"
                                and type(result.total_tokens) is int
                                and result.total_tokens >= 0
                                else None
                            )
                            if usage is not None:
                                await self.budget.record_usage(reservation, usage)
                            expected_identity = (assignment.canonical_id
                                                 if self._cohort is not None else route_winner)
                            if expected_identity is not None and (
                                not result.identity_confirmed
                                or result.canonical_model_id != expected_identity
                            ):
                                # Identity mismatch is a provider-response failure and may
                                # still use another route, but never a persistence error.
                                accepted = False
                                raise AIError(
                                    "winner_identity_mismatch" if stage == "synthesis"
                                    else "participant_identity_mismatch",
                                    "Returned model differs from admitted participant",
                                )
                            # From here the answer is accepted. Persistence, delivery and
                            # accounting errors must propagate unchanged, never retry the AI.
                            if on_received is not None:
                                # No await between receipt and transfer to the cancellation-safe
                                # persistence owner. DB failure must escape, never retry the AI.
                                await on_received(result)
                            # Finish accounting before returning a received answer; repeated cancellation
                            # is handled by attempt's owned cleanup if this await is interrupted.
                            await self.budget.settle(reservation, usage)
                            return result
                except _CandidateStale as stale:
                    accepted = False
                    if stale.retry and allow_capability_retry:
                        allow_capability_retry = False
                        continue
                    break
                except BudgetError:
                    if accepted:
                        raise
                    last = AIError(
                        "context_budget_exceeded",
                        "Route context or token budget is unsafe",
                    )
                    break
                except AIError as exc:
                    if accepted:
                        raise
                    last = exc
                    break
        raise last
