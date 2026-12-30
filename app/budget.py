"""Single-process, per-council token accounting.

One reservation per physical model attempt, including retries. Mark sent
immediately before API dispatch. Unknown usage after dispatch is charged at
the full reserve; no provider model limit is inferred or treated as unlimited.
"""
import asyncio
import logging

import anyio
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Callable
from uuid import uuid4

STAGES = frozenset({"generation", "peer_review", "synthesis"})
BUDGET_LIMIT_CODES = frozenset({
    "stage_budget_exceeded",
    "total_budget_exceeded",
    "context_limit_exceeded",
})
log = logging.getLogger(__name__)


class BudgetError(ValueError):
    """Budget validation or accounting error.

    Only BudgetError instances carrying a code from BUDGET_LIMIT_CODES are
    user-facing capacity limits. Other instances indicate an invalid request
    or an accounting invariant failure and must not be reclassified.
    """

    def __init__(self, message="Budget accounting error", *, code="budget_error",
                 diagnostics=None):
        self.code = code
        self.message = message
        self.diagnostics = dict(diagnostics) if isinstance(diagnostics, dict) else {}
        super().__init__(message)


def integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise BudgetError(f"{name} must be an integer >= {minimum}")
    return value


def evidence(value):
    if not isinstance(value, str) or not value.strip():
        raise BudgetError("verified estimation evidence is required")
    return value


@dataclass(frozen=True)
class InputEstimate:
    tokens: int
    source: str
    approximate: bool = True

    def __post_init__(self):
        integer(self.tokens, "input tokens")
        evidence(self.source)


def estimate_input(system: str, prompt: str, *, framing_tokens: int,
                   source: str, tokenizer: Callable[[str], int] | None = None):
    """Estimate without truncation.

    Source must evidence either the tokenizer or the UTF-8 byte fallback and
    the supplied chat framing bound for this route. The fallback applies
    ceil(UTF-8 bytes / 2); it is a starting estimate, not a tokenizer and not a
    universal upper bound. Empty evidence fails shut. A tokenizer callable
    returns a count (including any model-specific handling).
    """
    evidence(source)
    integer(framing_tokens, "framing tokens")
    if not isinstance(system, str) or not isinstance(prompt, str):
        raise BudgetError("input must be text")
    if tokenizer is None:
        byte_count = len(system.encode("utf-8")) + len(prompt.encode("utf-8"))
        count = (byte_count + 1) // 2
    else:
        count = integer(tokenizer(system), "system tokens") + integer(tokenizer(prompt), "prompt tokens")
    return InputEstimate(count + framing_tokens, source, tokenizer is None)


@dataclass(frozen=True)
class Reservation:
    id: str


class TokenBudgetManager:
    def __init__(self, total: int, stages: dict[str, int], synthesis_reserve: int,
                 *, safety_margin: int = 128):
        self.total = integer(total, "total", 1)
        if set(stages) != STAGES:
            raise BudgetError("exactly three stage limits are required")
        self.limits = {k: integer(v, k) for k, v in stages.items()}
        self.reserve_for_synthesis = integer(synthesis_reserve, "synthesis reserve")
        if synthesis_reserve > min(total, self.limits["synthesis"]):
            raise BudgetError("synthesis reserve exceeds limit")
        self.safety_margin = integer(safety_margin, "safety margin")
        self._lock = asyncio.Lock()
        self._entries = {}
        self._spent = {k: 0 for k in STAGES}

    def _entry(self, reservation):
        if not isinstance(reservation, Reservation) or reservation.id not in self._entries:
            raise BudgetError("unknown reservation")
        return self._entries[reservation.id]

    def _usage(self):
        used = dict(self._spent)
        for entry in self._entries.values():
            stage, amount, state = entry[:3]
            if state in ("reserved", "sent"):
                used[stage] += amount
        return used

    async def reserve(self, stage: str, estimate: InputEstimate,
                      output_tokens: int) -> Reservation:
        if stage not in STAGES:
            raise BudgetError("unknown stage")
        if not isinstance(estimate, InputEstimate):
            raise BudgetError("verified input estimate required")
        integer(output_tokens, "output tokens", 1)
        amount = estimate.tokens + output_tokens + self.safety_margin
        async with self._lock:
            used = self._usage()
            stage_limit = self.limits[stage]
            stage_available = max(0, stage_limit - used[stage])
            if used[stage] + amount > stage_limit:
                raise BudgetError(
                    f"{stage} token budget exceeded",
                    code="stage_budget_exceeded",
                    diagnostics={
                        "estimated_input_tokens": estimate.tokens,
                        "reserved_output_tokens": output_tokens,
                        "safety_margin": self.safety_margin,
                        "required_tokens": amount,
                        "available_tokens": stage_available,
                        "budget_limit": stage_limit,
                        "budget_scope": "stage",
                    },
                )
            # Both consumed and active synthesis reservations satisfy its reserve.
            protected = (max(0, self.reserve_for_synthesis - used["synthesis"])
                         if stage != "synthesis" else 0)
            total_available = max(
                0, self.total - sum(used.values()) - protected)
            if sum(used.values()) + amount + protected > self.total:
                message = "Council total token budget exceeded"
                if protected > 0:
                    message += " while preserving the synthesis reserve"
                raise BudgetError(
                    message,
                    code="total_budget_exceeded",
                    diagnostics={
                        "estimated_input_tokens": estimate.tokens,
                        "reserved_output_tokens": output_tokens,
                        "safety_margin": self.safety_margin,
                        "required_tokens": amount,
                        "available_tokens": total_available,
                        "budget_limit": self.total,
                        "budget_scope": "total",
                    },
                )
            reservation = Reservation(uuid4().hex)
            self._entries[reservation.id] = [stage, amount, "reserved", None]
            return reservation

    async def mark_sent(self, reservation: Reservation):
        async with self._lock:
            entry = self._entry(reservation)
            if entry[2] != "reserved":
                raise BudgetError("reservation is not awaiting dispatch")
            entry[2] = "sent"

    async def release(self, reservation: Reservation):
        async with self._lock:
            entry = self._entry(reservation)
            if entry[2] != "reserved":
                raise BudgetError("only an unsent reservation may be released")
            entry[2] = "released"

    async def release_before_dispatch(self, reservation: Reservation):
        """Release a reservation when the client proves no request was sent."""

        async def release():
            async with self._lock:
                entry = self._entry(reservation)
                if entry[2] not in ("reserved", "sent"):
                    raise BudgetError("only an active reservation may be released")
                entry[2] = "released"

        # The release is owned and shielded: caller cancellation must not leave
        # a proven pre-dispatch failure charged as an unknown-usage dispatch.
        with anyio.CancelScope(shield=True):
            cancellation, error = await self._run_cleanup(release())

        if cancellation is None:
            try:
                await anyio.lowlevel.checkpoint_if_cancelled()
            except asyncio.CancelledError as exc:
                cancellation = exc

        if cancellation is not None:
            if error is not None:
                log.error(
                    "pre-dispatch release failed while cancellation was pending",
                    exc_info=(type(error), error, error.__traceback__),
                )
            raise cancellation
        if error is not None:
            raise error

    async def _release_pre_dispatch(self, reservation: Reservation):
        """Idempotent cleanup for a cancellation proven to precede dispatch."""
        async with self._lock:
            entry = self._entry(reservation)
            if entry[2] in ("reserved", "sent"):
                entry[2] = "released"

    async def record_usage(self, reservation: Reservation, actual_tokens: int):
        """Preserve verified usage before persistence or a later cancellation."""
        integer(actual_tokens, "actual tokens")

        async def record():
            async with self._lock:
                entry = self._entry(reservation)
                if entry[2] != "sent":
                    raise BudgetError("only a sent reservation may record usage")
                entry[3] = actual_tokens

        # The write is owned and shielded: caller cancellation must not lose
        # known usage while waiting for the lock. _run_cleanup already drains
        # repeated cancellation without a second drain mechanism.
        with anyio.CancelScope(shield=True):
            cancellation, error = await self._run_cleanup(record())

        if cancellation is None:
            try:
                await anyio.lowlevel.checkpoint_if_cancelled()
            except asyncio.CancelledError as exc:
                cancellation = exc

        if cancellation is not None:
            if error is not None:
                log.error(
                    "usage recording failed while cancellation was pending",
                    exc_info=(type(error), error, error.__traceback__),
                )
            raise cancellation
        if error is not None:
            raise error

    async def settle(self, reservation: Reservation, actual_tokens: int | None = None):
        if actual_tokens is not None:
            integer(actual_tokens, "actual tokens")
        async with self._lock:
            entry = self._entry(reservation)
            if entry[2] != "sent":
                raise BudgetError("only a sent reservation may be settled")
            stage = entry[0]
            charge = entry[3] if actual_tokens is None else actual_tokens
            if charge is None:
                charge = entry[1]
            self._spent[stage] += charge
            entry[3] = charge
            entry[2] = "settled"

    async def snapshot(self):
        async with self._lock:
            used = self._usage()
            return {"spent": dict(self._spent), "committed": used,
                    "available": max(0, self.total - sum(used.values())),
                    "overrun": max(0, sum(used.values()) - self.total)}

    def _finalize_entry(self, entry):
        if entry[2] == "reserved":
            entry[2] = "released"
        elif entry[2] == "sent":
            # Known provider usage is preferred; unknown usage remains fully reserved.
            self._spent[entry[0]] += entry[3] if entry[3] is not None else entry[1]
            entry[2] = "settled"

    async def _finalize(self, reservation):
        async with self._lock:
            self._finalize_entry(self._entry(reservation))

    async def _finalize_fallback(self, reservation):
        """Last-resort accounting path that bypasses an overridden finalizer."""
        async with self._lock:
            self._finalize_entry(self._entry(reservation))

    async def _run_cleanup(self, operation):
        """Drain an owned cleanup task, reporting caller cancellation separately."""
        cleanup = asyncio.create_task(operation)
        cancellation = None
        while not cleanup.done():
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError as exc:
                cancellation = exc
            except BaseException:
                # The owned task failed; retrieve its exact exception below.
                break
        try:
            cleanup.result()
        except BaseException as exc:
            return cancellation, exc
        return cancellation, None

    @asynccontextmanager
    async def attempt(self, *args, **kwargs):
        """Automatic cleanup on failure/cancellation, including repeat cancels.
        Use mark_sent before dispatch, record_usage when verified usage is known,
        and settle on success.
        """
        reservation = await self.reserve(*args, **kwargs)
        body_error = None
        try:
            yield reservation
        except BaseException as exc:
            body_error = exc
            raise
        finally:
            cancellation = None
            cleanup_error = None
            pre_dispatch = (
                isinstance(body_error, asyncio.CancelledError)
                and getattr(body_error, "_budget_pre_dispatch", False) is True
            )
            # AnyIO level cancellation re-cancels each await until the scope
            # exits; shield this cleanup scope as well as the owned asyncio task.
            with anyio.CancelScope(shield=True):
                cleanup_operation = (
                    self._release_pre_dispatch(reservation)
                    if pre_dispatch else self._finalize(reservation)
                )
                cancellation, cleanup_error = await self._run_cleanup(cleanup_operation)
                if cleanup_error is not None:
                    log.error("budget cleanup failed; using fallback accounting",
                              exc_info=(type(cleanup_error), cleanup_error,
                                        cleanup_error.__traceback__))
                    fallback_operation = (
                        self._release_pre_dispatch(reservation)
                        if pre_dispatch else self._finalize_fallback(reservation)
                    )
                    fallback_cancellation, fallback_error = await self._run_cleanup(
                        fallback_operation
                    )
                    if cancellation is None:
                        cancellation = fallback_cancellation
                    if fallback_error is not None:
                        log.error("budget fallback accounting failed",
                                  exc_info=(type(fallback_error), fallback_error,
                                            fallback_error.__traceback__))
                if cancellation is not None:
                    raise cancellation
            # Always expose a pending AnyIO cancellation before re-raising a
            # body/cleanup error. Shielded cleanup must not swallow cancellation.
            await anyio.lowlevel.checkpoint_if_cancelled()
            if cleanup_error is not None and body_error is None:
                raise cleanup_error
