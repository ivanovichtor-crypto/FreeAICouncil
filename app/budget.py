"""Single-process, per-council token accounting.

One reservation per attempted route, including fallbacks. Mark sent immediately
before API dispatch. Unknown usage after dispatch is charged at the full reserve.
Evidence for context limits and estimation must be supplied by the integrator;
unknown capacity is rejected, never treated as unlimited.
"""
import asyncio
import sys

import anyio
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Callable
from uuid import uuid4

from .config import ModelCapabilities

STAGES = frozenset({"generation", "peer_review", "synthesis"})


class BudgetError(ValueError):
    pass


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
    """Estimate without truncation. Source must evidence the tokenizer OR the
    UTF-8 byte upper bound AND supplied chat framing bound for this route.
    No universal tokenizer/framing guarantee is claimed. Empty source fails shut.
    A tokenizer callable returns a count (including any model-specific handling).
    """
    evidence(source)
    integer(framing_tokens, "framing tokens")
    if not isinstance(system, str) or not isinstance(prompt, str):
        raise BudgetError("input must be text")
    if tokenizer is None:
        count = len(system.encode("utf-8")) + len(prompt.encode("utf-8"))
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
        for stage, amount, state in self._entries.values():
            if state in ("reserved", "sent"):
                used[stage] += amount
        return used

    async def reserve(self, stage: str, estimate: InputEstimate, output_tokens: int,
                      capabilities: ModelCapabilities | None) -> Reservation:
        if stage not in STAGES:
            raise BudgetError("unknown stage")
        if not isinstance(estimate, InputEstimate):
            raise BudgetError("verified input estimate required")
        integer(output_tokens, "output tokens", 1)
        if capabilities is None or capabilities.context_window is None:
            raise BudgetError("unknown context window for attempted route")
        if capabilities.max_output_tokens is None:
            raise BudgetError("unknown output limit for attempted route")
        if output_tokens > capabilities.max_output_tokens:
            raise BudgetError("output limit exceeded")
        amount = estimate.tokens + output_tokens + self.safety_margin
        if amount > capabilities.context_window:
            raise BudgetError("context window exceeded")
        async with self._lock:
            used = self._usage()
            if used[stage] + amount > self.limits[stage]:
                raise BudgetError("stage budget exhausted")
            # Both consumed and active synthesis reservations satisfy its reserve.
            protected = (max(0, self.reserve_for_synthesis - used["synthesis"])
                         if stage != "synthesis" else 0)
            if sum(used.values()) + amount + protected > self.total:
                raise BudgetError("session budget exhausted or synthesis reserve protected")
            reservation = Reservation(uuid4().hex)
            self._entries[reservation.id] = [stage, amount, "reserved"]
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

    async def settle(self, reservation: Reservation, actual_tokens: int | None = None):
        if actual_tokens is not None:
            integer(actual_tokens, "actual tokens")
        async with self._lock:
            entry = self._entry(reservation)
            if entry[2] != "sent":
                raise BudgetError("only a sent reservation may be settled")
            stage, amount, _ = entry
            self._spent[stage] += amount if actual_tokens is None else actual_tokens
            entry[2] = "settled"

    async def snapshot(self):
        async with self._lock:
            used = self._usage()
            return {"spent": dict(self._spent), "committed": used,
                    "available": max(0, self.total - sum(used.values())),
                    "overrun": max(0, sum(used.values()) - self.total)}

    async def _finalize(self, reservation):
        async with self._lock:
            entry = self._entry(reservation)
            if entry[2] == "reserved":
                entry[2] = "released"
            elif entry[2] == "sent":
                self._spent[entry[0]] += entry[1]
                entry[2] = "settled"

    @asynccontextmanager
    async def attempt(self, *args, **kwargs):
        """Automatic cleanup on failure/cancellation, including repeat cancels.
        Use mark_sent before dispatch and settle with verified total usage on success.
        """
        reservation = await self.reserve(*args, **kwargs)
        try:
            yield reservation
        finally:
            # AnyIO level cancellation re-cancels each await until the scope
            # exits; shield this cleanup scope as well as the owned asyncio task.
            with anyio.CancelScope(shield=True):
                cleanup = asyncio.create_task(self._finalize(reservation))
                cancellation = None
                while not cleanup.done():
                    try:
                        await asyncio.shield(cleanup)
                    except asyncio.CancelledError as exc:
                        cancellation = exc
                cleanup.result()
                if cancellation is not None:
                    raise cancellation
            # Deliver an enclosing AnyIO cancellation that arrived while cleanup
            # was shielded, without masking an exception already in flight.
            if sys.exc_info()[0] is None:
                await anyio.lowlevel.checkpoint_if_cancelled()
