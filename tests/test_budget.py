import asyncio
import json

import pytest

from app.budget import BudgetError, InputEstimate, TokenBudgetManager, estimate_input


@pytest.mark.parametrize(("label", "system", "prompt"), [
    ("ascii", "system", "hello"),
    ("russian", "system", "Привет, мир"),
    ("python", "system", "def solve(nums):\n    return nums[::-1]\n"),
    ("json", "system", json.dumps({"question": "Q", "answers": [{"text": "ok"}]},
                                  ensure_ascii=False)),
    ("mixed", "system", "Код:\n```python\nprint('ok')\n```\nJSON: {\"ok\": true}"),
    ("empty", "", ""),
    ("large", "system", "x" * 100_000),
], ids=["ascii", "russian", "python", "json", "mixed", "empty", "large"])
def test_input_estimate_uses_rounded_half_of_utf8_bytes(label, system, prompt):
    byte_count = len(system.encode("utf-8")) + len(prompt.encode("utf-8"))
    estimate = estimate_input(
        system, prompt, framing_tokens=0, source=f"test fallback: {label}")
    expected = (byte_count + 1) // 2
    assert estimate.tokens == expected
    assert estimate.source == f"test fallback: {label}"
    assert estimate.approximate is True
    if byte_count > 1:
        assert estimate.tokens < byte_count


def test_explicit_tokenizer_and_framing_override_the_fallback():
    estimate = estimate_input(
        "system", "prompt",
        framing_tokens=7,
        source="test tokenizer",
        tokenizer=len,
    )
    assert estimate.tokens == 19
    assert estimate.approximate is False


def test_estimate_requires_evidence():
    with pytest.raises(BudgetError, match="verified estimation evidence") as caught:
        estimate_input("system", "prompt", framing_tokens=0, source=" ")
    assert caught.value.code == "budget_error"


@pytest.mark.asyncio
async def test_stage_limit_has_specific_code_and_numeric_diagnostics():
    manager = TokenBudgetManager(
        100,
        dict(generation=15, peer_review=100, synthesis=100),
        synthesis_reserve=0,
        safety_margin=0,
    )
    with pytest.raises(BudgetError) as caught:
        await manager.reserve(
            "generation", InputEstimate(1, "test estimate"), 15)
    error = caught.value
    assert error.code == "stage_budget_exceeded"
    assert error.message == "generation token budget exceeded"
    assert error.diagnostics == {
        "estimated_input_tokens": 1,
        "reserved_output_tokens": 15,
        "safety_margin": 0,
        "required_tokens": 16,
        "available_tokens": 15,
        "budget_limit": 15,
        "budget_scope": "stage",
    }


@pytest.mark.asyncio
async def test_total_limit_has_specific_code_and_numeric_diagnostics():
    manager = TokenBudgetManager(
        20,
        dict(generation=100, peer_review=100, synthesis=100),
        synthesis_reserve=0,
        safety_margin=0,
    )
    with pytest.raises(BudgetError) as caught:
        await manager.reserve(
            "generation", InputEstimate(1, "test estimate"), 20)
    error = caught.value
    assert error.code == "total_budget_exceeded"
    assert error.diagnostics == {
        "estimated_input_tokens": 1,
        "reserved_output_tokens": 20,
        "safety_margin": 0,
        "required_tokens": 21,
        "available_tokens": 20,
        "budget_limit": 20,
        "budget_scope": "total",
    }


@pytest.mark.asyncio
async def test_synthesis_reserve_is_protected_from_other_stages():
    manager = TokenBudgetManager(
        100,
        dict(generation=100, peer_review=100, synthesis=100),
        synthesis_reserve=40,
        safety_margin=0,
    )
    estimate = InputEstimate(1, "test estimate")
    with pytest.raises(BudgetError) as caught:
        await manager.reserve("generation", estimate, 60)
    assert caught.value.code == "total_budget_exceeded"
    assert caught.value.diagnostics["available_tokens"] == 60
    assert caught.value.diagnostics["required_tokens"] == 61

    reservation = await manager.reserve("generation", estimate, 59)
    synthesis = await manager.reserve("synthesis", estimate, 39)
    assert {reservation.id, synthesis.id} == {
        reservation.id, synthesis.id} and reservation.id != synthesis.id
    snapshot = await manager.snapshot()
    assert snapshot["committed"] == {
        "generation": 60, "peer_review": 0, "synthesis": 40}


@pytest.mark.asyncio
async def test_parallel_reservations_are_atomic_and_refusal_keeps_others():
    manager = TokenBudgetManager(
        1000,
        dict(generation=1000, peer_review=900, synthesis=1000),
        synthesis_reserve=0,
        safety_margin=0,
    )

    async def reserve():
        return await manager.reserve(
            "peer_review", InputEstimate(100, "test estimate"), 100)

    reservations = await asyncio.gather(*(reserve() for _ in range(4)))
    assert len({item.id for item in reservations}) == 4
    snapshot = await manager.snapshot()
    assert snapshot["committed"]["peer_review"] == 800

    with pytest.raises(BudgetError) as caught:
        await reserve()
    assert caught.value.code == "stage_budget_exceeded"
    assert caught.value.diagnostics["available_tokens"] == 100
    assert caught.value.diagnostics["required_tokens"] == 200
    assert (await manager.snapshot())["committed"]["peer_review"] == 800

    await manager.release(reservations[0])
    assert (await manager.snapshot())["committed"]["peer_review"] == 600
    replacement = await reserve()
    assert replacement.id != reservations[0].id
    assert (await manager.snapshot())["committed"]["peer_review"] == 800


@pytest.mark.asyncio
async def test_last_launch_peer_reviews_fit_with_4096_output_reservations():
    manager = TokenBudgetManager(
        200000,
        dict(generation=60000, peer_review=100000, synthesis=80000),
        synthesis_reserve=40000,
        safety_margin=128,
    )
    byte_sizes = (22808, 26424, 25929, 26472)
    estimates = [
        InputEstimate((size + 1) // 2, "reconstructed last-launch byte count")
        for size in byte_sizes
    ]
    reservations = await asyncio.gather(*(
        manager.reserve("peer_review", estimate, 4096)
        for estimate in estimates
    ))
    assert [estimate.tokens for estimate in estimates] == [
        11404, 13212, 12965, 13236]
    snapshot = await manager.snapshot()
    assert snapshot["committed"]["generation"] == 0
    assert snapshot["committed"]["peer_review"] == 67713
    assert snapshot["committed"]["synthesis"] == 0
    assert snapshot["committed"]["peer_review"] <= 100000
    assert snapshot["overrun"] == 0
    assert len({item.id for item in reservations}) == 4


@pytest.mark.asyncio
async def test_known_usage_refunds_only_the_unused_reservation_once():
    manager = TokenBudgetManager(
        100,
        dict(generation=100, peer_review=0, synthesis=0),
        synthesis_reserve=0,
        safety_margin=0,
    )
    async with manager.attempt(
            "generation", InputEstimate(10, "test estimate"), 20) as reservation:
        await manager.mark_sent(reservation)
        await manager.record_usage(reservation, 7)
        await manager.settle(reservation)
    snapshot = await manager.snapshot()
    assert snapshot["spent"]["generation"] == 7
    assert snapshot["committed"]["generation"] == 7
    assert snapshot["available"] == 93

    with pytest.raises(BudgetError) as caught:
        await manager.settle(reservation, 7)
    assert caught.value.code == "budget_error"
    assert (await manager.snapshot())["spent"]["generation"] == 7


@pytest.mark.asyncio
async def test_unknown_usage_after_dispatch_keeps_the_full_reservation():
    manager = TokenBudgetManager(
        100,
        dict(generation=100, peer_review=0, synthesis=0),
        synthesis_reserve=0,
        safety_margin=0,
    )
    async with manager.attempt(
            "generation", InputEstimate(10, "test estimate"), 20) as reservation:
        await manager.mark_sent(reservation)
    snapshot = await manager.snapshot()
    assert snapshot["spent"]["generation"] == 30
    assert snapshot["committed"]["generation"] == 30


@pytest.mark.asyncio
async def test_pre_dispatch_release_refunds_the_full_reservation():
    manager = TokenBudgetManager(
        100,
        dict(generation=100, peer_review=0, synthesis=0),
        synthesis_reserve=0,
        safety_margin=0,
    )
    async with manager.attempt(
            "generation", InputEstimate(10, "test estimate"), 20) as reservation:
        await manager.mark_sent(reservation)
        await manager.release_before_dispatch(reservation)
    snapshot = await manager.snapshot()
    assert snapshot["spent"]["generation"] == 0
    assert snapshot["committed"]["generation"] == 0
