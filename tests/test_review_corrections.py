"""Regressions for the isolated collective rules, with no AI or database calls."""
from datetime import date
import json

import pytest
from pydantic import ValidationError

from app.config import CapabilityRating, ModelIdentityEntry, ModelRoute, ModelSlot
from app.reviews import ModelIdentity, Review, evaluate, expected_pairs
from test_collective_rules import ANSWERS, SLOTS, full_reviews, rating, vote


@pytest.mark.parametrize("values,direction,winner", [
    ((1, 4, 3, 2), True, "B"),
    ((1, 4, 3, 2), False, "A"),
    ((4, 4, 3, 2), True, None),
    ((1, 1, 3, 2), False, None),
    ((2, 2, 2, 2), True, None),
])
def test_rating_direction_and_equal_best(values, direction, winner):
    records = [rating(n, v, higher_is_better=direction) for n, v in zip("ABCD", values)]
    result = evaluate(SLOTS, ANSWERS, full_reviews(), records)
    assert result.winner == winner
    assert result.reason == ("capability_rating" if winner else "unresolved_capability_tie")
    assert result.status == ("completed" if winner else "partial")


def test_mixed_metric_directions_are_not_comparable():
    records = [rating(n, i, higher_is_better=n != "D") for i, n in enumerate("ABCD")]
    result = evaluate(SLOTS, ANSWERS, full_reviews(), records)
    assert result.winner is None
    assert result.reason == "unresolved_capability_tie"
    assert result.status == "partial"


@pytest.mark.parametrize("case", ["invalid", "duplicate", "missing_reviewer", "missing_target"])
def test_invalid_evidence_cannot_disqualify(case):
    answers = dict(ANSWERS)
    reviews = [vote("C", "A"), vote("D", "A")]
    conflict = vote("B", "A", model=ANSWERS["A"])
    if case == "invalid":
        reviews.append(vote("A", "A"))
        reason = "invalid_pair"
    elif case == "duplicate":
        reviews.extend([conflict, vote("B", "A")])
        reason = "duplicate_pair"
    else:
        reviews.append(conflict)
        answers.pop("B" if case == "missing_reviewer" else "A")
        reason = "missing_answer"
    result = evaluate(SLOTS, answers, reviews)
    assert not result.candidates[0].disqualified
    assert any(r[2] == reason for r in result.rejected)
    if case != "missing_target":
        assert result.winner == "A"
        assert result.candidates[0].coverage == 2
    assert evaluate(SLOTS, answers, list(reversed(reviews))) == result


def test_fixed_weighted_score_and_json_shape():
    data = dict(reviewer="A", target="B", correctness=100, reasoning=80,
                completeness=60, instruction_adherence=40, rationale="Evidence")
    review = Review(**data)
    assert review.score == 78
    assert "score" not in review.model_dump()
    assert Review.model_validate_json(json.dumps(data)) == review
    for field, weight in [("correctness", 40), ("reasoning", 25),
                          ("completeness", 20), ("instruction_adherence", 15)]:
        scores = dict.fromkeys(("correctness", "reasoning", "completeness", "instruction_adherence"), 0)
        scores[field] = 100
        assert Review(**(data | scores)).score == weight
    for extra in ({"score": 100}, {"weights": [1, 0, 0, 0]}, {"unknown": 1}):
        with pytest.raises(ValidationError):
            Review(**(data | extra))


@pytest.mark.parametrize("field", ["reviewer", "target", "rationale"])
@pytest.mark.parametrize("text", ["", " ", "\t\n"])
def test_review_blank_strings_rejected(field, text):
    data = vote("A", "B").review.model_dump() | {field: text}
    with pytest.raises(ValidationError):
        Review(**data)


@pytest.mark.parametrize("field", ["errors", "recommendations"])
@pytest.mark.parametrize("value", [("",), (" \t",), ("x" * 1001,), (1,), tuple("x" for _ in range(21)), ["x"]])
def test_review_detail_validation(field, value):
    data = vote("A", "B").review.model_dump() | {field: value}
    with pytest.raises(ValidationError):
        Review(**data)


def test_review_boundaries_and_required_components():
    data = vote("A", "B").review.model_dump()
    assert Review(**(data | {"errors": ("x" * 1000,), "recommendations": ("x" * 1000,)}))
    for field in ("correctness", "reasoning", "completeness", "instruction_adherence"):
        incomplete = dict(data)
        incomplete.pop(field)
        with pytest.raises(ValidationError):
            Review(**incomplete)
    with pytest.raises(ValidationError):
        Review(**(data | {"rationale": "x" * 2001}))


@pytest.mark.parametrize("model,fields", [
    (ModelIdentityEntry, ("provider", "model", "canonical_id", "source")),
    (CapabilityRating, ("canonical_id", "task_type", "methodology", "scale", "source")),
])
def test_catalog_nonblank_and_strict_fields(model, fields):
    data = (dict(provider="p", model="m", canonical_id="id", source="evidence")
            if model is ModelIdentityEntry else rating("A", 1).model_dump())
    for field in fields:
        for value in ("", " \n", 123):
            with pytest.raises(ValidationError):
                model(**(data | {field: value}))
    with pytest.raises(ValidationError):
        model(**(data | {"extra": True}))


def test_rating_direction_required_and_strict():
    data = rating("A", 1).model_dump()
    for value in ("true", 1, None):
        with pytest.raises(ValidationError):
            CapabilityRating(**(data | {"higher_is_better": value}))
    data.pop("higher_is_better")
    with pytest.raises(ValidationError):
        CapabilityRating(**data)


@pytest.mark.parametrize("name", ["", " \t", None, 1])
def test_blank_slot_names_rejected(name):
    with pytest.raises(ValueError):
        ModelSlot(name, (ModelRoute("p", "m"),))


def test_duplicate_slot_names_rejected():
    with pytest.raises(ValueError):
        expected_pairs(SLOTS[:3] + (SLOTS[0],))


@pytest.mark.parametrize("identity", [ModelIdentity(" ", "source"), ModelIdentity("id", " \t")])
def test_blank_identity_is_not_confirmed(identity):
    assert not identity.confirmed
    result = evaluate(SLOTS, ANSWERS, [vote("B", "A", model=identity), vote("C", "A")])
    assert result.winner is None
    assert not result.candidates[0].disqualified
