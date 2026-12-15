from datetime import date
from itertools import permutations

import pytest
from pydantic import ValidationError

from app.config import CapabilityRating, ModelRoute, ModelSlot, Settings
from app.reviews import ModelIdentity, Review, ReviewEvidence, evaluate, expected_pairs


SLOTS = tuple(ModelSlot(n, (ModelRoute("p", n), ModelRoute("backup", n))) for n in "ABCD")
ANSWERS = {n: ModelIdentity(n, "fixture") for n in "ABCD"}


def vote(reviewer, target, score=80, model=None):
    return ReviewEvidence(Review(reviewer=reviewer, target=target,
                                 correctness=score, reasoning=score, completeness=score,
                                 instruction_adherence=score, rationale="Test rationale"),
                          model if model is not None else ANSWERS[reviewer])


def full_reviews():
    return [vote(a, b) for a, b in expected_pairs(SLOTS)]


def rating(name, value, **kwargs):
    return CapabilityRating(canonical_id=name, task_type="general", value=value,
                            methodology="fixture", scale="fixture scale",
                            higher_is_better=kwargs.get("higher_is_better", True),
                            source=kwargs.get("source", "fixture"), observed_on=date(2026, 1, 1))


def test_twelve_unique_directed_pairs_no_diagonal():
    assert set(expected_pairs(SLOTS)) == set(permutations("ABCD", 2))
    assert len(expected_pairs(SLOTS)) == 12
    for slots in (SLOTS[:3], SLOTS + SLOTS[:1], SLOTS[:3] + SLOTS[:1]):
        with pytest.raises(ValueError):
            expected_pairs(slots)


def test_complete_reviews_do_not_resolve_capability_tie():
    result = evaluate(SLOTS, ANSWERS, full_reviews())
    assert result.status == "partial"
    assert result.winner is None
    assert result.reason == "unresolved_capability_tie"
    assert result.tied == tuple("ABCD")
    assert result.missing_pairs == ()
    assert all(c.score == 80 and c.coverage == 3 for c in result.candidates)


def test_median_and_partial_coverage_without_fake_zeroes():
    reviews = [vote("B", "A", 10), vote("C", "A", 90), vote("D", "A", 80)]
    result = evaluate(SLOTS, ANSWERS, reviews)
    assert result.candidates[0].score == 80
    assert result.winner == "A"
    assert result.status == "partial"
    result = evaluate(SLOTS, ANSWERS, reviews[:2])
    assert result.candidates[0].score == 50
    assert result.candidates[0].coverage == 2
    result = evaluate(SLOTS, ANSWERS, reviews[:1])
    assert result.winner is None
    assert result.reason == "insufficient_coverage"


def test_equal_exact_medians_with_two_and_three_reviews():
    reviews = [
        ReviewEvidence(
            Review(reviewer=reviewer, target=target, correctness=correctness,
                   reasoning=reasoning, completeness=completeness,
                   instruction_adherence=adherence, rationale="Test rationale"),
            ANSWERS[reviewer],
        )
        for reviewer, target, correctness, reasoning, completeness, adherence in (
            ("B", "A", 100, 1, 100, 24),
            ("C", "A", 100, 2, 100, 23),
            ("A", "B", 100, 0, 100, 26),
            ("C", "B", 100, 0, 100, 26),
            ("D", "B", 100, 0, 100, 26),
        )
    ]
    result = evaluate(SLOTS, ANSWERS, reviews)
    assert result.winner is None
    assert result.reason == "unresolved_capability_tie"
    assert result.tied == ("A", "B")
    assert result.status == "partial"
    assert result.rejected == ()
    a, b = result.candidates[:2]
    assert (a.coverage, b.coverage) == (2, 3)
    assert isinstance(a.score, float) and isinstance(b.score, float)
    assert a.score == b.score == 63.9
    for ordered_reviews in permutations(reviews):
        assert evaluate(SLOTS, ANSWERS, ordered_reviews) == result


def test_unknown_actual_identity_not_independent():
    result = evaluate(SLOTS, ANSWERS, [vote("B", "A", model=ModelIdentity()), vote("C", "A")])
    assert result.winner is None
    assert ("B", "A", "unknown_identity") in result.rejected


def test_actual_fallback_model_self_review_disqualifies_candidate():
    reviews = [vote("B", "A", model=ANSWERS["A"]), vote("C", "A"), vote("D", "A")]
    result = evaluate(SLOTS, ANSWERS, reviews)
    assert result.candidates[0].disqualified
    assert result.candidates[0].score is None
    assert result.winner is None
    assert ("B", "A", "self_review_model") in result.rejected


def test_correlated_models_cannot_cast_two_votes():
    reviews = [vote("B", "A"), vote("C", "A", model=ANSWERS["B"]), vote("D", "A")]
    result = evaluate(SLOTS, ANSWERS, reviews)
    assert result.candidates[0].coverage == 1
    assert result.winner is None


def test_duplicate_and_invalid_pairs_never_count():
    reviews = [vote("B", "A"), vote("B", "A", 99), vote("A", "A"), vote("C", "A")]
    result = evaluate(SLOTS, ANSWERS, reviews)
    assert result.candidates[0].coverage == 1
    assert ("B", "A") in result.missing_pairs
    assert ("A", "A", "invalid_pair") in result.rejected


def test_missing_generation_and_empty_council():
    result = evaluate(SLOTS, {"A": ANSWERS["A"]}, [vote("B", "A")])
    assert result.status == "partial"
    assert result.winner is None
    assert ("B", "A", "missing_answer") in result.rejected
    assert evaluate(SLOTS, {}, []).status == "failed"
    with pytest.raises(ValueError):
        evaluate(SLOTS, {"unknown": ModelIdentity()}, [])


def test_ratings_require_complete_comparable_evidence():
    reviews = full_reviews()
    ratings = [rating(n, v) for n, v in zip("ABCD", (1, 4, 3, 2))]
    result = evaluate(SLOTS, ANSWERS, reviews, ratings)
    assert result.winner == "B"
    assert result.reason == "capability_rating"
    for records in (ratings[:3], ratings[:3] + [rating("D", 2, source="other")]):
        result = evaluate(SLOTS, ANSWERS, reviews, records)
        assert result.winner is None
        assert result.reason == "unresolved_capability_tie"
        assert result.status == "partial"
    assert evaluate(SLOTS, ANSWERS, reviews, ratings, "coding").reason == "unresolved_capability_tie"


def test_evaluation_not_dependent_on_completion_order():
    reviews = full_reviews()
    assert evaluate(SLOTS, ANSWERS, reviews) == evaluate(SLOTS, ANSWERS, list(reversed(reviews)))


@pytest.mark.parametrize("field", ["correctness", "reasoning", "completeness", "instruction_adherence"])
@pytest.mark.parametrize("score", [-1, 101, True, 80.5, "80"])
def test_invalid_scores_rejected(field, score):
    data = vote("A", "B").review.model_dump()
    data[field] = score
    with pytest.raises(ValidationError):
        Review(**data)


def test_rating_validation():
    with pytest.raises(ValidationError):
        rating("A", float("nan"))
    with pytest.raises(ValidationError):
        Settings(_env_file=None, capability_ratings=(rating("A", 1), rating("A", 2)))
