from itertools import permutations

import pytest
from pydantic import ValidationError

from app.config import ModelRoute, ModelSlot
from app.reviews import ModelIdentity, Review, ReviewEvidence, evaluate, expected_pairs

SLOTS = tuple(
    ModelSlot(f"expert_{name.lower()}", (ModelRoute("tooken", f"model-{name}"),))
    for name in "ABCD"
)
NAMES = [slot.name for slot in SLOTS]
ANSWERS = {name: ModelIdentity(f"model-{name[-1]}", "fixed_tooken_model")
           for name in NAMES}


def vote(reviewer, target, score=80, model=None):
    return ReviewEvidence(
        Review(reviewer=reviewer, target=target, correctness=score,
               reasoning=score, completeness=score, instruction_adherence=score,
               rationale="Test rationale"),
        model if model is not None else ANSWERS[reviewer],
    )


def full_reviews():
    return [vote(a, b) for a, b in expected_pairs(SLOTS)]


def test_twelve_unique_directed_pairs_no_diagonal():
    assert set(expected_pairs(SLOTS)) == set(permutations(NAMES, 2))
    assert len(expected_pairs(SLOTS)) == 12
    assert len(expected_pairs(SLOTS[:3])) == 6


def test_complete_reviews_return_all_finalists():
    result = evaluate(SLOTS, ANSWERS, full_reviews())
    assert result.status == "completed"
    assert result.winner is None
    assert result.reason == "multiple_finalists"
    assert result.tied == tuple(NAMES)
    assert result.missing_pairs == ()
    assert all(c.score == 80 and c.coverage == 3 for c in result.candidates)


def test_median_and_partial_coverage_without_fake_zeroes():
    a = NAMES[0]
    reviews = [vote(NAMES[1], a, 10), vote(NAMES[2], a, 90),
               vote(NAMES[3], a, 80)]
    result = evaluate(SLOTS, ANSWERS, reviews)
    assert result.candidates[0].score == 80
    assert result.winner == a
    assert result.status == "partial"
    result = evaluate(SLOTS, ANSWERS, reviews[:2])
    assert result.candidates[0].score == 50 and result.candidates[0].coverage == 2
    result = evaluate(SLOTS, ANSWERS, reviews[:1])
    assert result.winner is None and result.reason == "insufficient_coverage"


def test_unknown_identity_and_self_review_are_not_counted():
    a, b = NAMES[:2]
    result = evaluate(SLOTS, ANSWERS, [vote(b, a, model=ModelIdentity()), vote(a, b)])
    assert (b, a, "unknown_identity") in result.rejected
    result = evaluate(SLOTS, ANSWERS, [vote(b, a, model=ANSWERS[a]), vote(a, b)])
    assert result.candidates[0].disqualified
    assert (b, a, "self_review_model") in result.rejected


def test_correlated_model_cannot_cast_two_votes():
    a, b, c, d = NAMES
    reviews = [vote(b, a), vote(c, a, model=ANSWERS[b]), vote(d, a)]
    result = evaluate(SLOTS, ANSWERS, reviews)
    assert result.candidates[0].coverage == 1
    assert result.winner is None


def test_duplicate_and_missing_pairs_never_count():
    a, b, c = NAMES[:3]
    reviews = [vote(b, a), vote(b, a, 99), vote(a, a), vote(c, a)]
    result = evaluate(SLOTS, ANSWERS, reviews)
    assert result.candidates[0].coverage == 1
    assert (b, a) in result.missing_pairs
    assert (a, a, "invalid_pair") in result.rejected


def test_tie_is_order_independent_and_unique_winner_is_exact():
    reviews = full_reviews()
    baseline = evaluate(SLOTS, ANSWERS, reviews)
    assert baseline == evaluate(SLOTS, ANSWERS, list(reversed(reviews)))
# Make A uniquely higher: remove one review and raise one remaining vote.
    b, a = NAMES[1], NAMES[0]
    reviews = [item for item in reviews
               if (item.review.reviewer, item.review.target) != (NAMES[3], a)]
    changed = []
    for item in reviews:
        if (item.review.reviewer, item.review.target) == (b, a):
            item = ReviewEvidence(item.review.model_copy(update={"instruction_adherence": 81}),
                                  item.actual_model)
        changed.append(item)
    result = evaluate(SLOTS, ANSWERS, changed)
    assert result.winner == a and result.reason == "median"
    assert result.status == "partial"


@pytest.mark.parametrize("field", ["correctness", "reasoning", "completeness", "instruction_adherence"])
@pytest.mark.parametrize("score", [-1, 101, True, 80.5, "80"])
def test_invalid_scores_rejected(field, score):
    data = vote(NAMES[0], NAMES[1]).review.model_dump()
    data[field] = score
    with pytest.raises(ValidationError):
        Review(**data)
