"""Pure rules for the future collective protocol; no AI, DB or runtime activation.

Scores use an integer 0..100 scale. Two independent votes are the minimum;
missing votes are never replaced with zero. Catalog evidence is operator supplied.
"""
from dataclasses import dataclass
from fractions import Fraction
from statistics import median
from typing import Annotated, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from app.config import CapabilityRating, ModelIdentityEntry, ModelSlot, NonBlank


Score = Annotated[int, Field(strict=True, ge=0, le=100)]
ReviewDetail = Annotated[str, StringConstraints(strict=True, min_length=1,
                                               max_length=1000, pattern=r"\S")]


@dataclass(frozen=True)
class ModelIdentity:
    canonical_id: str | None = None
    source: str | None = None

    @property
    def confirmed(self) -> bool:
        return (isinstance(self.canonical_id, str) and bool(self.canonical_id.strip())
                and isinstance(self.source, str) and bool(self.source.strip()))


def resolve_identity(provider: str, model: str,
                     catalog: Sequence[ModelIdentityEntry]) -> ModelIdentity:
    """Use actual response metadata, not the initially configured route.

    Opaque auto routers must stay unknown unless actual metadata resolves to an
    evidenced entry. No prefix stripping or provider-based guessing is safe.
    """
    matches = [e for e in catalog if (e.provider, e.model) == (provider, model)]
    if len(matches) > 1:
        raise ValueError("duplicate route identity")
    if not matches:
        return ModelIdentity()
    entry = matches[0]
    return ModelIdentity(entry.canonical_id, entry.source)


def expected_pairs(slots: Sequence[ModelSlot]) -> tuple[tuple[str, str], ...]:
    names = [slot.name for slot in slots]
    if len(names) != 4 or len(set(names)) != 4:
        raise ValueError("collective protocol requires four unique slots")
    return tuple((a, b) for a in names for b in names if a != b)


class Review(BaseModel):
    """One independently persisted pair, not an aggregate batch score."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    reviewer: NonBlank
    target: NonBlank
    correctness: Score
    reasoning: Score
    completeness: Score
    instruction_adherence: Score
    rationale: NonBlank = Field(max_length=2000)
    errors: tuple[ReviewDetail, ...] = Field(default=(), max_length=20)
    recommendations: tuple[ReviewDetail, ...] = Field(default=(), max_length=20)

    @property
    def score(self) -> float:
        """Fixed local weights: 40/25/20/15 percent; never supplied by AI."""
        return (40 * self.correctness + 25 * self.reasoning
                + 20 * self.completeness + 15 * self.instruction_adherence) / 100


@dataclass(frozen=True)
class ReviewEvidence:
    review: Review
    actual_model: ModelIdentity


@dataclass(frozen=True)
class CandidateEvaluation:
    slot: str
    score: float | None
    coverage: int
    expected: int = 3
    disqualified: bool = False


@dataclass(frozen=True)
class Evaluation:
    candidates: tuple[CandidateEvaluation, ...]
    winner: str | None
    reason: str
    tied: tuple[str, ...]
    missing_pairs: tuple[tuple[str, str], ...]
    rejected: tuple[tuple[str, str, str], ...]
    status: str


def evaluate(slots: Sequence[ModelSlot], answers: Mapping[str, ModelIdentity],
             reviews: Sequence[ReviewEvidence],
             ratings: Sequence[CapabilityRating] = (),
             task_type: str = "general") -> Evaluation:
    """Evaluate saved evidence, never fabricate missing scores.

    `answers` contains successful generation identities. Reviewer identities are
    from the review call itself and may differ after fallback. Duplicate pair
    objects are all rejected (not last-write-wins). Ties require comparable
    capability evidence with a unique best rating; otherwise no winner is chosen.
    """
    pairs = expected_pairs(slots)
    names = [slot.name for slot in slots]
    if set(answers) - set(names):
        raise ValueError("unknown answer slot")
    counts = {}
    for item in reviews:
        pair = (item.review.reviewer, item.review.target)
        counts[pair] = counts.get(pair, 0) + 1
    accepted = {}
    rejected = []
    disqualified = set()
    for item in reviews:
        r, identity = item.review, item.actual_model
        pair = (r.reviewer, r.target)
        author = answers.get(r.target, ModelIdentity())
        conflict = (identity.confirmed and author.confirmed
                    and identity.canonical_id == author.canonical_id)
        reason = None
        if pair not in pairs:
            reason = "invalid_pair"
        elif counts[pair] != 1:
            reason = "duplicate_pair"
        elif r.reviewer not in answers or r.target not in answers:
            reason = "missing_answer"
        elif not identity.confirmed or not author.confirmed:
            reason = "unknown_identity"
        elif conflict:
            disqualified.add(r.target)
            reason = "self_review_model"
        if reason:
            rejected.append((*pair, reason))
        else:
            accepted[pair] = item
    # A model contributes at most one vote per target. Reject all correlated
    # votes rather than choosing a favorable one based on arrival order.
    grouped = {}
    for pair, item in accepted.items():
        key = (pair[1], item.actual_model.canonical_id)
        grouped.setdefault(key, []).append(pair)
    for group in grouped.values():
        if len(group) > 1:
            for pair in group:
                accepted.pop(pair)
                rejected.append((*pair, "duplicate_reviewer_model"))
    candidates = []
    exact_scores = {}
    for name in names:
        # Build rational scores from integer components, not rounded floats.
        values = [Fraction(8 * r.correctness + 5 * r.reasoning
                           + 4 * r.completeness + 3 * r.instruction_adherence, 20)
                  for pair, item in accepted.items() if pair[1] == name
                  for r in (item.review,)]
        eligible = (name in answers and answers[name].confirmed
                    and name not in disqualified and len(values) >= 2)
        if eligible:
            exact_scores[name] = median(values)
        candidates.append(CandidateEvaluation(
            name, float(exact_scores[name]) if eligible else None,
            len(values), disqualified=name in disqualified))
    eligible = [c for c in candidates if c.score is not None]
    winner, reason, tied = None, "insufficient_coverage", ()
    if eligible:
        best = max(exact_scores[c.slot] for c in eligible)
        tied = tuple(c.slot for c in eligible if exact_scores[c.slot] == best)
        winner, reason = tied[0], "median"
        if len(tied) > 1:
            records = []
            for name in tied:
                found = [r for r in ratings if r.canonical_id == answers[name].canonical_id
                         and r.task_type == task_type]
                records.append(found[0] if len(found) == 1 else None)
            comparable = (all(r is not None for r in records)
                          and len({(r.methodology, r.scale, r.source, r.higher_is_better)
                                   for r in records if r is not None}) == 1)
            winner, reason = None, "unresolved_capability_tie"
            if comparable:
                choose = max if records[0].higher_is_better else min
                top = choose(r.value for r in records)
                rated = [name for name, r in zip(tied, records) if r.value == top]
                if len(rated) == 1:
                    winner, reason = rated[0], "capability_rating"
    missing = tuple(pair for pair in pairs if pair not in accepted)
    # This is evaluation completeness, not the final session status: synthesis
    # must still succeed before a future orchestrator may report completed.
    status = ("failed" if not answers else
              "completed" if not missing and winner is not None else "partial")
    return Evaluation(tuple(candidates), winner, reason, tied, missing,
                      tuple(sorted(rejected)), status)
