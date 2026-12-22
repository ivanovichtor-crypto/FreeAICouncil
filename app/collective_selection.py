"""Selection persistence and restart policy; callers own the transaction."""
import json
from dataclasses import asdict

from sqlalchemy import select, update

from .collective_db import CollectiveResult, PeerReview, ReviewBatch
from .db import CouncilSession, ExpertResponse, utcnow, elapsed_ms
from .collective_reconcile import reconcile


def selection_values(evaluation):
    return dict(aggregated_scores=json.dumps([asdict(c) for c in evaluation.candidates]),
                review_coverage=json.dumps(dict(missing=evaluation.missing_pairs,
                                                rejected=evaluation.rejected)),
                winner_slot=evaluation.winner, selection_reason=evaluation.reason,
                tied_slots=json.dumps(evaluation.tied))


def selection_complete(result):
    """NULL winner is intentional for ties and insufficient coverage."""
    if result is None or not result.selection_reason:
        return False
    try:
        scores = json.loads(result.aggregated_scores)
        coverage = json.loads(result.review_coverage)
        tied = json.loads(result.tied_slots)
    except (TypeError, ValueError):
        return False
    if not (isinstance(scores, list) and scores
            and all(isinstance(c, dict) and {'slot', 'score', 'coverage', 'expected',
                                             'disqualified'} <= c.keys() for c in scores)
            and isinstance(coverage, dict)
            and all(isinstance(coverage.get(k), list) for k in ('missing', 'rejected'))
            and isinstance(tied, list) and all(isinstance(s, str) for s in tied)):
        return False
    names = [c['slot'] for c in scores]
    if (not all(isinstance(name, str) and name.strip() for name in names)
            or len(names) != len(set(names)) or len(tied) != len(set(tied))
            or not set(tied) <= set(names)):
        return False
    if result.selection_reason == 'multiple_finalists':
        return result.winner_slot is None and len(tied) >= 2
    if result.selection_reason in {'median', 'capability_rating'}:
        return result.winner_slot in names and result.winner_slot in tied
    if result.selection_reason == 'unresolved_capability_tie':
        return result.winner_slot is None and len(tied) >= 2
    if result.selection_reason == 'insufficient_coverage':
        return result.winner_slot is None and not tied
    return False


async def persist_selection(db, sid, evaluation):
    """Store all five fields together, without committing or replacing a saved choice."""
    result = await db.get(CollectiveResult, sid)
    if result is not None and not selection_complete(result):
        values = selection_values(evaluation)
        if all(getattr(result, key) is None or equivalent(getattr(result, key), value)
               for key, value in values.items()):
            for key, value in values.items():
                setattr(result, key, value)
    return result


def equivalent(left, right):
    """Compare stored JSON independent of participant/evidence iteration order."""
    def normalized(value, collection=True):
        if isinstance(value, list):
            items = [normalized(v, False) for v in value]
            # Outer evidence collections are unordered, but reviewer/target
            # positions inside directed pairs and rejection triples are not.
            return sorted(items, key=repr) if collection else items
        if isinstance(value, dict):
            return {k: normalized(v) for k, v in value.items()}
        return value
    try:
        return normalized(json.loads(left)) == normalized(json.loads(right))
    except (TypeError, ValueError):
        return left == right


async def recover_session(db, sid, settings):
    """Recover one v2 council atomically, without AI. Caller commits or rolls back."""
    claimed = await db.execute(update(CouncilSession).where(
        CouncilSession.id == sid, CouncilSession.protocol_version == 2,
        CouncilSession.status.in_(['pending', 'running']),
    ).values(status=CouncilSession.status, updated_at=CouncilSession.updated_at))
    if claimed.rowcount != 1:
        return
    parent = await db.get(CouncilSession, sid)
    answers = list((await db.scalars(select(ExpertResponse).where(
        ExpertResponse.session_id == sid))).all())
    result = await db.get(CollectiveResult, sid)
    names = [slot.name for slot in settings.collective_participants]
    try:
        snapshot_slots = json.loads(parent.config_snapshot).get('slots')
    except (TypeError, ValueError, AttributeError):
        snapshot_slots = None
    from .cohort import load
    try:
        cohort = load(parent.config_snapshot)
    except (TypeError, ValueError):
        cohort = None
        names = []  # A malformed new snapshot must never fall back to legacy.
    if cohort is not None:
        names = [slot.name for slot in cohort.slots]
    expected_count = len(names) if cohort is not None else 4
    matches = (isinstance(snapshot_slots, list) and len(snapshot_slots) == expected_count
               and all(isinstance(s, str) for s in snapshot_slots)
               and len(set(snapshot_slots)) == expected_count and set(snapshot_slots) == set(names)
               and len(answers) == expected_count and {a.expert_slot for a in answers} == set(names))
    saved = selection_complete(result)
    evaluation = await reconcile(db, sid, settings) if matches else None
    conflict = False
    if evaluation is not None and result is not None:
        values = selection_values(evaluation)
        # Existing complete selection is immutable, even if today's evidence/config differs.
        if saved:
            conflict = any(not equivalent(getattr(result, k), v) for k, v in values.items())
        else:
            # Do not silently replace a partially saved, contradictory result.
            conflict = any(getattr(result, k) is not None and not equivalent(getattr(result, k), v)
                           for k, v in values.items())
            if not conflict:
                await persist_selection(db, sid, evaluation)
    status, code, message = 'interrupted', 'process_interrupted', 'Process stopped before completion'
    useful = any(a.status == 'succeeded' and (a.text or '').strip() for a in answers)
    if not matches:
        if snapshot_slots is not None:
            code, message = 'participant_mismatch', 'Saved participants do not match current configuration'
        else:
            message = 'Process stopped; participant snapshot unavailable for recovery'
    # Unfinished children keep the interruption cause even when a complete tie
    # clears the top-level error metadata for a normal outcome.
    child_code, child_message = code, message
    if (matches and evaluation is not None and result is not None and not conflict
            and result.synthesis_status in {'pending', 'skipped'} and result.started_at is None
            and result.final_text is None and result.canonical_model_id is None
            and result.actual_provider is None and result.actual_model is None
            and result.identity_source is None and not result.identity_confirmed
            and result.status in {'pending', 'running'}):
        if result.selection_reason == 'multiple_finalists':
            status = 'completed' if evaluation.status == 'completed' else 'partial'
            if status == 'completed':
                code = message = None
        elif result.selection_reason == 'insufficient_coverage' and useful:
            status = 'partial'
    now = utcnow()
    for answer in answers:
        if answer.status in {'pending', 'running'}:
            answer.status = 'failed' if answer.status == 'running' else 'skipped'
            answer.error_code, answer.error_message = child_code, child_message
            answer.finished_at = now
            answer.duration_ms = elapsed_ms(answer.started_at, now)
    for model in (ReviewBatch, PeerReview):
        for child in (await db.scalars(select(model).where(model.session_id == sid))).all():
            if child.status in {'pending', 'running'}:
                child.status = 'failed' if child.status == 'running' else 'skipped'
                if model is ReviewBatch:
                    child.error_code, child.error_message = child_code, child_message
                    child.completed_at = now
                else:
                    child.rationale = child_code
    if result is not None:
        result.status, result.completed_at = status, now
        result.error_code, result.error_message = code, message
        if result.synthesis_status in {'pending', 'running'}:
            result.synthesis_status = ('failed' if result.synthesis_status == 'running'
                                       else 'skipped')
    parent.status, parent.phase = status, 'finished'
    parent.error_code, parent.error_message = code, message
    parent.finished_at, parent.duration_ms = now, elapsed_ms(parent.started_at, now)
