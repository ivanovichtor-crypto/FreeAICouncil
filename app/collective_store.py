"""Protocol 2 storage operations. Every update owns a short transaction."""
import json
from sqlalchemy import select, update as sql_update, func
from .db import CouncilSession, ExpertResponse, utcnow
from .collective_db import CollectiveResult, ReviewBatch, PeerReview
from .reviews import expected_pairs


async def initialize(db, sid, settings):
    from .cohort import session_slots
    parent = await db.get(CouncilSession, sid)
    slots = session_slots(parent, settings)
    for slot in slots:
        db.add(ExpertResponse(session_id=sid, expert_slot=slot.name,
                             requested_provider=slot.provider, requested_model=slot.model))
    await db.flush()
    db.add(CollectiveResult(session_id=sid))
    for slot in slots:
        db.add(ReviewBatch(session_id=sid, reviewer_slot=slot.name))
    for reviewer, target in expected_pairs(slots):
        db.add(PeerReview(session_id=sid, reviewer_slot=reviewer, target_slot=target))


async def get_child(db, model, sid, slot=None, target=None):
    if model in (CollectiveResult, CouncilSession):
        return await db.get(model, sid)
    query = select(model).where(model.session_id == sid)
    if slot is not None:
        query = query.where((model.expert_slot if model is ExpertResponse else model.reviewer_slot) == slot)
    if target is not None:
        query = query.where(model.target_slot == target)
    return (await db.execute(query)).scalar_one()


def metadata(result):
    values = {name: getattr(result, name) for name in (
        'requested_provider', 'requested_model', 'actual_provider', 'actual_model',
        'canonical_model_id', 'identity_source', 'identity_confirmed')}
    return {k:v for k,v in values.items() if v is not None or k not in {'requested_provider','requested_model'}}


async def update(sessions, model, sid, slot=None, target=None, usage=None, **values):
    async with sessions() as db:
        if model is ExpertResponse:
            # Serialize competing writes before reading the row. A received answer
            # and its usage snapshot are one first-success-wins transaction.
            claimed = await db.execute(sql_update(ExpertResponse).where(
                ExpertResponse.session_id == sid, ExpertResponse.expert_slot == slot,
                ExpertResponse.status != 'succeeded',
            ).values(status=ExpertResponse.status))
            if claimed.rowcount == 0:
                await get_child(db, model, sid, slot, target)  # Preserve missing-row errors.
                return False
        if model is CollectiveResult and 'synthesis_status' in values:
            claimed = await db.execute(sql_update(CollectiveResult).where(
                CollectiveResult.session_id == sid, CollectiveResult.synthesis_status != 'succeeded',
            ).values(synthesis_status=CollectiveResult.synthesis_status,
                     updated_at=CollectiveResult.updated_at))
            if claimed.rowcount == 0:
                if await get_child(db, model, sid) is None:
                    raise LookupError('Collective result not found')
                return False
        if model is ReviewBatch:
            claimed = await db.execute(sql_update(ReviewBatch).where(
                ReviewBatch.session_id == sid, ReviewBatch.reviewer_slot == slot,
                ReviewBatch.completed_at.is_(None),
            ).values(status=ReviewBatch.status))
            if claimed.rowcount == 0:
                await get_child(db, model, sid, slot, target)
                return False
        row = await get_child(db, model, sid, slot, target)
        for name, value in values.items():
            setattr(row, name, value)
        if usage is not None:
            # Keep answer dirty until commit (also avoids an early implicit flush).
            with db.no_autoflush:
                await _save_usage(db, sid, slot, usage)
        await db.commit()
        return True


async def _save_usage(db, sid, slot, usage):
    # Atomic JSON update prevents lost parallel snapshot updates.
    await db.execute(sql_update(CouncilSession).where(CouncilSession.id == sid).values(
        config_snapshot=func.json_set(CouncilSession.config_snapshot,
            '$.usage_' + slot, func.json(json.dumps(usage)))))


async def record_attempt(sessions, values):
    """Persist one transport attempt without ever retrying the model call."""
    from .collective_db import ModelCallAttempt
    values = dict(values)
    metadata = values.get("response_metadata")
    if metadata is not None and not isinstance(metadata, str):
        values["response_metadata"] = json.dumps(
            metadata, ensure_ascii=False, separators=(",", ":"))
    async with sessions() as db:
        db.add(ModelCallAttempt(**values))
        await db.commit()


async def read(sessions, model, sid):
    async with sessions() as db:
        return list((await db.scalars(select(model).where(model.session_id == sid))).all())


async def save_review(sessions, sid, review):
    values = review.model_dump(exclude={'reviewer', 'target'})
    values['errors'] = json.dumps(values['errors'], ensure_ascii=False)
    values['recommendations'] = json.dumps(values['recommendations'], ensure_ascii=False)
    await update(sessions, PeerReview, sid, review.reviewer, review.target,
                 status='pending', score=review.score, **values)


async def save_review_package(sessions, sid, reviewer, valid, invalid, result, settings):
    """Commit one running batch and its reviews atomically; ignore any replay.

    The conditional UPDATE is the first SQL statement so concurrent callbacks
    serialize on SQLite's writer lock and only one can claim this batch.
    """
    from .collective_reconcile import reconcile

    async with sessions() as db:
        async with db.begin():
            claimed = await db.execute(sql_update(ReviewBatch).where(
                ReviewBatch.session_id == sid, ReviewBatch.reviewer_slot == reviewer,
                ReviewBatch.status == 'running', ReviewBatch.completed_at.is_(None),
            ).values(status='invalid' if invalid else 'succeeded', completed_at=utcnow(),
                     error_code='invalid_response' if invalid else None, **metadata(result)))
            if claimed.rowcount != 1:
                return False
            targets = set(invalid)
            for review in valid:
                if review.reviewer != reviewer or review.target in targets:
                    raise ValueError('invalid or duplicate review package target')
                targets.add(review.target)
                row = await get_child(db, PeerReview, sid, reviewer, review.target)
                values = review.model_dump(exclude={'reviewer', 'target'})
                values['errors'] = json.dumps(values['errors'], ensure_ascii=False)
                values['recommendations'] = json.dumps(values['recommendations'], ensure_ascii=False)
                for name, value in values.items():
                    setattr(row, name, value)
                row.score, row.status = review.score, 'pending'
            for target in invalid:
                row = await get_child(db, PeerReview, sid, reviewer, target)
                row.status, row.rationale = 'invalid', 'invalid_response'
                row.score = None
                row.correctness = row.reasoning = row.completeness = row.instruction_adherence = None
                row.errors = row.recommendations = None
            await db.flush()
            await reconcile(db, sid, settings)
        return True


async def reconcile_reviews(sessions, sid, settings):
    from .collective_reconcile import reconcile
    async with sessions() as db:
        from .collective_selection import persist_selection
        result = await reconcile(db,sid,settings)
        await persist_selection(db, sid, result)
        await db.commit()
        return result
