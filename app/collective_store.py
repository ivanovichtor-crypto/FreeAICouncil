"""Protocol 2 storage operations. Every update owns a short transaction."""
import json
from sqlalchemy import select, update as sql_update, func
from .db import CouncilSession, ExpertResponse, utcnow
from .collective_db import CollectiveResult, ReviewBatch, PeerReview
from .reviews import expected_pairs


async def initialize(db, sid, settings):
    for slot in settings.collective_participants:
        db.add(ExpertResponse(session_id=sid, expert_slot=slot.name,
                             requested_provider=slot.provider, requested_model=slot.model))
    await db.flush()
    db.add(CollectiveResult(session_id=sid))
    for slot in settings.collective_participants:
        db.add(ReviewBatch(session_id=sid, reviewer_slot=slot.name))
    for reviewer, target in expected_pairs(settings.collective_participants):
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
        row = await get_child(db, model, sid, slot, target)
        for name, value in values.items():
            setattr(row, name, value)
        if usage is not None:
            # Keep answer dirty until commit (also avoids an early implicit flush).
            with db.no_autoflush:
                await _save_usage(db, sid, slot, usage)
        await db.commit()


async def _save_usage(db, sid, slot, usage):
    # Atomic JSON update prevents lost parallel snapshot updates.
    await db.execute(sql_update(CouncilSession).where(CouncilSession.id == sid).values(
        config_snapshot=func.json_set(CouncilSession.config_snapshot,
            '$.usage_' + slot, func.json(json.dumps(usage)))))


async def read(sessions, model, sid):
    async with sessions() as db:
        return list((await db.scalars(select(model).where(model.session_id == sid))).all())


async def save_review(sessions, sid, review):
    values = review.model_dump(exclude={'reviewer', 'target'})
    values['errors'] = json.dumps(values['errors'], ensure_ascii=False)
    values['recommendations'] = json.dumps(values['recommendations'], ensure_ascii=False)
    await update(sessions, PeerReview, sid, review.reviewer, review.target,
                 status='pending', score=review.score, **values)


async def reconcile_reviews(sessions, sid, settings):
    from .collective_reconcile import reconcile
    async with sessions() as db:
        result = await reconcile(db,sid,settings)
        await db.commit()
        return result
