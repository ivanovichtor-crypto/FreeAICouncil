"""Reapply the pure evaluator to persisted evidence in a single transaction."""
import json
from sqlalchemy import select
from .db import ExpertResponse, CouncilSession
from .collective_db import PeerReview, ReviewBatch
from .reviews import ModelIdentity, Review, ReviewEvidence, evaluate


async def reconcile(db, sid, settings):
    answers = list((await db.scalars(select(ExpertResponse).where(ExpertResponse.session_id==sid))).all())
    parent=await db.get(CouncilSession,sid)
    from .cohort import load, session_slots
    cohort = load(parent.config_snapshot)
    bindings = {p.slot.name: p.canonical_id for p in cohort.participants} if cohort else None

    def admitted_identity(slot, row):
        if (not row.identity_confirmed
                or (bindings is not None and bindings.get(slot) != row.canonical_model_id)):
            return ModelIdentity()
        return ModelIdentity(row.canonical_model_id, row.identity_source)

    identities = {a.expert_slot: admitted_identity(a.expert_slot, a)
                  for a in answers if a.status=='succeeded'}
    batches = {b.reviewer_slot:b for b in (await db.scalars(select(ReviewBatch).where(ReviewBatch.session_id==sid))).all()}
    rows = list((await db.scalars(select(PeerReview).where(PeerReview.session_id==sid))).all())
    evidence=[]
    for row in rows:
        batch=batches.get(row.reviewer_slot)
        if ((row.status == 'invalid' and row.rationale == 'invalid_response')
                or row.score is None or batch is None or batch.completed_at is None
                or batch.status not in {'succeeded', 'invalid'}):
            continue
        review=Review.model_validate_json(json.dumps(dict(reviewer=row.reviewer_slot,target=row.target_slot,
            correctness=row.correctness,reasoning=row.reasoning,completeness=row.completeness,
            instruction_adherence=row.instruction_adherence,rationale=row.rationale,
            errors=json.loads(row.errors or '[]'),recommendations=json.loads(row.recommendations or '[]'))))
        identity=admitted_identity(row.reviewer_slot, batch)
        evidence.append(ReviewEvidence(review,identity))
    evaluation=evaluate(session_slots(parent, settings),identities,evidence,settings.capability_ratings,parent.task_type)
    rejected={(r,t):reason for r,t,reason in evaluation.rejected}
    for row in rows:
        batch = batches.get(row.reviewer_slot)
        if (row.status == 'succeeded' and (batch is None or batch.completed_at is None
                or batch.status not in {'succeeded', 'invalid'})):
            row.status = 'invalid'
        if (not (row.status == 'invalid' and row.rationale == 'invalid_response')
                and row.score is not None and batch is not None
                and batch.completed_at is not None and batch.status in {'succeeded', 'invalid'}):
            reason=rejected.get((row.reviewer_slot,row.target_slot))
            if reason:
                row.status='invalid'
                # Preserve original rationale; rejection is derived separately in coverage.
            else:
                row.status='succeeded'
    return evaluation
