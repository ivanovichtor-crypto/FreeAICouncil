"""Versioned, secret-free admission snapshot stored in the existing session JSON."""
import json

from pydantic import BaseModel, ConfigDict, model_validator
from .config import ModelSlot, SlotAssignment

WARNING = 'Доступны 3 из 4 независимых участников. Анализ будет выполнен с уменьшенным разнообразием мнений'


class Participant(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')
    slot: ModelSlot
    canonical_id: str


class Excluded(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')
    slot: str
    reason: str


class Cohort(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')
    version: int = 1
    total_slots: int = 4
    participants: tuple[Participant, ...]
    excluded: tuple[Excluded, ...]

    @model_validator(mode='after')
    def validate_snapshot(self):
        names = [p.slot.name for p in self.participants]
        excluded = [p.slot for p in self.excluded]
        identities = [p.canonical_id for p in self.participants]
        if (self.version != 1 or self.total_slots != 4
                or len(names) not in (3, 4) or len(set(names + excluded)) != 4
                or len(names + excluded) != 4
                or len(set(identities)) != len(names)
                or any(not v.strip() for v in identities + names + excluded)):
            raise ValueError('invalid cohort snapshot')
        return self

    @property
    def slots(self):
        return tuple(p.slot for p in self.participants)

    @property
    def assignments(self):
        return tuple(SlotAssignment(p.slot.name, p.slot.routes[0], p.canonical_id)
                     for p in self.participants)

    def public(self):
        names = [s.name for s in self.slots]
        pairs = [(a, b) for a in names for b in names if a != b]
        return dict(active_count=len(names), total_slots=self.total_slots,
                    active_slots=names,
                    participants=[dict(slot=p.slot.name, provider=p.slot.provider,
                                       model=p.slot.model, canonical_id=p.canonical_id)
                                  for p in self.participants],
                    excluded=[e.model_dump() for e in self.excluded],
                    reduced_diversity=len(names) == 3,
                    expected_pairs=pairs, expected_reviews=len(pairs),
                    warning=WARNING if len(names) == 3 else None)


def admit(settings, status=None):
    status = status or settings.readiness_status()
    if not status.admission_ready:
        raise ValueError(status.reason)
    selected = {a.slot: a for a in status.assignments}
    participants, excluded = [], []
    for slot in settings.collective_participants:
        assignment = selected.get(slot.name)
        if assignment is None:
            reason = ('canonical_identity_collision' if slot.name in status.validated_slots
                      else 'insufficient_route_evidence')
            excluded.append(Excluded(slot=slot.name, reason=reason))
            continue
        # Freeze route membership, not live qualification: every attempt still
        # revalidates current evidence against this participant's canonical ID.
        routes = (assignment.route,) + tuple(r for r in slot.routes if r != assignment.route)
        frozen = ModelSlot(slot.name, routes)
        participants.append(Participant(slot=frozen, canonical_id=assignment.canonical_id))
    return Cohort(participants=tuple(participants), excluded=tuple(excluded))


def load(snapshot):
    data = json.loads(snapshot) if isinstance(snapshot, str) else snapshot
    if 'cohort' not in data:
        return None
    return Cohort.model_validate(data['cohort'])


def session_slots(parent, settings):
    cohort = load(parent.config_snapshot)
    return cohort.slots if cohort is not None else settings.collective_participants
