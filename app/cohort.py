"""Versioned, secret-free snapshot of the four fixed participants."""
import json

from pydantic import BaseModel, ConfigDict, model_validator

from .config import ModelSlot, RouteAssignment


class Participant(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    slot: ModelSlot
    canonical_id: str


class Excluded(BaseModel):
    """Retained only as an empty response shape for the existing frontend."""
    model_config = ConfigDict(frozen=True, extra='forbid')
    slot: str
    reason: str


class Cohort(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')
    version: int = 1
    total_slots: int = 4
    participants: tuple[Participant, ...]
    excluded: tuple[Excluded, ...] = ()

    @model_validator(mode='after')
    def validate_snapshot(self):
        names = [p.slot.name for p in self.participants]
        identities = [p.canonical_id for p in self.participants]
        if (self.version != 1 or self.total_slots != 4
                or len(names) != 4 or len(set(names)) != 4
                or len(set(identities)) != 4
                or any(not value.strip()
                       for value in [*identities, *names])):
            raise ValueError('invalid cohort snapshot')
        return self

    @property
    def slots(self):
        return tuple(p.slot for p in self.participants)

    @property
    def assignments(self):
        return tuple(RouteAssignment(p.slot.name, p.slot.routes[0], p.canonical_id)
                     for p in self.participants)

    def public(self):
        names = [slot.name for slot in self.slots]
        pairs = [(a, b) for a in names for b in names if a != b]
        return dict(active_count=len(names), total_slots=self.total_slots,
                    active_slots=names,
                    participants=[dict(slot=p.slot.name, provider=p.slot.provider,
                                       model=p.slot.model, canonical_id=p.canonical_id)
                                  for p in self.participants],
                    excluded=[],
                    reduced_diversity=False,
                    expected_pairs=pairs, expected_reviews=len(pairs),
                    warning=None)


def admit(settings, status=None):
    status = status or settings.readiness_status()
    if not status.admission_ready:
        raise ValueError(status.reason)
    selected = {assignment.slot: assignment for assignment in status.assignments}
    participants = []
    for slot in settings.collective_participants:
        assignment = selected.get(slot.name)
        if assignment is None:
            raise ValueError("incomplete fixed participant configuration")
        participants.append(Participant(slot=slot, canonical_id=assignment.canonical_id))
    return Cohort(participants=tuple(participants), excluded=())


def load(snapshot):
    data = json.loads(snapshot) if isinstance(snapshot, str) else snapshot
    if 'cohort' not in data:
        return None
    return Cohort.model_validate(data['cohort'])


def session_slots(parent, settings):
    cohort = load(parent.config_snapshot)
    return cohort.slots if cohort is not None else settings.collective_participants
