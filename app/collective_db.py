"""Persistence only for protocol 2. No orchestration or evaluation rules."""
from datetime import datetime

from sqlalchemy import (String, Text, Integer, Float, Boolean, DateTime, ForeignKey,
                        ForeignKeyConstraint, CheckConstraint, UniqueConstraint)
from sqlalchemy.orm import Mapped, mapped_column

from .db import Base, utcnow

STAGE_STATUSES = "'pending','running','succeeded','failed','skipped','invalid','interrupted'"


class ReviewBatch(Base):
    __tablename__ = 'review_batches'
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    session_id: Mapped[str] = mapped_column(ForeignKey('council_sessions.id', ondelete='CASCADE'))
    reviewer_slot: Mapped[str] = mapped_column(String(50))
    status: Mapped[str] = mapped_column(String(20), server_default='pending')
    requested_provider: Mapped[str|None] = mapped_column(String(50))
    requested_model: Mapped[str|None] = mapped_column(String(150))
    actual_provider: Mapped[str|None] = mapped_column(String(50))
    actual_model: Mapped[str|None] = mapped_column(String(150))
    canonical_model_id: Mapped[str|None] = mapped_column(String(200))
    identity_source: Mapped[str|None] = mapped_column(String(300))
    identity_confirmed: Mapped[bool] = mapped_column(Boolean, server_default='0')
    started_at: Mapped[datetime|None] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime|None] = mapped_column(DateTime(timezone=True))
    error_code: Mapped[str|None] = mapped_column(String(80))
    # Store sanitized application messages, never raw provider payloads.
    error_message: Mapped[str|None] = mapped_column(String(300))
    __table_args__ = (
        UniqueConstraint('session_id', 'reviewer_slot'),
        ForeignKeyConstraint(['session_id', 'reviewer_slot'],
                             ['expert_responses.session_id', 'expert_responses.expert_slot'],
                             ondelete='CASCADE'),
        CheckConstraint(f'status IN ({STAGE_STATUSES})'),
        CheckConstraint("length(trim(reviewer_slot)) > 0"),
        CheckConstraint("identity_confirmed IN (0,1) AND (identity_confirmed=0 OR "
                        "(length(trim(canonical_model_id))>0 AND canonical_model_id IS NOT NULL "
                        "AND length(trim(identity_source))>0 AND identity_source IS NOT NULL))"),
    )


class PeerReview(Base):
    __tablename__ = 'peer_reviews'
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    session_id: Mapped[str] = mapped_column(ForeignKey('council_sessions.id', ondelete='CASCADE'))
    reviewer_slot: Mapped[str] = mapped_column(String(50))
    target_slot: Mapped[str] = mapped_column(String(50))
    status: Mapped[str] = mapped_column(String(20), server_default='pending')
    correctness: Mapped[int|None] = mapped_column(Integer)
    reasoning: Mapped[int|None] = mapped_column(Integer)
    completeness: Mapped[int|None] = mapped_column(Integer)
    instruction_adherence: Mapped[int|None] = mapped_column(Integer)
    # Set from Review.score, never from an AI-supplied total.
    score: Mapped[float|None] = mapped_column(Float)
    rationale: Mapped[str|None] = mapped_column(Text)
    errors: Mapped[str|None] = mapped_column(Text)
    recommendations: Mapped[str|None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)
    __table_args__ = (
        UniqueConstraint('session_id', 'reviewer_slot', 'target_slot'),
        CheckConstraint('reviewer_slot != target_slot'),
        CheckConstraint(f'status IN ({STAGE_STATUSES})'),
        *[CheckConstraint(f'{name} IS NULL OR (typeof({name})=\'integer\' AND {name} BETWEEN 0 AND 100)')
          for name in ('correctness', 'reasoning', 'completeness', 'instruction_adherence')],
        CheckConstraint('score IS NULL OR score BETWEEN 0 AND 100'),
        CheckConstraint("status != 'succeeded' OR (correctness IS NOT NULL AND reasoning IS NOT NULL "
                        "AND completeness IS NOT NULL AND instruction_adherence IS NOT NULL "
                        "AND score IS NOT NULL AND rationale IS NOT NULL AND length(trim(rationale))>0)"),
        ForeignKeyConstraint(['session_id', 'reviewer_slot'],
                             ['expert_responses.session_id', 'expert_responses.expert_slot'], ondelete='CASCADE'),
        ForeignKeyConstraint(['session_id', 'target_slot'],
                             ['expert_responses.session_id', 'expert_responses.expert_slot'], ondelete='CASCADE'),
    )


class CollectiveResult(Base):
    __tablename__ = 'collective_results'
    session_id: Mapped[str] = mapped_column(ForeignKey('council_sessions.id', ondelete='CASCADE'), primary_key=True)
    status: Mapped[str] = mapped_column(String(20), server_default='pending')
    aggregated_scores: Mapped[str|None] = mapped_column(Text)
    review_coverage: Mapped[str|None] = mapped_column(Text)
    winner_slot: Mapped[str|None] = mapped_column(String(50))
    selection_reason: Mapped[str|None] = mapped_column(String(100))
    tied_slots: Mapped[str|None] = mapped_column(Text)
    synthesis_status: Mapped[str] = mapped_column(String(20), server_default='pending')
    final_text: Mapped[str|None] = mapped_column(Text)
    finish_reason: Mapped[str|None] = mapped_column(String(80), nullable=True)
    truncated: Mapped[bool|None] = mapped_column(Boolean, nullable=True)
    actual_provider: Mapped[str|None] = mapped_column(String(50))
    actual_model: Mapped[str|None] = mapped_column(String(150))
    canonical_model_id: Mapped[str|None] = mapped_column(String(200))
    identity_source: Mapped[str|None] = mapped_column(String(300))
    identity_confirmed: Mapped[bool] = mapped_column(Boolean, server_default='0')
    error_code: Mapped[str|None] = mapped_column(String(80))
    error_message: Mapped[str|None] = mapped_column(String(300))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)
    started_at: Mapped[datetime|None] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime|None] = mapped_column(DateTime(timezone=True))
    __table_args__ = (
        CheckConstraint("status IN ('pending','running','completed','partial','failed','interrupted')"),
        CheckConstraint(f'synthesis_status IN ({STAGE_STATUSES})'),
        ForeignKeyConstraint(['session_id', 'winner_slot'],
                             ['expert_responses.session_id', 'expert_responses.expert_slot']),
        CheckConstraint("identity_confirmed IN (0,1) AND (identity_confirmed=0 OR "
                        "(canonical_model_id IS NOT NULL AND length(trim(canonical_model_id))>0 "
                        "AND identity_source IS NOT NULL AND length(trim(identity_source))>0))"),
    )


class ModelCallAttempt(Base):
    """One physical call to a pinned participant model.

    Append-only operational journal; prompts, response bodies and credentials
    are deliberately absent.
    """
    __tablename__ = 'model_call_attempts'
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    session_id: Mapped[str] = mapped_column(
        ForeignKey('council_sessions.id', ondelete='CASCADE'), index=True)
    expert_slot: Mapped[str] = mapped_column(String(50))
    stage: Mapped[str] = mapped_column(String(20))
    requested_model: Mapped[str] = mapped_column(String(150))
    attempt_number: Mapped[int] = mapped_column(Integer)
    succeeded: Mapped[bool] = mapped_column(Boolean, server_default='0')
    http_status: Mapped[int|None] = mapped_column(Integer)
    actual_model: Mapped[str|None] = mapped_column(String(150))
    error_code: Mapped[str|None] = mapped_column(String(80))
    error_message: Mapped[str|None] = mapped_column(String(300))
    response_id: Mapped[str|None] = mapped_column(String(200), nullable=True)
    finish_reason: Mapped[str|None] = mapped_column(String(80), nullable=True)
    response_metadata: Mapped[str|None] = mapped_column(Text, nullable=True)
    prompt_tokens: Mapped[int|None] = mapped_column(Integer)
    completion_tokens: Mapped[int|None] = mapped_column(Integer)
    total_tokens: Mapped[int|None] = mapped_column(Integer)
    usage_source: Mapped[str] = mapped_column(String(30), server_default='unavailable')
    cost: Mapped[str|None] = mapped_column(Text)
    cost_unit: Mapped[str|None] = mapped_column(String(30))
    dispatched: Mapped[bool|None] = mapped_column(Boolean)
    consumption_uncertain: Mapped[bool] = mapped_column(Boolean, server_default='1')
    duration_ms: Mapped[int|None] = mapped_column(Integer)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    __table_args__ = (
        UniqueConstraint('session_id', 'expert_slot', 'stage', 'attempt_number'),
        CheckConstraint("stage IN ('generation','peer_review','synthesis')"),
        CheckConstraint('attempt_number BETWEEN 1 AND 3'),
        CheckConstraint("length(trim(requested_model)) > 0"),
        CheckConstraint("length(trim(expert_slot)) > 0"),
        *[CheckConstraint(f'{name} IS NULL OR {name} >= 0')
          for name in ('prompt_tokens', 'completion_tokens', 'total_tokens',
                       'duration_ms', 'http_status')],
        CheckConstraint('cost IS NULL OR length(trim(cost)) > 0'),
    )
