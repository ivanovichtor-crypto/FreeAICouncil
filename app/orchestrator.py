
import asyncio
import logging
import anyio
import time

from sqlalchemy import select
from sqlalchemy.exc import OperationalError, SQLAlchemyError

from .db import (CouncilSession, ExpertResponse, JudgeResponse, utcnow, elapsed_ms,
                 allow_db_cancellation)
from .ai import AIError, truncation_state
from .budget import BUDGET_LIMIT_CODES


log = logging.getLogger("council")

class FinalizationFailure(Exception):
    """A finalization attempt exhausted its policy; do not reclassify it."""


EXPERT_SYSTEM = (
    "Ты эксперт: дай самостоятельный, аргументированный ответ на вопрос. "
    "Не утверждай неподтверждённое как факт."
)


def generation_system(slot_name, generation_output_tokens):
    return (
        EXPERT_SYSTEM + f' Работай независимо как участник {slot_name}. '
        f'Ответь непосредственно на вопрос; максимум {generation_output_tokens} '
        'выходных токенов. Для программирования предоставляй согласованный код; '
        'не выдумывай результаты тестов.'
    )



class Orchestrator:
    def __init__(self, settings, sessions, ai, semaphore):
        self.s = settings
        self.sessions = sessions
        self.ai = ai
        self.sem = semaphore

    async def run(self, sid):
        start = time.monotonic()
        try:
            # Covers both stages, semaphore waits and ordinary DB work.
            async with asyncio.timeout(self.s.council_budget):
                await self._run(sid, start)
        except FinalizationFailure as exc:
            raise exc.__cause__ from exc
        except asyncio.CancelledError:
            await self._settle_cause(sid, "interrupted", "process_interrupted",
                                     "Execution stopped", start)
            raise
        except TimeoutError:
            await self._settle_cause(sid, None, "deadline_exceeded",
                                     "Council time budget exceeded", start)
        except Exception:
            # Session boundary: log unexpected failures, never treat them as success.
            log.exception("council internal failure session=%s", sid)
            await self._settle_cause(sid, None, "internal_error",
                                     "Council processing failed", start)

    persistence_timeout = 10.0

    @staticmethod
    async def _await_owned(task):
        """Drain owned work before propagating even repeated caller cancellation."""
        cancelled = False
        while not task.done():
            try:
                await asyncio.shield(task)
                break
            except asyncio.CancelledError:
                cancelled = True
                # Keep the first cancellation observable, then shield only the
                # repeated-cancellation drain to avoid level-cancellation spin.
                with anyio.CancelScope(shield=True):
                    while not task.done():
                        try:
                            await asyncio.shield(task)
                        except asyncio.CancelledError:
                            cancelled = True
        task.result()
        if cancelled:
            raise asyncio.CancelledError

    async def _persist_answer(self, save, name):
        async def bounded():
            # No AI work here: only a short, cancellation-safe persistence allowance.
            async with asyncio.timeout(self.persistence_timeout):
                with allow_db_cancellation():
                    await save()

        await self._await_owned(asyncio.create_task(bounded(), name=name))

    async def _recover_persisted_answer(self, sid, slot):
        """Read a committed answer back through a fresh session.

        A timeout or close error leaves the save session in an unknown state
        even though SQLite may already contain the committed answer.  Verify
        the durable row instead of trusting that session; any verification
        error means the commit is not confirmed.
        """
        from .reviews import ModelIdentity
        try:
            async with self.sessions() as db:
                row = (await db.execute(select(ExpertResponse).where(
                    ExpertResponse.session_id == sid,
                    ExpertResponse.expert_slot == slot,
                ))).scalar_one_or_none()
                if row is None or row.status != 'succeeded' or not (row.text or '').strip():
                    return None
                model_identity = (ModelIdentity(row.canonical_model_id, row.identity_source)
                                  if row.identity_confirmed else ModelIdentity())
                return row.text.strip(), model_identity
        except Exception:
            log.exception('durable answer verification failed session=%s slot=%s', sid, slot)
            return None

    async def _recover_persisted_review(self, sid, reviewer, valid, invalid, evidence):
        """Confirm a committed review package and merge its durable evidence.

        A close error can occur after the package transaction commits.  Read
        the batch and every expected review through a fresh session, rebuild
        the evidence from SQLite, and append only pairs that are absent from
        the local list.  The review response is never assumed to be persisted:
        every expected valid and invalid target must be present with the state
        written by the package transaction.
        """
        import json
        from .collective_db import PeerReview, ReviewBatch
        from .reviews import ModelIdentity, Review, ReviewEvidence
        expected_status = 'invalid' if invalid else 'succeeded'
        try:
            async with self.sessions() as db:
                batch = (await db.execute(select(ReviewBatch).where(
                    ReviewBatch.session_id == sid,
                    ReviewBatch.reviewer_slot == reviewer,
                ))).scalar_one_or_none()
                if (batch is None or batch.completed_at is None
                        or batch.status != expected_status):
                    return False
                rows = list((await db.scalars(select(PeerReview).where(
                    PeerReview.session_id == sid,
                    PeerReview.reviewer_slot == reviewer,
                ))).all())
                by_target = {row.target_slot: row for row in rows}
                model_identity = (ModelIdentity(batch.canonical_model_id, batch.identity_source)
                                  if batch.identity_confirmed else ModelIdentity())
                recovered = []
                for item in valid:
                    row = by_target.get(item.target)
                    if (row is None or row.status not in {'succeeded', 'invalid'}
                            or row.score is None
                            or (row.status == 'invalid'
                                and (not (row.rationale or '').strip()
                                     or row.rationale == 'invalid_response'))):
                        return False
                    recovered.append(ReviewEvidence(
                        Review.model_validate_json(json.dumps(dict(
                            reviewer=row.reviewer_slot,
                            target=row.target_slot,
                            correctness=row.correctness,
                            reasoning=row.reasoning,
                            completeness=row.completeness,
                            instruction_adherence=row.instruction_adherence,
                            rationale=row.rationale,
                            errors=json.loads(row.errors or '[]'),
                            recommendations=json.loads(row.recommendations or '[]'),
                        ))),
                        model_identity,
                    ))
                for target in invalid:
                    row = by_target.get(target)
                    if (row is None or row.status != 'invalid'
                            or row.rationale != 'invalid_response'
                            or row.score is not None):
                        return False
        except Exception:
            log.exception('durable review verification failed session=%s slot=%s', sid, reviewer)
            return False

        known = {(item.review.reviewer, item.review.target) for item in evidence}
        for item in recovered:
            pair = (item.review.reviewer, item.review.target)
            if pair not in known:
                evidence.append(item)
                known.add(pair)
        return True

    finalization_timeout = 10.0
    finalization_attempts = 4
    finalization_retry_delay = 0.25

    async def _settle(self, sid, status, code, msg, start):
        async def save():
            try:
                # One allowance for all attempts and backoff, not extra AI time.
                async with asyncio.timeout(self.finalization_timeout):
                    for attempt in range(self.finalization_attempts):
                        try:
                            async with asyncio.timeout(
                                self.finalization_timeout / self.finalization_attempts
                            ):
                                await self._finish(sid, status, code, msg, start)
                            return
                        except (OperationalError, TimeoutError):
                            # _finish opens a fresh transaction on every attempt.
                            log.warning(
                                "finalization write failed session=%s cause=%s attempt=%s",
                                sid, code, attempt + 1, exc_info=True,
                            )
                            if attempt + 1 == self.finalization_attempts:
                                raise
                            await asyncio.sleep(self.finalization_retry_delay * 2 ** attempt)
            except (OperationalError, TimeoutError):
                log.exception("finalization retries exhausted session=%s cause=%s", sid, code)
                raise

        # Keep the registered council alive until persistence succeeds or exhausts
        # its bounds, including when shutdown cancels the owner repeatedly.
        await self._await_owned(asyncio.create_task(save(), name=f"{sid}-finalize"))

    async def _settle_checked(self, *args):
        """Single finalization boundary: never reclassify an exhausted write."""
        try:
            await self._settle(*args)
        except Exception as exc:
            raise FinalizationFailure('Council finalization failed') from exc

    async def _settle_cause(self, *args):
        """Unwrap a finalization failure at the owner boundary."""
        try:
            await self._settle_checked(*args)
        except FinalizationFailure as exc:
            raise exc.__cause__ from exc

    async def _run(self, sid, start):
        from .collective_ai import CollectiveAI
        from .collective_db import CollectiveResult, ReviewBatch, PeerReview
        from .collective_store import update, read, metadata, save_review
        from .peer_review import blind_package, parse_package, review_system, synthesis_system
        from .reviews import ModelIdentity, ReviewEvidence, evaluate
        import json

        settle = self._settle_checked

        from .cohort import load, session_slots
        async with self.sessions() as db:
            row = await db.get(CouncilSession, sid)
            if row is None or row.status != 'pending':
                return
            if row.protocol_version != 2:
                raise AIError('legacy_execution_disabled', 'Historical sessions cannot be executed')
            row.status, row.phase, row.started_at = 'running', 'generation', utcnow()
            question, task_type = row.question, row.task_type
            cohort = load(row.config_snapshot)
            slots = session_slots(row, self.s)
            await db.commit()
        from .collective_store import record_attempt

        async def save_attempt(values):
            await record_attempt(self.sessions, values)

        dispatch = CollectiveAI(
            self.s, self.ai, self.sem, cohort=cohort,
            record_attempt=save_attempt, session_id=sid,
        )
        answers, identities, evidence = {}, {}, []

        def identity(result):
            return ModelIdentity(result.canonical_model_id, result.identity_source) if result.identity_confirmed else ModelIdentity()

        local_cancellation = False
        saved_batches = set()

        async def isolated_dispatch(operation, name):
            """Run one dispatch as an owned child, observing self-cancellation as data."""
            task = asyncio.create_task(operation(), name=name)
            try:
                result = (await asyncio.gather(task, return_exceptions=True))[0]
            except asyncio.CancelledError:
                if not task.done():
                    task.cancel()
                await self._await_owned(asyncio.gather(task, return_exceptions=True))
                raise
            return result

        async def parallel(stage, operation):
            nonlocal local_cancellation
            tasks = [asyncio.create_task(operation(slot), name=f'{sid}-{slot.name}') for slot in slots]
            try:
                done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
                for task in tasks:
                    if task in done and not task.cancelled() and task.exception() is not None:
                        raise task.exception()
                results = await asyncio.gather(*tasks, return_exceptions=True)
                for slot, result in zip(slots, results):
                    if isinstance(result, asyncio.CancelledError):
                        local_cancellation = True
                        if stage == 'generation':
                            await self._expert_fail(sid, slot, 'cancelled', 'Participant task was cancelled', start)
                        elif slot.name not in saved_batches:
                            await update(self.sessions, ReviewBatch, sid, slot.name, status='failed',
                                         error_code='cancelled', completed_at=utcnow())
                    elif isinstance(result, BaseException):
                        raise result
            finally:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await self._await_owned(asyncio.gather(*tasks, return_exceptions=True))

        async def generation(slot):
            t = time.monotonic()
            try:
                await update(self.sessions, ExpertResponse, sid, slot.name, status='running', started_at=utcnow())
                deadline = t + self.s.expert_budget
                async with asyncio.timeout(self._remaining(deadline)):
                    system = generation_system(slot.name, self.s.generation_output_tokens)
                    async def received(result):
                        async def save():
                            if not result.text.strip():
                                raise AIError('empty_response', 'Empty participant answer')
                            saved = await update(self.sessions, ExpertResponse, sid, slot.name,
                                         status='succeeded', text=result.text.strip(),
                                         finish_reason=result.finish_reason,
                                         truncated=truncation_state(result.finish_reason) is True,
                                         finished_at=utcnow(), duration_ms=int((time.monotonic()-t)*1000),
                                         usage={key:getattr(result,key) for key in ('prompt_tokens','completion_tokens','total_tokens','usage_source')},
                                         **metadata(result))
                            if not saved:
                                raise RuntimeError('Participant answer already persisted')
                            answers[slot.name], identities[slot.name] = result.text.strip(), identity(result)
                        try:
                            await self._persist_answer(save, f'{sid}-{slot.name}-save')
                        except Exception:
                            # COMMIT may have succeeded before a timeout/close error.
                            # Recover only a confirmed durable answer; otherwise keep
                            # the existing failure path and never repeat the AI call.
                            recovered = await self._recover_persisted_answer(sid, slot.name)
                            if recovered is None:
                                raise
                            if slot.name not in answers:
                                answers[slot.name], identities[slot.name] = recovered
                    await dispatch.generate(slot.name, 'generation', system, question,
                                            self.s.generation_output_tokens, on_received=received,
                                            deadline=deadline)
            except asyncio.CancelledError:
                raise
            except SQLAlchemyError:
                raise
            except (AIError, TimeoutError) as exc:
                await self._expert_fail(sid, slot, getattr(exc, 'code', 'timeout'),
                                        getattr(exc, 'message', 'Participant time budget exceeded'), t)
            except Exception:
                log.exception('participant failure session=%s slot=%s', sid, slot.name)
                await self._expert_fail(sid, slot, 'internal_error', 'Participant processing failed', t)

        await parallel('generation', generation)
        await update(self.sessions, CouncilSession, sid, phase='peer_review')

        async def review(slot):
            if slot.name not in answers or len(answers) < 2:
                await update(self.sessions, ReviewBatch, sid, slot.name, status='skipped',
                             error_code='missing_answer', completed_at=utcnow())
                return
            try:
                await update(self.sessions, ReviewBatch, sid, slot.name, status='running', started_at=utcnow())
                prompt, mapping = blind_package(question, answers, slot.name)
                async def received(result):
                    valid, invalid = parse_package(result.text, slot.name, mapping)
                    async def save():
                        from .collective_store import save_review_package
                        saved = await save_review_package(
                            self.sessions, sid, slot.name, valid, invalid, result, self.s)
                        if saved:
                            saved_batches.add(slot.name)
                            evidence.extend(ReviewEvidence(item, identity(result)) for item in valid)
                    try:
                        await self._persist_answer(save, f'{sid}-{slot.name}-review-save')
                    except Exception:
                        # COMMIT may have succeeded before a timeout/close error.
                        # Recover only the durable package and merge actual saved
                        # reviews; otherwise keep the existing failure path and
                        # never repeat the AI call.
                        recovered = await self._recover_persisted_review(
                            sid, slot.name, valid, invalid, evidence)
                        if not recovered:
                            raise
                        saved_batches.add(slot.name)
                deadline = time.monotonic() + self.s.expert_budget
                async with asyncio.timeout(self._remaining(deadline)):
                    await dispatch.generate(slot.name, 'peer_review',
                                            review_system(), prompt, self.s.review_output_tokens,
                                            on_received=received, deadline=deadline)
            except asyncio.CancelledError:
                raise
            except SQLAlchemyError:
                log.exception('review persistence failure session=%s slot=%s', sid, slot.name)
                await update(self.sessions, ReviewBatch, sid, slot.name, status='failed',
                             error_code='storage_error', completed_at=utcnow())
            except (AIError, TimeoutError) as exc:
                error_code = getattr(exc, 'code', 'timeout')
                error_message = getattr(exc, 'message', None) or str(exc)
                await update(self.sessions, ReviewBatch, sid, slot.name, status='failed',
                             error_code=error_code, error_message=error_message,
                             completed_at=utcnow())
            except Exception:
                log.exception('review failure session=%s slot=%s', sid, slot.name)
                await update(self.sessions, ReviewBatch, sid, slot.name, status='failed',
                             error_code='internal_error', completed_at=utcnow())

        await parallel('peer_review', review)
        from .collective_store import reconcile_reviews
        evaluation = await reconcile_reviews(self.sessions,sid,self.s)
        for reviewer, target, reason in evaluation.rejected:
            await update(self.sessions, PeerReview, sid, reviewer, target, status='invalid')
        for reviewer, target in evaluation.missing_pairs:
            async with self.sessions() as db:
                from .collective_store import get_child
                item = await get_child(db, PeerReview, sid, reviewer, target)
                if item.status == 'pending':
                    item.status, item.rationale = 'skipped', 'missing_review'
                    await db.commit()
        await update(self.sessions, CollectiveResult, sid, status='running')
        failed_answers = await read(self.sessions,ExpertResponse,sid)
        failed_batches = await read(self.sessions,ReviewBatch,sid)
        budget_failure = next(
            (r for r in [*failed_answers, *failed_batches]
             if r.error_code in BUDGET_LIMIT_CODES),
            None,
        )
        budget_limited = budget_failure is not None
        budget_code = budget_failure.error_code if budget_limited else None
        budget_message = (
            budget_failure.error_message or 'Council token budget exceeded'
            if budget_limited else None
        )
        if evaluation.winner is None:
            if evaluation.reason == 'multiple_finalists':
                await update(self.sessions, CollectiveResult, sid, synthesis_status='skipped',
                             final_text=None, error_code=None, error_message=None)
                status = ('completed' if evaluation.status == 'completed'
                          and not local_cancellation and not budget_limited else 'partial')
                await settle(sid, status, budget_code, budget_message, start)
            else:
                await update(self.sessions, CollectiveResult, sid, synthesis_status='skipped',
                             error_code=evaluation.reason)
                await settle(
                    sid, None,
                    budget_code if budget_limited else evaluation.reason,
                    budget_message if budget_limited else 'No independently established winner',
                    start,
                )
            return
        winner = identities[evaluation.winner].canonical_id
        slot = next(slot for slot in slots if slot.name == evaluation.winner)
        try:
            await update(self.sessions, CouncilSession, sid, phase='synthesis')
            await update(self.sessions, CollectiveResult, sid, synthesis_status='running', started_at=utcnow())
            rejected = {(r,t) for r,t,_ in evaluation.rejected}
            accepted = [e for e in evidence if (e.review.reviewer,e.review.target) not in rejected]
            prompt = self._synthesis_input(question, answers, accepted, evaluation)
            async def received(result):
                async def save():
                    if not result.text.strip():
                        raise AIError('empty_response', 'Empty synthesis')
                    values = metadata(result)
                    values.pop('requested_provider', None)
                    values.pop('requested_model', None)
                    await update(self.sessions, CollectiveResult, sid, synthesis_status='succeeded',
                                 final_text=result.text.strip(),
                                 finish_reason=result.finish_reason,
                                 truncated=truncation_state(result.finish_reason),
                                 completed_at=utcnow(), **values)
                await self._persist_answer(save, f'{sid}-synthesis-save')
            deadline = time.monotonic() + self.s.judge_budget
            async with asyncio.timeout(self._remaining(deadline)):
                result = await isolated_dispatch(
                    lambda: dispatch.generate(slot.name, 'synthesis',
                                              synthesis_system(), prompt, self.s.synthesis_output_tokens,
                                              winner=winner, on_received=received,
                                              deadline=deadline),
                    f'{sid}-synthesis')
            if isinstance(result, asyncio.CancelledError):
                # A saved result remains durable even if later accounting was cancelled.
                async with self.sessions() as db:
                    collective = await db.get(CollectiveResult, sid)
                    already_saved = collective.synthesis_status == 'succeeded'
                if not already_saved:
                    await update(self.sessions, CollectiveResult, sid, synthesis_status='failed',
                                 error_code='cancelled', completed_at=utcnow())
                await settle(sid, 'partial', 'cancelled', 'Synthesis operation was cancelled', start)
                return
            if isinstance(result, BaseException):
                raise result
            await settle(sid, 'completed' if evaluation.status == 'completed' and not local_cancellation else 'partial',
                               budget_code, budget_message, start)
        except (AIError, TimeoutError) as exc:
            code = getattr(exc, 'code', 'timeout')
            message = (getattr(exc, 'message', None)
                       or 'Corrective synthesis could not complete')
            async with self.sessions() as db:
                collective = await db.get(CollectiveResult, sid)
                already_saved = collective.synthesis_status == 'succeeded'
            if not already_saved:
                await update(self.sessions, CollectiveResult, sid, synthesis_status='failed', error_code=code,
                             error_message=message, completed_at=utcnow())
            await settle(sid, 'partial', code, message, start)

    @staticmethod
    def _synthesis_input(question, answers, evidence, evaluation):
        import json
        from dataclasses import asdict
        return json.dumps(dict(question=question, answers=answers,
                               reviews=[item.review.model_dump() for item in evidence],
                               evaluation=asdict(evaluation)), ensure_ascii=False)

    @staticmethod
    def _remaining(deadline):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError('Council time budget exceeded')
        return remaining

    async def _expert_fail(self, sid, slot, code, msg, t):
        from .collective_store import get_child
        async with self.sessions() as db:
            row = await get_child(db, ExpertResponse, sid, slot.name)
            if row.status not in {'pending', 'running'}:
                return
            row.status, row.error_code, row.error_message = 'failed', code, msg
            row.finished_at = utcnow()
            row.duration_ms = int((time.monotonic()-t)*1000)
            await db.commit()

    async def _finish(self, sid, status, code, msg, start):
        from sqlalchemy import update as sql_update
        async with self.sessions() as db:
            # Claim the SQLite write lock before reading any state. The conditional
            # no-op also rechecks terminality after another finalizer commits; all
            # child changes and the claim roll back together if finalization fails.
            claimed = await db.execute(sql_update(CouncilSession).where(
                CouncilSession.id == sid,
                CouncilSession.status.not_in({"completed", "partial", "failed", "interrupted"}),
            ).values(status=CouncilSession.status, updated_at=CouncilSession.updated_at))
            if claimed.rowcount != 1:
                return
            row = await db.get(CouncilSession, sid)
            experts = list((await db.execute(select(ExpertResponse).where(
                ExpertResponse.session_id == sid
            ))).scalars())
            judge = await db.get(JudgeResponse, sid)
            for child in [*experts, judge]:
                if child is not None and child.status in {"pending", "running"}:
                    child.status = "failed" if child.status == "running" else "skipped"
                    child.error_code = code or "internal_error"
                    child.error_message = msg or "Execution did not complete"
                    child.finished_at = utcnow()
                    child.duration_ms = elapsed_ms(child.started_at, child.finished_at)
            if status is None:
                status = "partial" if any(r.status == "succeeded" and r.text for r in experts) else "failed"
            if row.protocol_version == 2:
                from .collective_reconcile import reconcile
                from .collective_selection import persist_selection
                evaluation = await reconcile(db,sid,self.s)
                await persist_selection(db, sid, evaluation)
                from .collective_db import ReviewBatch, PeerReview, CollectiveResult
                batches = list((await db.scalars(select(ReviewBatch).where(ReviewBatch.session_id == sid))).all())
                pairs = list((await db.scalars(select(PeerReview).where(PeerReview.session_id == sid))).all())
                for child in [*batches, *pairs]:
                    if child.status in {'pending', 'running'}:
                        child.status = 'failed' if child.status == 'running' else 'skipped'
                        if isinstance(child, ReviewBatch):
                            child.error_code, child.completed_at = code or 'missing_review', utcnow()
                        else:
                            child.rationale = code or 'missing_review'
                collective = await db.get(CollectiveResult, sid)
                if collective:
                    collective.status, collective.completed_at = status, utcnow()
                    if collective.synthesis_status in {'pending', 'running'}:
                        collective.synthesis_status = 'failed' if collective.synthesis_status == 'running' else 'skipped'
                    if code:
                        collective.error_code, collective.error_message = code, msg
            row.status = status
            row.phase = "finished"
            row.error_code = code
            row.error_message = msg
            row.finished_at = utcnow()
            # Recovery has no original monotonic clock; use persisted UTC dates.
            row.duration_ms = (elapsed_ms(row.started_at, row.finished_at) if start is None
                               else int((time.monotonic() - start) * 1000))
            await db.commit()
