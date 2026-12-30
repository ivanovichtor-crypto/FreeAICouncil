import asyncio, json, logging, time, uuid
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import select, func, text
from .config import Settings
from .db import (init_db, CouncilSession, ExpertResponse, JudgeResponse, utcnow, elapsed_ms,
                 _drain, _gather_owned, drain_background_closes,
                 pending_background_closes)
from .ai import TookenClient, truncation_state
from .orchestrator import Orchestrator
from .schemas import *
logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(name)s %(message)s')
TERMINAL={'completed','partial','failed','interrupted'}
class TaskManager:
    """Own registered councils and the acceptance work that precedes them.

    ``shutdown_grace`` is a diagnostic/cooperative budget per phase, not a hard
    process deadline.  Once it expires, cooperative tasks are cancelled and
    still drained without a timeout: forcibly abandoning an aiosqlite worker
    would reintroduce the SQLite lock corruption prevented by Stage 5.3.
    Cancellation of shutdown itself is remembered and re-raised only after the
    owned work has been drained.
    """

    def __init__(self,limit):
        self.limit=limit
        self.tasks={}
        self.reserved=0
        self.stopping=False
        self._accepting={}
        self._accepting_by_task={}
        self._next_acceptance=0

    @staticmethod
    def _describe_task(task):
        if task is None:return 'unknown'
        coro=task.get_coro()
        kind=getattr(coro,'__qualname__',type(coro).__name__)
        return f'{task.get_name()} type={kind} done={task.done()} cancelled={task.cancelled()}'

    def admit(self):
        """Atomically pass admission and account for the acceptance operation."""
        if self.stopping or len(self.tasks)+self.reserved>=self.limit:return None
        task=asyncio.current_task()
        token=self._next_acceptance;self._next_acceptance+=1
        self._accepting[token]=task
        self._accepting_by_task.setdefault(task,[]).append(token)
        self.reserved+=1
        if task is not None:
            # A request can be cancelled before its first coroutine step, when
            # create()'s finally has not run yet.  The callback still returns
            # the reservation, so stop() can never leak it.
            task.add_done_callback(
                lambda _task,token=token:self.finish_acceptance(token)
            )
        return token

    def reserve(self):
        """Backward-compatible boolean admission API."""
        return self.admit() is not None

    def finish_acceptance(self,token):
        owner=self._accepting.pop(token,None)
        if owner is None:return
        tokens=self._accepting_by_task.get(owner)
        if tokens:
            try:tokens.remove(token)
            except ValueError:pass
            if not tokens:self._accepting_by_task.pop(owner,None)
        self.reserved=max(0,self.reserved-1)

    def release(self):
        """Backward-compatible release for the current task's reservation."""
        task=asyncio.current_task()
        tokens=self._accepting_by_task.get(task)
        if tokens:
            self.finish_acceptance(tokens[-1])
            return
        # Compatibility for callers that reserve and release in different
        # tasks.  Token-owned reservations remain visible to stop().
        self.reserved=max(0,self.reserved-1)

    def _release_done_acceptances(self):
        for token,task in list(self._accepting.items()):
            if task is None or task.done():
                self.finish_acceptance(token)

    def pending_tasks(self):
        pending,seen=[],set()
        for task in (*self._accepting.values(),*self.tasks.values()):
            if task is not None and not task.done() and task not in seen:
                seen.add(task);pending.append(task)
        return pending

    def register(self,sid,coro):
        if self.stopping:
            coro.close()
            raise RuntimeError('stopping')
        task=asyncio.create_task(coro,name=f'council-{sid}');self.tasks[sid]=task
        def done(t):
            self.tasks.pop(sid,None)
            if not t.cancelled():
                try:
                    exc=t.exception()
                    if exc is not None:logging.getLogger('tasks').error('council task failed session=%s',sid,exc_info=(type(exc),exc,exc.__traceback__))
                except Exception:logging.getLogger('tasks').exception('task callback failure')
        task.add_done_callback(done)

    async def _drain_acceptances(self,grace):
        log=logging.getLogger('shutdown')
        cancelled=False
        current=asyncio.current_task()
        self._release_done_acceptances()
        pending=[task for task in self._accepting.values()
                 if task is not None and task is not current and not task.done()]
        if pending:
            try:
                _,pending=await asyncio.wait(pending,timeout=grace)
            except asyncio.CancelledError:
                cancelled=True
                pending=[task for task in self._accepting.values()
                         if task is not None and task is not current and not task.done()]
            if pending:
                if cancelled:
                    log.warning(
                        'shutdown was cancelled with %d acceptance operation(s) '
                        'still active; cancelling and draining: %s',
                        len(pending),', '.join(self._describe_task(task) for task in pending),
                    )
                else:
                    log.warning(
                        'shutdown grace=%.3fs expired with %d acceptance operation(s) '
                        'still active; cancelling: %s',
                        grace,len(pending),', '.join(self._describe_task(task) for task in pending),
                    )
                for task in pending:task.cancel()
                pending=[task for task in pending if not task.done()]
                if pending:
                    waiter=asyncio.create_task(
                        _gather_owned(pending),
                        name='shutdown-acceptance-drain',
                    )
                    try:await _drain(waiter)
                    except asyncio.CancelledError:cancelled=True
        self._release_done_acceptances()
        if self.reserved:
            log.warning('shutdown left %d acceptance reservation(s) reserved',self.reserved)
        return cancelled

    async def stop(self,grace):
        """Close admission, wait for accepted requests, then cancel councils.

        Every phase drains owned work even after repeated cancellation of this
        shutdown task.  The final CancelledError is raised only after the drain
        is complete, so the lifespan can still close other resources first.
        """
        log=logging.getLogger('shutdown')
        self.stopping=True
        cancelled=await self._drain_acceptances(grace)
        tasks=list(self.tasks.values())
        pending=[]
        if tasks:
            if cancelled:
                # Shutdown itself was cancelled while waiting for accepted
                # requests.  Do not spend another grace period before
                # cancelling active councils; still drain them fully.
                pending=[task for task in tasks if not task.done()]
            else:
                try:
                    _,pending=await asyncio.wait(tasks,timeout=grace)
                except asyncio.CancelledError:
                    cancelled=True
                    pending=[task for task in tasks if not task.done()]
        if pending:
            if cancelled:
                log.warning(
                    'shutdown was cancelled with %d active council task(s) '
                    'still running; cancelling and draining: %s',
                    len(pending),', '.join(self._describe_task(task) for task in pending),
                )
            else:
                log.warning(
                    'shutdown grace=%.3fs expired with %d active council task(s) '
                    'still running; cancelling: %s',
                    grace,len(pending),', '.join(self._describe_task(task) for task in pending),
                )
            current=asyncio.current_task()
            for task in pending:
                if task is not current:task.cancel()
            pending=[task for task in pending if not task.done()]
            if pending:
                waiter=asyncio.create_task(
                    _gather_owned(pending),
                    name='shutdown-council-drain',
                )
                try:await _drain(waiter)
                except asyncio.CancelledError:cancelled=True
        leftovers=[task for task in tasks if not task.done()]
        if leftovers:
            log.error(
                'shutdown left %d owned council task(s) pending: %s',
                len(leftovers),', '.join(self._describe_task(task) for task in leftovers),
            )
        if cancelled:
            raise asyncio.CancelledError


async def _run_shutdown_step(label,operation,errors,cancellation,logger):
    """Run one cleanup step as owned work and always return to the caller."""
    task=asyncio.create_task(operation(),name=f'shutdown-{label}')
    try:
        await _drain(task)
    except asyncio.CancelledError as exc:
        if cancellation[0] is None:cancellation[0]=exc
    except Exception as exc:
        errors.append(exc)
        logger.exception('shutdown step failed: %s',label)
        current=asyncio.current_task()
        if current is not None and current.cancelling() and cancellation[0] is None:
            cancellation[0]=asyncio.CancelledError()
    result=None
    if task.done() and not task.cancelled():
        try:result=task.result()
        except Exception:
            # _drain already recorded a task exception.  A failure after a
            # cancellation was re-raised is also already visible in errors.
            pass
    return result


def _origin_parts(value):
    """Parse a bare http(s) origin into (scheme, hostname, effective_port)."""
    try:
        parts=urlsplit(value)
        port=parts.port
        hostname=parts.hostname
    except ValueError:
        return None
    scheme=parts.scheme.lower()
    if scheme not in {'http','https'} or not hostname:return None
    if parts.username is not None or parts.password is not None:return None
    if parts.path not in ('','/') or parts.query or parts.fragment:return None
    if port is None:port=443 if scheme=='https' else 80
    return scheme,hostname.lower(),port


def _same_origin(origin,request):
    """Accept only an Origin that exactly matches this request's own origin.

    The expected origin comes from the actual ASGI scheme and the request URL
    (built from the Host header); X-Forwarded-* headers are deliberately not
    consulted.  Any local port and either allowed loopback hostname works.
    """
    source=_origin_parts(origin)
    if source is None:return False
    try:
        url=request.url
        scheme=url.scheme.lower()
        port=url.port
        hostname=url.hostname
    except ValueError:
        return False
    if scheme not in {'http','https'}:return False
    if port is None:port=443 if scheme=='https' else 80
    target=(scheme,(hostname or '').lower(),port)
    return source==target


def create_app(settings=None,ai_client=None):
    s=settings or Settings();injected=ai_client
    @asynccontextmanager
    async def lifespan(app):
        engine=ai=None
        try:
            engine,sessions=await init_db(s.database_url);app.state.engine=engine;app.state.sessions=sessions
            app.state.manager=TaskManager(s.max_active_councils);ai=injected or TookenClient(s.tooken_api_key);app.state.ai=ai;app.state.ai_sem=asyncio.Semaphore(s.max_ai_calls)
            async with sessions() as db:
                rows=list((await db.execute(select(CouncilSession).where(CouncilSession.status.in_(['pending','running'])))).scalars())
                # Each v2 recovery owns one transaction, including its write claim.
                ids = [(row.id, row.protocol_version) for row in rows]
                await db.rollback()
                from .collective_selection import recover_session
                for sid, protocol in ids:
                    if protocol == 2:
                        async with db.begin():
                            await recover_session(db, sid, s)
                rows = list((await db.scalars(select(CouncilSession).where(
                    CouncilSession.protocol_version == 1,
                    CouncilSession.status.in_(['pending','running'])
                ))).all())
                for row in rows:
                    row.status='interrupted';row.phase='finished';row.error_code='process_interrupted';row.error_message='Process stopped before completion';row.finished_at=utcnow()
                    slots=list((await db.execute(select(ExpertResponse).where(ExpertResponse.session_id==row.id,ExpertResponse.status.in_(['pending','running'])))).scalars())
                    row.duration_ms=elapsed_ms(row.started_at,row.finished_at)
                    for slot in slots:
                        slot.status='failed' if slot.status=='running' else 'skipped';slot.error_code='process_interrupted';slot.error_message='Process stopped before completion';slot.finished_at=utcnow();slot.duration_ms=elapsed_ms(slot.started_at,slot.finished_at)
                    j=await db.get(JudgeResponse,row.id)
                    if j and j.status in ('pending','running'):
                        j.status='failed' if j.status=='running' else 'skipped';j.error_code='process_interrupted';j.error_message='Process stopped before completion';j.finished_at=utcnow();j.duration_ms=elapsed_ms(j.started_at,j.finished_at)
                await db.commit()
        except BaseException:
            # Startup has not reached the shutdown finally; preserve its failure.
            for resource,method in ((ai,'close'),(engine,'dispose')):
                if resource is not None:
                    try:await getattr(resource,method)()
                    except BaseException:
                        logging.getLogger('startup').exception('startup cleanup failed resource=%s',method)
            raise
        app.state.ready=True
        try:yield
        finally:
            app.state.ready=False
            log=logging.getLogger('shutdown')
            errors=[];cancellation=[None]
            manager=app.state.manager
            # Close admission synchronously before any await: a cancellation
            # between task creation and its first step must not reopen the gate.
            manager.stopping=True
            # Phase A+B+C: accepted requests drain first, then active councils
            # get the existing grace, then remaining councils are cancelled and
            # drained by their owners.
            await _run_shutdown_step(
                'task-manager',lambda:manager.stop(s.shutdown_grace),
                errors,cancellation,log,
            )
            if manager.pending_tasks():
                log.error(
                    'owned tasks still pending after stop; retrying cancellation drain: %s',
                    ', '.join(manager._describe_task(task) for task in manager.pending_tasks()),
                )
                await _run_shutdown_step(
                    'task-manager-retry',lambda:manager.stop(0),
                    errors,cancellation,log,
                )
            # Release raw SQLite handles created by cancelled owners before
            # finalization tries to claim a new write transaction.
            await _run_shutdown_step(
                'background-sqlite-close-after-councils',
                lambda:drain_background_closes(errors),
                errors,cancellation,log,
            )
            owned_clear=not manager.pending_tasks()
            if owned_clear:
                async def unfinished_sessions():
                    async with sessions() as db:
                        # Includes accepted tasks cancelled before their first step.
                        return list((await db.scalars(select(CouncilSession.id).where(
                            CouncilSession.status.in_(['pending','running'])
                        ))).all())
                unfinished=await _run_shutdown_step(
                    'query-unfinished',unfinished_sessions,errors,cancellation,log,
                )
                if unfinished:
                    orch=Orchestrator(s,sessions,app.state.ai,app.state.ai_sem)
                    for sid in unfinished:
                        await _run_shutdown_step(
                            f'finalization session={sid}',
                            lambda sid=sid:orch._settle(
                                sid,'interrupted','process_interrupted',
                                'Execution stopped',None,
                            ),
                            errors,cancellation,logging.getLogger('tasks'),
                        )
            else:
                log.error('skipping unfinished-session finalization while owned tasks remain')
                errors.append(RuntimeError('owned tasks remained pending after shutdown retry'))
            # SQLite closes created by cancelled owners must finish before the
            # engine is disposed.  Repeat after dispose for closes it may create.
            await _run_shutdown_step(
                'background-sqlite-close',
                lambda:drain_background_closes(errors),
                errors,cancellation,log,
            )
            # Phase D: both resource closes are always attempted, even after a
            # finalization error or repeated external cancellation.
            await _run_shutdown_step(
                'ai-close',app.state.ai.close,errors,cancellation,log,
            )
            await _run_shutdown_step(
                'background-sqlite-close-before-engine',
                lambda:drain_background_closes(errors),
                errors,cancellation,log,
            )
            pending_owned=manager.pending_tasks()
            pending_closes_before_engine=pending_background_closes()
            blockers=[]
            if pending_owned:blockers.append('owned tasks')
            if pending_closes_before_engine:blockers.append('background SQLite closes')
            if blockers:
                detail=(', '.join(manager._describe_task(task) for task in pending_owned)
                        or 'no owned task details; close tasks are still active')
                log.error(
                    'refusing engine.dispose while %s remain: %s',
                    ' and '.join(blockers),detail,
                )
                # The pending-owned case already has a root-cause error from
                # the retry above; do not duplicate it.  Close-task blockers
                # need their own visible error.
                if not pending_owned or not any(
                    'owned tasks remained' in str(error) for error in errors
                ):
                    errors.append(RuntimeError(
                        'engine.dispose skipped while ' + ' and '.join(blockers) + ' remain'
                    ))
            else:
                await _run_shutdown_step(
                    'engine-dispose',engine.dispose,errors,cancellation,log,
                )
            await _run_shutdown_step(
                'background-sqlite-close-final',
                lambda:drain_background_closes(errors),
                errors,cancellation,log,
            )
            pending_closes=pending_background_closes()
            if pending_closes:
                log.error(
                    'shutdown left %d background SQLite close task(s) pending',
                    len(pending_closes),
                )
                errors.append(RuntimeError('background SQLite close tasks remained pending'))
            pending_owned_final=manager.pending_tasks()
            if pending_owned_final:
                log.error(
                    'shutdown ended with %d owned task(s) still pending: %s',
                    len(pending_owned_final),
                    ', '.join(manager._describe_task(task) for task in pending_owned_final),
                )
                if not any('owned tasks remained' in str(error) for error in errors):
                    errors.append(RuntimeError('owned tasks remained at shutdown end'))
            if manager.reserved:
                log.error(
                    'shutdown ended with %d acceptance reservation(s) reserved',
                    manager.reserved,
                )
                errors.append(RuntimeError('acceptance reservations remained at shutdown end'))
            if errors:
                if cancellation[0] is not None:
                    for error in errors:
                        cancellation[0].add_note(f'shutdown error: {error!r}')
                    log.error(
                        'shutdown cancelled with %d cleanup error(s); see logged tracebacks',
                        len(errors),
                    )
                    raise cancellation[0]
                raise ExceptionGroup('Shutdown failed',errors)
            if cancellation[0] is not None:
                raise cancellation[0]
    app=FastAPI(title='FreeAICouncil',version='1.0.0',lifespan=lifespan);app.state.settings=s;app.state.ready=False
    static=Path(__file__).parent/'static';app.mount('/static',StaticFiles(directory=static),name='static')
    @app.middleware('http')
    async def security(request,call_next):
        rid=request.headers.get('X-Request-ID') or str(uuid.uuid4());request.state.request_id=rid
        host=request.headers.get('host','').split(':')[0].strip('[]').lower()
        if host not in {'127.0.0.1','localhost','::1'}:return JSONResponse(status_code=400,content={'error':{'code':'invalid_host','message':'Host is not allowed','request_id':rid}})
        if request.method in {'POST','PUT','PATCH','DELETE'}:
            origin=request.headers.get('origin')
            if origin and not _same_origin(origin,request):return JSONResponse(status_code=403,content={'error':{'code':'cross_origin_denied','message':'Cross-origin requests are not allowed','request_id':rid}})
        response=await call_next(request);response.headers['X-Request-ID']=rid;return response
    @app.exception_handler(Exception)
    async def errors(req,exc):
        logging.getLogger('api').exception('request=%s internal error',getattr(req.state,'request_id','-'))
        return JSONResponse(status_code=500,content={'error':{'code':'internal_error','message':'Internal server error','request_id':getattr(req.state,'request_id','-')}})
    @app.get('/',include_in_schema=False)
    async def index():return FileResponse(static/'index.html')
    def can_accept():
        ok,reason=s.readiness()
        if not app.state.ready:return False,'not_ready'
        return (ok,reason)
    from .cohort import admit, load as load_cohort
    @app.get('/api/readiness')
    async def readiness():
        status = s.readiness_status()
        cohort = admit(s, status) if status.admission_ready else None
        return dict(ready=app.state.ready and status.admission_ready,
                    reason=status.reason if app.state.ready else 'not_ready',
                    cohort=cohort.public() if cohort else None,
                    available_count=len(status.assignments), total_slots=4)

    async def create(question,retry=None):
        status = s.readiness_status()
        if not app.state.ready or not status.admission_ready:
            raise HTTPException(503,detail={'code':status.reason or 'not_ready',
                'message':'Для запуска нужен TOOKEN_API_KEY'})
        cohort = admit(s, status)
        mgr=app.state.manager
        acceptance=mgr.admit()
        if acceptance is None:
            if mgr.stopping:
                raise HTTPException(503,detail={'code':'not_ready','message':'New councils are temporarily unavailable'})
            raise HTTPException(429,detail={'code':'council_capacity_exceeded','message':'Council capacity is full'})
        sid=str(uuid.uuid4())
        try:
            async with app.state.sessions() as db:
                import json
                from .collective_store import initialize
                db.add(CouncilSession(id=sid,question=question,status='pending',phase='accepted',min_success=2,retry_of_session_id=retry,protocol_version=2,config_snapshot=json.dumps({'slots':[slot.name for slot in cohort.slots], 'token_budget':s.token_budget, 'cohort':cohort.model_dump(mode='json')})))
                await db.flush()
                await initialize(db,sid,s)
                await db.commit()
            mgr.register(sid,Orchestrator(s,app.state.sessions,app.state.ai,app.state.ai_sem).run(sid));return sid
        except HTTPException:raise
        except asyncio.CancelledError:
            await Orchestrator(s,app.state.sessions,app.state.ai,app.state.ai_sem)._settle(sid,'interrupted','process_interrupted','Acceptance interrupted',time.monotonic())
            raise
        except Exception:
            logging.getLogger('api').exception('failed to accept council')
            await Orchestrator(s,app.state.sessions,app.state.ai,app.state.ai_sem)._settle(sid,'failed','storage_or_registration_error','Could not start council',time.monotonic())
            raise HTTPException(503,detail={'code':'storage_or_registration_error','message':'Could not start council'})
        finally:mgr.finish_acceptance(acceptance)
    @app.post('/api/council',status_code=202,response_model=Accepted)
    async def post_council(body:CouncilIn,response:Response):
        sid=await create(body.question);url=f'/api/council/{sid}';response.headers['Location']=url;return Accepted(session_id=sid,status='pending',status_url=url)
    async def detail(sid):
        try:uuid.UUID(sid)
        except ValueError:raise HTTPException(422,detail={'code':'invalid_uuid','message':'Invalid session UUID'})
        async with app.state.sessions() as db:
            row=await db.get(CouncilSession,sid)
            if not row:raise HTTPException(404,detail={'code':'not_found','message':'Council not found'})
            ex=list((await db.execute(select(ExpertResponse).where(ExpertResponse.session_id==sid).order_by(ExpertResponse.expert_slot))).scalars());j=await db.get(JudgeResponse,sid);warnings=[]
            cohort = load_cohort(row.config_snapshot) if row.protocol_version == 2 else None
            if cohort is not None and len(cohort.slots) == 3:
                warnings.append(cohort.public()['warning'])
            expected = len(cohort.slots) if cohort is not None else (4 if row.protocol_version == 2 else 3)
            if len([e for e in ex if e.status=='succeeded']) < expected:warnings.append('Экспертный состав неполный или ещё выполняется')
            from .collective_db import (ReviewBatch, PeerReview, CollectiveResult,
                                        ModelCallAttempt)
            def fields(obj):
                if not obj:return None
                values={column.name:getattr(obj,column.name) for column in obj.__table__.columns}
                if isinstance(values.get('response_metadata'),str):
                    try:values['response_metadata']=json.loads(values['response_metadata'])
                    except ValueError:values['response_metadata']=None
                return values
            def slot_truncation(e):
                state=truncation_state(e.finish_reason)
                return True if state is None and e.truncated else state
            batches=list((await db.scalars(select(ReviewBatch).where(ReviewBatch.session_id==sid))).all())
            reviews=list((await db.scalars(select(PeerReview).where(PeerReview.session_id==sid))).all())
            collective=await db.get(CollectiveResult,sid)
            attempts=list((await db.scalars(select(ModelCallAttempt).where(
                ModelCallAttempt.session_id==sid
            ).order_by(ModelCallAttempt.started_at, ModelCallAttempt.id))).all())
            return CouncilOut(cohort=cohort.public() if cohort else None,config_snapshot=__import__('json').loads(row.config_snapshot),protocol_version=row.protocol_version,review_batches=[fields(x) for x in batches],peer_reviews=[fields(x) for x in reviews],collective_result=fields(collective),attempts=[fields(x) for x in attempts],session_id=row.id,question=row.question,status=row.status,phase=row.phase,created_at=row.created_at,updated_at=row.updated_at,started_at=row.started_at,finished_at=row.finished_at,duration_ms=row.duration_ms,min_success=row.min_success,retry_of_session_id=row.retry_of_session_id,error_code=row.error_code,error_message=row.error_message,experts=[SlotOut(canonical_model_id=e.canonical_model_id,identity_source=e.identity_source,identity_confirmed=e.identity_confirmed,expert_slot=e.expert_slot,requested_provider=e.requested_provider,requested_model=e.requested_model,actual_provider=e.actual_provider,actual_model=e.actual_model,status=e.status,text=e.text,error_code=e.error_code,error_message=e.error_message,duration_ms=e.duration_ms,truncated=slot_truncation(e),finish_reason=e.finish_reason) for e in ex],judge=JudgeOut(status=j.status,requested_provider=j.requested_provider,requested_model=j.requested_model,actual_provider=j.actual_provider,actual_model=j.actual_model,text=j.text,error_code=j.error_code,error_message=j.error_message,duration_ms=j.duration_ms,truncated=j.truncated) if j else None,warnings=warnings)
    @app.get('/api/council/{session_id}',response_model=CouncilOut)
    async def get_council(session_id:str):return await detail(session_id)
    @app.post('/api/council/{session_id}/retry',status_code=202,response_model=Accepted)
    async def retry(session_id:str,response:Response):
        d=await detail(session_id)
        if d.status not in TERMINAL:raise HTTPException(409,detail={'code':'council_not_terminal','message':'Only terminal councils can be retried'})
        sid=await create(d.question,session_id);url=f'/api/council/{sid}';response.headers['Location']=url;return Accepted(session_id=sid,status='pending',status_url=url)
    @app.get('/api/history',response_model=HistoryOut)
    async def history(limit:int=20,offset:int=0):
        if not 1<=limit<=100 or offset<0:raise HTTPException(422,detail={'code':'invalid_pagination','message':'limit must be 1..100 and offset >= 0'})
        async with app.state.sessions() as db:
            total=await db.scalar(select(func.count()).select_from(CouncilSession));rows=list((await db.execute(select(CouncilSession).order_by(CouncilSession.created_at.desc(),CouncilSession.id.desc()).limit(limit).offset(offset))).scalars())
            return HistoryOut(items=[HistoryItem(session_id=r.id,question=r.question,status=r.status,phase=r.phase,created_at=r.created_at,duration_ms=r.duration_ms,error_code=r.error_code) for r in rows],total=total or 0,limit=limit,offset=offset)
    @app.get('/api/health',response_model=HealthOut)
    async def health():
        ok,reason=can_accept()
        try:
            async with asyncio.timeout(2):
                async with app.state.sessions() as db:await db.execute(text('SELECT 1'))
        except Exception:return JSONResponse(status_code=503,content=HealthOut(status='degraded',accepting=False,reason='database_unavailable',active=len(app.state.manager.tasks)).model_dump())
        return HealthOut(status='ok',accepting=ok,reason=reason,active=len(app.state.manager.tasks))
    return app
app=create_app()
