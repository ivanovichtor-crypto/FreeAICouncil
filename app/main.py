import asyncio, logging, time, uuid
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import select, func, text
from .config import Settings
from .db import init_db, CouncilSession, ExpertResponse, JudgeResponse, utcnow, elapsed_ms
from .ai import FreeLMClient
from .orchestrator import Orchestrator
from .schemas import *
logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(name)s %(message)s')
TERMINAL={'completed','partial','failed','interrupted'}
class TaskManager:
    def __init__(self,limit):self.limit=limit;self.tasks={};self.reserved=0;self.stopping=False
    def reserve(self):
        if self.stopping or len(self.tasks)+self.reserved>=self.limit:return False
        self.reserved+=1;return True
    def release(self):self.reserved=max(0,self.reserved-1)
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
    async def stop(self,grace):
        self.stopping=True;tasks=list(self.tasks.values())
        if tasks:
            _,pending=await asyncio.wait(tasks,timeout=grace)
            for t in pending:t.cancel()
            if pending:await asyncio.gather(*pending,return_exceptions=True)
def create_app(settings=None,ai_client=None):
    s=settings or Settings();injected=ai_client
    @asynccontextmanager
    async def lifespan(app):
        engine=ai=None
        try:
            engine,sessions=await init_db(s.database_url);app.state.engine=engine;app.state.sessions=sessions
            app.state.manager=TaskManager(s.max_active_councils);ai=injected or FreeLMClient();app.state.ai=ai;app.state.ai_sem=asyncio.Semaphore(s.max_ai_calls)
            async with sessions() as db:
                rows=list((await db.execute(select(CouncilSession).where(CouncilSession.status.in_(['pending','running'])))).scalars())
                for row in rows:
                    row.status='interrupted';row.phase='finished';row.error_code='process_interrupted';row.error_message='Process stopped before completion';row.finished_at=utcnow()
                    slots=list((await db.execute(select(ExpertResponse).where(ExpertResponse.session_id==row.id,ExpertResponse.status.in_(['pending','running'])))).scalars())
                    row.duration_ms=elapsed_ms(row.started_at,row.finished_at)
                    for slot in slots:
                        slot.status='failed' if slot.status=='running' else 'skipped';slot.error_code='process_interrupted';slot.error_message='Process stopped before completion';slot.finished_at=utcnow();slot.duration_ms=elapsed_ms(slot.started_at,slot.finished_at)
                    j=await db.get(JudgeResponse,row.id)
                    if j and j.status in ('pending','running'):
                        j.status='failed' if j.status=='running' else 'skipped';j.error_code='process_interrupted';j.error_message='Process stopped before completion';j.finished_at=utcnow();j.duration_ms=elapsed_ms(j.started_at,j.finished_at)
                # Recover parent and collective children in one transaction.
                from .collective_db import ReviewBatch, PeerReview, CollectiveResult
                for row in rows:
                    if row.protocol_version != 2:
                        continue
                    from .collective_reconcile import reconcile
                    await reconcile(db,row.id,settings)
                    for model in (ReviewBatch, PeerReview):
                        for child in (await db.scalars(select(model).where(model.session_id==row.id))).all():
                            if child.status in ('pending','running'):
                                child.status='failed' if child.status=='running' else 'skipped'
                                if model is ReviewBatch:
                                    child.error_code='process_interrupted';child.completed_at=utcnow()
                                else:child.rationale='process_interrupted'
                    result=await db.get(CollectiveResult,row.id)
                    if result:
                        result.status='interrupted';result.completed_at=utcnow()
                        if result.synthesis_status in ('pending','running'):result.synthesis_status='skipped'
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
            try:
                await app.state.manager.stop(s.shutdown_grace)
                # Includes accepted tasks cancelled before their first coroutine step.
                async with sessions() as db:
                    unfinished=list((await db.scalars(select(CouncilSession.id).where(CouncilSession.status.in_(['pending','running'])))).all())
                orch=Orchestrator(s,sessions,app.state.ai,app.state.ai_sem)
                failures=[]
                for sid in unfinished:
                    try:
                        await orch._settle(sid,'interrupted','process_interrupted','Execution stopped',None)
                    except Exception as exc:
                        logging.getLogger('tasks').exception('shutdown finalization failed session=%s',sid)
                        failures.append(exc)
                if failures:
                    raise ExceptionGroup('Shutdown session finalization failed',failures)
            finally:
                try:await app.state.ai.close()
                finally:await engine.dispose()
    app=FastAPI(title='FreeAICouncil',version='1.0.0',lifespan=lifespan);app.state.settings=s;app.state.ready=False
    static=Path(__file__).parent/'static';app.mount('/static',StaticFiles(directory=static),name='static')
    @app.middleware('http')
    async def security(request,call_next):
        rid=request.headers.get('X-Request-ID') or str(uuid.uuid4());request.state.request_id=rid
        host=request.headers.get('host','').split(':')[0].strip('[]').lower()
        if host not in {'127.0.0.1','localhost','::1'}:return JSONResponse(status_code=400,content={'error':{'code':'invalid_host','message':'Host is not allowed','request_id':rid}})
        if request.method in {'POST','PUT','PATCH','DELETE'}:
            origin=request.headers.get('origin')
            if origin and origin.rstrip('/') not in {'http://127.0.0.1:8000','http://localhost:8000'}:return JSONResponse(status_code=403,content={'error':{'code':'cross_origin_denied','message':'Cross-origin requests are not allowed','request_id':rid}})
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
    async def create(question,retry=None):
        ok,reason=can_accept()
        if not ok:raise HTTPException(503,detail={'code':reason,'message':'New councils are temporarily unavailable'})
        mgr=app.state.manager
        if not mgr.reserve():raise HTTPException(429,detail={'code':'council_capacity_exceeded','message':'Council capacity is full'})
        sid=str(uuid.uuid4())
        try:
            async with app.state.sessions() as db:
                import json
                from .collective_store import initialize
                db.add(CouncilSession(id=sid,question=question,status='pending',phase='accepted',min_success=2,retry_of_session_id=retry,protocol_version=2,config_snapshot=json.dumps({'slots':[slot.name for slot in s.collective_participants], 'token_budget':s.token_budget})))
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
        finally:mgr.release()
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
            if len([e for e in ex if e.status=='succeeded'])<(4 if row.protocol_version==2 else 3):warnings.append('Экспертный состав неполный или ещё выполняется')
            models=[(e.actual_provider,e.actual_model) for e in ex if e.status=='succeeded' and e.actual_provider and e.actual_model]
            if len(set(models))<len(models):warnings.append('Несколько слотов сообщили одинаковые фактические provider/model')
            from .collective_db import ReviewBatch, PeerReview, CollectiveResult
            def fields(obj):
                return {column.name:getattr(obj,column.name) for column in obj.__table__.columns} if obj else None
            batches=list((await db.scalars(select(ReviewBatch).where(ReviewBatch.session_id==sid))).all())
            reviews=list((await db.scalars(select(PeerReview).where(PeerReview.session_id==sid))).all())
            collective=await db.get(CollectiveResult,sid)
            return CouncilOut(config_snapshot=__import__('json').loads(row.config_snapshot),protocol_version=row.protocol_version,review_batches=[fields(x) for x in batches],peer_reviews=[fields(x) for x in reviews],collective_result=fields(collective),session_id=row.id,question=row.question,status=row.status,phase=row.phase,created_at=row.created_at,updated_at=row.updated_at,started_at=row.started_at,finished_at=row.finished_at,duration_ms=row.duration_ms,min_success=row.min_success,retry_of_session_id=row.retry_of_session_id,error_code=row.error_code,error_message=row.error_message,experts=[SlotOut(canonical_model_id=e.canonical_model_id,identity_source=e.identity_source,identity_confirmed=e.identity_confirmed,expert_slot=e.expert_slot,requested_provider=e.requested_provider,requested_model=e.requested_model,actual_provider=e.actual_provider,actual_model=e.actual_model,status=e.status,text=e.text,error_code=e.error_code,error_message=e.error_message,duration_ms=e.duration_ms,truncated=e.truncated) for e in ex],judge=JudgeOut(status=j.status,requested_provider=j.requested_provider,requested_model=j.requested_model,actual_provider=j.actual_provider,actual_model=j.actual_model,text=j.text,error_code=j.error_code,error_message=j.error_message,duration_ms=j.duration_ms,truncated=j.truncated) if j else None,warnings=warnings)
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
