import asyncio
import json
from app.ai import AIResult, AIError
from app.config import Settings, ModelIdentityEntry, ModelCapabilities
from app.peer_review import REVIEW_SYSTEM, SYNTHESIS_SYSTEM


def configured(**kwargs):
    options=dict(_env_file=None, groq_api_key='test', openrouter_api_key='test',
                 cloudflare_api_token='test', cloudflare_account_id='test', zai_api_key='test')
    options.update(kwargs)
    s = Settings(**options)
    # Explicit synthetic identities/capacities, not claims about real providers.
    routes = { (r.provider, r.model): r for slot in s.collective_participants for r in slot.routes }
    ids = {key: 'fixture-' + str(i) for i,key in enumerate(routes)}
    s.model_identity_catalog = tuple(ModelIdentityEntry(provider=p, model=m, canonical_id=ids[p,m], source='fixture') for p,m in routes)
    s.model_capabilities = tuple(ModelCapabilities(canonical_model_id=i, context_window=1000000,
        max_output_tokens=10000, source='fixture', estimation_source='fixture UTF8/framing bound', framing_tokens=64) for i in ids.values())
    return s


class CollectiveFake:
    def __init__(self):
        self.calls=[]
        self.active=0
        self.mode='success'
        self.entered=asyncio.Event()
        self.judge_entered=asyncio.Event()
        self.release=asyncio.Event()
        self.outcomes={}

    async def generate(self, routes, settings, system, prompt, max_tokens):
        route=routes[0]
        stage='peer_review' if system==REVIEW_SYSTEM else 'synthesis' if system==SYNTHESIS_SYSTEM else 'generation'
        self.calls.append((route.provider,max_tokens,prompt,stage,route.model))
        self.active+=1
        try:
            failure=self.outcomes.get(route.provider)
            if isinstance(failure,Exception):raise failure
            if self.mode=='all_fail':raise AIError('provider_unavailable','test failure')
            if stage=='generation':
                if route.provider!='groq' and self.mode=='experts':
                    self.entered.set();await self.release.wait()
                if route.provider=='groq' and self.mode=='self_cancel':raise asyncio.CancelledError
                text='saved-'+route.provider
            elif stage=='peer_review':
                data=json.loads(prompt)
                targets=data['answers']
                # Favor the known answer text, not the opaque reference order.
                text=json.dumps([dict(target=a['target'],correctness=95 if a['text']=='saved-groq' else 60,
                    reasoning=90 if a['text']=='saved-groq' else 60,completeness=90 if a['text']=='saved-groq' else 60,
                    instruction_adherence=90 if a['text']=='saved-groq' else 60,rationale='evidence',errors=[],recommendations=[]) for a in targets])
            else:
                self.judge_entered.set()
                if self.mode=='judge':await self.release.wait()
                if self.mode=='judge_error':raise RuntimeError('synthesis bug')
                text='corrected code'
            entry=next(e for e in settings.model_identity_catalog if (e.provider,e.model)==(route.provider,route.model))
            return AIResult(text,route.provider,route.model,requested_provider=route.provider,requested_model=route.model,
                actual_provider=route.provider,actual_model=route.model,identity_source=entry.source,
                canonical_model_id=entry.canonical_id,identity_confirmed=True)
        finally:self.active-=1

    async def close(self):pass
