import asyncio
import json
from datetime import datetime, timezone

from app import fingerprint as route_fingerprint
from app.ai import AIResult, AIError
from app.config import (
    InputCalibrationEvidence,
    ModelIdentityEntry,
    ModelRouteCapabilities,
    ReportedIdentityEvidence,
    Settings,
)
from app.peer_review import REVIEW_SYSTEM, SYNTHESIS_SYSTEM

FIXTURE_OBSERVED_AT = datetime(2026, 1, 1, tzinfo=timezone.utc)


def configured(**kwargs):
    options=dict(_env_file=None, groq_api_key='test', openrouter_api_key='test',
                 cloudflare_api_token='test', cloudflare_account_id='test', zai_api_key='test')
    options.update(kwargs)
    base = Settings(**options)
    # Explicit synthetic identities/capacities/evidence, not claims about real providers.
    routes = { (r.provider, r.model): r for slot in base.collective_participants for r in slot.routes }
    ids = {key: 'fixture-' + str(i) for i,key in enumerate(routes)}
    probe_suite = route_fingerprint.current_probe_suite_version()

    def fingerprint_for(provider, model):
        return base.configuration_fingerprint_for(routes[provider, model])

    options['model_identity_catalog'] = tuple(
        ModelIdentityEntry(provider=p, model=m, canonical_id=ids[p,m], source='fixture')
        for p,m in routes
    )
    options['model_route_capabilities'] = tuple(
        ModelRouteCapabilities(
            provider=p,
            model=m,
            context_window=1000000,
            max_output_tokens=10000,
            source='fixture capability evidence',
            reported_identities=(
                ReportedIdentityEvidence(
                    provider=p,
                    model=m,
                    evidence_kind='live_verified',
                    source='fixture live identity evidence',
                    observed_at=FIXTURE_OBSERVED_AT,
                    configuration_fingerprint=fingerprint_for(p, m),
                    probe_suite_version=probe_suite,
                ),
            ),
            input_calibration=InputCalibrationEvidence(
                allowance_tokens=64,
                source='fixture UTF8/framing bound',
                observed_at=FIXTURE_OBSERVED_AT,
                configuration_fingerprint=fingerprint_for(p, m),
                probe_suite_version=probe_suite,
            ),
        )
        for (p,m), route in routes.items()
        if not route.dynamic
    )
    return Settings(**options)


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
