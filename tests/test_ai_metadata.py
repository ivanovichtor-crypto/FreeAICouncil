import json
from types import SimpleNamespace
from importlib.metadata import version

import pytest
from pydantic import ValidationError
from freelm import Usage
from freelm.providers.groq import Groq

from app.ai import AIResult, FreeLMClient, response_metadata, safe_usage_details
from app.config import ModelRoute, ModelIdentityEntry, ModelCapabilities, Settings

ROUTE = ModelRoute('groq', 'requested')


def response(raw):
    return Groq('offline-test', models=[]).parse_response(raw, 1)


def test_installed_interface_and_provenance():
    assert version('freelm') == '0.5.2'
    r = response({'model': 'actual', 'provider': 'untrusted', 'usage': {
        'prompt_tokens': 3, 'completion_tokens': 4, 'total_tokens': 7}})
    assert r.provider == 'groq'
    assert r.model == 'actual'
    assert r.usage == Usage(3, 4, 7)
    meta = response_metadata(r, ROUTE, ())
    assert meta['actual_provider'] == 'groq'
    assert meta['actual_model'] == 'actual'
    assert meta['requested_model'] == 'requested'
    assert meta['total_tokens'] == 7
    assert not meta['identity_confirmed']


def test_catalog_resolves_actual_not_requested():
    entries = (ModelIdentityEntry(provider='groq', model='actual', canonical_id='canonical', source='evidence'),)
    meta = response_metadata(response({'model': 'actual'}), ROUTE, entries)
    assert meta['canonical_model_id'] == 'canonical'
    assert meta['identity_confirmed']
    missing = response_metadata(response({}), ROUTE, entries)
    assert missing['actual_model'] is None
    assert not missing['identity_confirmed']
    assert missing['usage_source'] == 'unavailable'
    assert response({}).usage == Usage(0, 0, 0)


def test_opaque_is_not_inferred():
    meta = response_metadata(response({}), ModelRoute('kilo', 'kilo-auto/free'), ())
    assert meta['actual_model'] is None
    assert meta['canonical_model_id'] is None


@pytest.mark.parametrize('usage', [None, {}, {'prompt_tokens': '3'},
    {'prompt_tokens': True}, {'total_tokens': -1}, [],
    {'prompt_tokens': 100, 'total_tokens': 1},
    {'completion_tokens': 100, 'total_tokens': 1},
    {'prompt_tokens': 3, 'completion_tokens': 4, 'total_tokens': 9}])
def test_absent_or_invalid_usage_not_normalized(usage):
    # Bypass FreeLM's coercing parser to test defensive validation of raw data.
    meta = response_metadata(SimpleNamespace(raw={'usage': usage}, provider='groq'), ROUTE, ())
    assert meta.get('total_tokens') is None
    assert meta['usage_source'] == ('unavailable' if usage is None else 'invalid')


def test_partial_usage_not_invented():
    meta = response_metadata(response({'usage': {'prompt_tokens': 3}}), ROUTE, ())
    assert meta['prompt_tokens'] == 3
    assert meta['completion_tokens'] is None
    assert meta['total_tokens'] is None


def test_usage_details_allowlist_drops_arbitrary_provider_metadata():
    raw_usage = {
        'prompt_tokens': 10,
        'completion_tokens': 5,
        'total_tokens': 15,
        'prompt_tokens_details': {
            'cached_tokens': 3,
            'audio_tokens': 0,
            'authorization': 'Bearer SECRET_PROMPT_HEADER',
            'unknown': 'SECRET_PROMPT_FIELD',
        },
        'completion_tokens_details': {
            'audio_tokens': 1,
            'reasoning_tokens': 2,
            'accepted_prediction_tokens': 1,
            'rejected_prediction_tokens': 0,
            'api_key': 'SECRET_COMPLETION_KEY',
            'headers': {'Authorization': 'Bearer SECRET_INNER_HEADER'},
        },
        'authorization': 'Bearer SECRET_TOP_HEADER',
        'api_key': 'SECRET_TOP_KEY',
        'cookies': {'session': 'SECRET_COOKIE'},
        'password': 'SECRET_PASSWORD',
        'headers': {'Cookie': 'SECRET_NESTED_COOKIE'},
        'unknown': {'nested': 'SECRET_UNKNOWN_OBJECT'},
        'token': 99,
    }
    meta = response_metadata(
        SimpleNamespace(provider='groq', raw={'model': 'actual', 'usage': raw_usage}),
        ROUTE,
        (),
    )
    assert meta['usage_source'] == 'provider_response'
    assert meta['usage_details'] == {
        'prompt_tokens_details': {'cached_tokens': 3, 'audio_tokens': 0},
        'completion_tokens_details': {
            'audio_tokens': 1,
            'reasoning_tokens': 2,
            'accepted_prediction_tokens': 1,
            'rejected_prediction_tokens': 0,
        },
    }
    serialized = json.dumps(meta, sort_keys=True)
    for secret in (
        'SECRET_PROMPT_HEADER', 'SECRET_PROMPT_FIELD', 'SECRET_COMPLETION_KEY',
        'SECRET_INNER_HEADER', 'SECRET_TOP_HEADER', 'SECRET_TOP_KEY',
        'SECRET_COOKIE', 'SECRET_PASSWORD', 'SECRET_NESTED_COOKIE',
        'SECRET_UNKNOWN_OBJECT',
    ):
        assert secret not in serialized

    assert safe_usage_details(raw_usage) == meta['usage_details']
    assert safe_usage_details({
        'prompt_tokens_details': {'cached_tokens': -1, 'audio_tokens': '2'},
        'completion_tokens_details': {
            'reasoning_tokens': True,
            'audio_tokens': 1.5,
            'accepted_prediction_tokens': None,
        },
        'authorization': 'Bearer SECRET_ONLY',
    }) == {}
    assert safe_usage_details(None) == {}
    assert safe_usage_details(['not', 'a', 'mapping']) == {}
    assert safe_usage_details({
        'prompt_tokens_details': ['not', 'a', 'mapping'],
    }) == {}


def test_legacy_constructor_compatible():
    r = AIResult('ok', 'groq', 'requested')
    assert r.text == 'ok' and r.actual_model is None and r.total_tokens is None


@pytest.mark.parametrize('field,value', [('context_window', True), ('max_output_tokens', -1), ('source', ' ')])
def test_capabilities_strict(field, value):
    data = dict(canonical_model_id='m', context_window=100, max_output_tokens=20, source='evidence')
    data[field] = value
    with pytest.raises(ValidationError):
        ModelCapabilities(**data)


def test_catalog_unique_and_unknown_capacity():
    cap = ModelCapabilities(canonical_model_id='m', source='operator')
    assert cap.context_window is None
    with pytest.raises(ValidationError):
        Settings(_env_file=None, model_capabilities=(cap, cap))


@pytest.mark.asyncio
async def test_adapter_fallback_metadata_without_network(monkeypatch):
    import freelm
    calls = []
    class Client:
        def __init__(self, *args, **kwargs):
            self._client = None
        async def __aenter__(self):
            self._client = SimpleNamespace(event_hooks={'request': [], 'response': []})
            return self
        async def __aexit__(self, *args):
            pass
        async def chat(self, messages, **kwargs):
            request_hooks = self._client.event_hooks['request']
            assert len(request_hooks) == 1
            request = SimpleNamespace(
                method='POST', url=SimpleNamespace(path='/chat/completions'))
            for hook in request_hooks:
                await hook(request)
            calls.append(kwargs['model'])
            if len(calls) == 1:
                raise TimeoutError()
            return response({'choices': [{'message': {'content': 'answer'}}]})
    monkeypatch.setattr(freelm, 'AsyncFreeLLM', Client)
    client = FreeLMClient()
    monkeypatch.setattr(client, '_make_provider', lambda *args: object())
    result = await client.generate((ROUTE, ModelRoute('kilo', 'kilo-auto/free')),
                                  Settings(_env_file=None), 'system', 'question', 20)
    assert calls == ['requested', 'kilo-auto/free']
    assert result.model == 'kilo-auto/free'  # legacy display only
    assert result.requested_provider == 'kilo'
    assert result.actual_model is None and not result.identity_confirmed
