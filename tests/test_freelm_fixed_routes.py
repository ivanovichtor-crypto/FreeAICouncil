import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

import freelm.discovery as freelm_discovery
from freelm import ModelSpec
from freelm.strategy import routable

from app.ai import AIError, FreeLMClient
from app.budget import estimate_input
from app.collective_ai import CollectiveAI
from collective_fakes import configured


FIXED_CLOUDFLARE_ACCOUNT_ID = "a" * 32


def make_settings():
    return configured(cloudflare_account_id=FIXED_CLOUDFLARE_ACCOUNT_ID)


def fixed_routes():
    seen = set()
    routes = []
    for slot in make_settings().collective_participants:
        for route in slot.routes:
            if route.dynamic:
                continue
            key = (route.provider, route.model)
            if key in seen:
                continue
            seen.add(key)
            routes.append(route)
    return tuple(routes)


FIXED_ROUTES = fixed_routes()
FIXED_IDS = [
    f"{route.provider}-{route.model}" for route in FIXED_ROUTES
]


class ObservedSemaphore:
    def __init__(self, semaphore):
        self._semaphore = semaphore
        self.waiting = asyncio.Event()

    async def __aenter__(self):
        self.waiting.set()
        await self._semaphore.acquire()
        return self

    async def __aexit__(self, exc_type, exc, traceback):
        self._semaphore.release()
        return False


def route_capability(settings, route):
    return next(
        capability for capability in settings.model_route_capabilities
        if (capability.provider, capability.model)
        == (route.provider, route.model)
    )


def reserve_tokens(settings, route, output=512, system="system", prompt="Q"):
    capability = route_capability(settings, route)
    estimate = estimate_input(
        system,
        prompt,
        framing_tokens=capability.input_calibration.allowance_tokens,
        source=capability.input_calibration.source,
    )
    return estimate.tokens + output + settings.token_safety_margin


def replace_route_canonical(settings, route, canonical_id):
    settings.model_identity_catalog = tuple(
        entry.model_copy(update={"canonical_id": canonical_id})
        if (entry.provider, entry.model) == (route.provider, route.model)
        else entry
        for entry in settings.model_identity_catalog
    )


def remove_route_identity(settings, route):
    settings.model_identity_catalog = tuple(
        entry for entry in settings.model_identity_catalog
        if (entry.provider, entry.model) != (route.provider, route.model)
    )


def expected_canonical(settings, route):
    return next(
        entry.canonical_id for entry in settings.model_identity_catalog
        if (entry.provider, entry.model) == (route.provider, route.model)
    )


def chat_payload(model, text="answer"):
    return {
        "id": "mock-response",
        "model": model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": text},
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens": 3,
            "completion_tokens": 4,
            "total_tokens": 7,
        },
    }


def install_mock_transport(monkeypatch, handler):
    real_async_client = httpx.AsyncClient

    def make_async_client(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_async_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", make_async_client)


def forbid_discovery(monkeypatch):
    async def fail_async(*args, **kwargs):
        raise AssertionError("FreeLM async discovery must not run")

    def fail_sync(*args, **kwargs):
        raise AssertionError("FreeLM sync discovery must not run")

    monkeypatch.setattr(freelm_discovery, "discover_async", fail_async)
    monkeypatch.setattr(freelm_discovery, "discover_sync", fail_sync)


class _RejectingRequestHooks(list):
    def append(self, value):
        raise RuntimeError("request hook append failed")


class _NoOpRequestHooks(list):
    def append(self, value):
        return None


@pytest.mark.parametrize("route", FIXED_ROUTES, ids=FIXED_IDS)
def test_make_provider_passes_explicit_discovery_disable_and_pinned_model(route):
    settings = make_settings()
    client = FreeLMClient()

    class RecordingProvider:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

    client.provider_classes = {route.provider: RecordingProvider}
    provider = client._make_provider(route, settings)

    assert provider.args == ("test",)
    assert provider.kwargs["discover"] is False
    models = provider.kwargs["models"]
    assert len(models) == 1
    assert isinstance(models[0], ModelSpec)
    assert models[0].id == route.model
    assert models[0].tags == ("chat",)
    if route.provider == "cloudflare":
        assert provider.kwargs["account_id"] == FIXED_CLOUDFLARE_ACCOUNT_ID


@pytest.mark.parametrize("route", FIXED_ROUTES, ids=FIXED_IDS)
def test_fixed_provider_constructors_disable_discovery_and_select_exact_model(route):
    settings = make_settings()
    provider = FreeLMClient()._make_provider(route, settings)

    assert provider.discover is False
    assert [spec.id for spec in provider.models] == [route.model]
    assert provider.knows_model(route.model)
    assert provider.resolve_models(route.model) == [route.model]

    candidates, guard = routable([provider], route.model)
    assert guard is None
    assert candidates == [(provider, [route.model])]


@pytest.mark.asyncio
@pytest.mark.parametrize("route", FIXED_ROUTES, ids=FIXED_IDS)
async def test_fixed_route_transport_has_no_discovery_and_posts_exact_model(
    monkeypatch, route
):
    settings = make_settings()
    requests = []

    async def handler(request):
        body = json.loads(request.content)
        requests.append((request.method, request.url, body))
        if (request.method != "POST"
                or not request.url.path.endswith("/chat/completions")):
            return httpx.Response(500, json={"error": "unexpected request"})
        return httpx.Response(200, json=chat_payload(route.model))

    install_mock_transport(monkeypatch, handler)
    forbid_discovery(monkeypatch)

    result = await FreeLMClient().generate(
        (route,),
        settings,
        "system",
        "question",
        64,
    )

    assert len(requests) == 1
    method, url, body = requests[0]
    assert method == "POST"
    assert url.path.endswith("/chat/completions")
    assert body["model"] == route.model
    assert body["max_tokens"] == 64
    assert body["messages"] == [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "question"},
    ]
    assert result.text == "answer"
    assert result.requested_provider == route.provider
    assert result.requested_model == route.model
    assert result.actual_provider == route.provider
    assert result.actual_model == route.model
    assert result.canonical_model_id == expected_canonical(settings, route)
    assert result.identity_confirmed is True
    assert result.usage_source == "provider_response"
    assert result.total_tokens == 7


@pytest.mark.asyncio
async def test_blocked_discovery_cannot_hide_qualification_mutation(monkeypatch):
    settings = make_settings()
    slot = settings.collective_participants[0]
    route = slot.routes[0]
    discovery_entered = asyncio.Event()
    release_discovery = asyncio.Event()
    chat_posted = asyncio.Event()
    requests = []
    mutations = []

    async def blocked_discovery(*args, **kwargs):
        discovery_entered.set()
        await release_discovery.wait()
        return False

    def unexpected_sync_discovery(*args, **kwargs):
        raise AssertionError("sync discovery must not run")

    monkeypatch.setattr(
        freelm_discovery, "discover_async", blocked_discovery
    )
    monkeypatch.setattr(
        freelm_discovery, "discover_sync", unexpected_sync_discovery
    )

    async def handler(request):
        body = json.loads(request.content)
        requests.append((request.method, request.url, body))
        if request.method == "POST":
            chat_posted.set()
            return httpx.Response(200, json=chat_payload(route.model))
        return httpx.Response(500, json={"error": "unexpected request"})

    install_mock_transport(monkeypatch, handler)

    async def mutate_if_discovery_blocks():
        await discovery_entered.wait()
        remove_route_identity(settings, route)
        mutations.append(True)
        release_discovery.set()

    mutator = asyncio.create_task(mutate_if_discovery_blocks())
    dispatch = CollectiveAI(settings, FreeLMClient(), asyncio.Semaphore(1))
    task = asyncio.create_task(dispatch.generate(
        (route,),
        "generation",
        "system",
        "Q",
        512,
        participant=slot.name,
    ))
    try:
        await asyncio.wait_for(chat_posted.wait(), 2)
        assert not discovery_entered.is_set()
        assert mutations == []
        result = await asyncio.wait_for(task, 2)
    finally:
        release_discovery.set()
        mutator.cancel()
        await asyncio.gather(mutator, return_exceptions=True)
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    assert result.text == "answer"
    assert len(requests) == 1
    assert requests[0][0] == "POST"
    assert requests[0][2]["model"] == route.model


@pytest.mark.asyncio
async def test_no_event_loop_turn_between_final_validation_and_chat_post(monkeypatch):
    settings = make_settings()
    slot = settings.collective_participants[0]
    route = slot.routes[0]
    callback_ran = asyncio.Event()
    post_invoked = asyncio.Event()
    requests = []
    loop = asyncio.get_running_loop()

    async def handler(request):
        requests.append(
            (request.method, request.url, json.loads(request.content))
        )
        return httpx.Response(200, json=chat_payload(route.model))

    real_client_class = httpx.AsyncClient
    real_post = real_client_class.post

    async def observed_post(self, *args, **kwargs):
        post_invoked.set()
        assert not callback_ran.is_set()
        return await real_post(self, *args, **kwargs)

    monkeypatch.setattr(real_client_class, "post", observed_post)
    install_mock_transport(monkeypatch, handler)
    forbid_discovery(monkeypatch)

    dispatch = CollectiveAI(settings, FreeLMClient(), asyncio.Semaphore(1))
    original_revalidate = dispatch._revalidate_candidate
    calls = []

    def revalidate(*args, **kwargs):
        result = original_revalidate(*args, **kwargs)
        calls.append(result)
        if len(calls) == 3:
            loop.call_soon(callback_ran.set)
        return result

    monkeypatch.setattr(dispatch, "_revalidate_candidate", revalidate)
    result = await dispatch.generate(
        (route,),
        "generation",
        "system",
        "Q",
        512,
        participant=slot.name,
    )

    assert post_invoked.is_set()
    assert len(calls) == 3
    assert len(requests) == 1
    assert requests[0][0] == "POST"
    assert requests[0][2]["model"] == route.model
    assert result.text == "answer"


@pytest.mark.asyncio
async def test_invalidated_evidence_during_semaphore_wait_produces_zero_chat_posts(
    monkeypatch
):
    settings = make_settings()
    slot = settings.collective_participants[0]
    route = slot.routes[0]
    requests = []

    async def handler(request):
        requests.append((request.method, request.url))
        return httpx.Response(500, json={"error": "unexpected request"})

    install_mock_transport(monkeypatch, handler)
    forbid_discovery(monkeypatch)

    holder = asyncio.Semaphore(1)
    await holder.acquire()
    semaphore = ObservedSemaphore(holder)
    dispatch = CollectiveAI(settings, FreeLMClient(), semaphore)
    task = asyncio.create_task(dispatch.generate(
        (route,),
        "generation",
        "system",
        "Q",
        512,
        participant=slot.name,
    ))
    try:
        await asyncio.wait_for(semaphore.waiting.wait(), 2)
        remove_route_identity(settings, route)
        holder.release()
        with pytest.raises(AIError) as caught:
            await asyncio.wait_for(task, 2)
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        if holder.locked():
            holder.release()

    assert caught.value.code == "route_evidence_unavailable"
    assert requests == []
    snapshot = await dispatch.budget.snapshot()
    assert snapshot["spent"]["generation"] == 0
    assert snapshot["committed"] == snapshot["spent"]


@pytest.mark.asyncio
async def test_canonical_bound_fallback_posts_exact_fallback_model_without_discovery(
    monkeypatch
):
    settings = make_settings()
    slot = settings.collective_participants[0]
    primary, fallback = slot.routes
    target_canonical = expected_canonical(settings, primary)
    replace_route_canonical(settings, fallback, target_canonical)
    requests = []

    async def handler(request):
        body = json.loads(request.content)
        requests.append((request.method, request.url, body))
        if (request.method != "POST"
                or not request.url.path.endswith("/chat/completions")):
            return httpx.Response(500, json={"error": "unexpected request"})
        return httpx.Response(200, json=chat_payload(fallback.model))

    install_mock_transport(monkeypatch, handler)
    forbid_discovery(monkeypatch)

    holder = asyncio.Semaphore(1)
    await holder.acquire()
    semaphore = ObservedSemaphore(holder)
    dispatch = CollectiveAI(settings, FreeLMClient(), semaphore)
    task = asyncio.create_task(dispatch.generate(
        settings.available_routes(slot),
        "generation",
        "system",
        "Q",
        512,
        participant=slot.name,
    ))
    try:
        await asyncio.wait_for(semaphore.waiting.wait(), 2)
        remove_route_identity(settings, primary)
        holder.release()
        result = await asyncio.wait_for(task, 2)
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        if holder.locked():
            holder.release()

    assert len(requests) == 1
    method, url, body = requests[0]
    assert method == "POST"
    assert url.host == "openrouter.ai"
    assert body["model"] == fallback.model
    assert result.text == "answer"
    assert result.requested_provider == fallback.provider
    assert result.requested_model == fallback.model
    assert result.actual_model == fallback.model
    assert result.canonical_model_id == target_canonical
    assert result.identity_confirmed is True


@pytest.mark.asyncio
async def test_dynamic_kilo_route_remains_excluded_before_transport(monkeypatch):
    settings = make_settings()
    slot = settings.collective_participants[1]
    route = next(route for route in slot.routes if route.provider == "kilo")
    requests = []

    async def handler(request):
        requests.append((request.method, request.url))
        return httpx.Response(500, json={"error": "unexpected request"})

    install_mock_transport(monkeypatch, handler)
    forbid_discovery(monkeypatch)

    dispatch = CollectiveAI(settings, FreeLMClient(), asyncio.Semaphore(1))
    with pytest.raises(AIError) as caught:
        await dispatch.generate(
            (route,),
            "generation",
            "system",
            "Q",
            512,
            participant=slot.name,
        )

    assert caught.value.code == "route_evidence_unavailable"
    assert requests == []


@pytest.mark.asyncio
async def test_standard_httpx_request_hook_is_registered_and_marks_dispatch(
    monkeypatch,
):
    settings = make_settings()
    route = settings.collective_participants[0].routes[0]
    created_clients = []
    requests = []
    fail_transport = False
    real_async_client = httpx.AsyncClient

    async def handler(request):
        requests.append((request.method, request.url.path))
        if fail_transport:
            raise httpx.ConnectError("transport failure after hook", request=request)
        return httpx.Response(200, json=chat_payload(route.model))

    def make_async_client(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        client = real_async_client(*args, **kwargs)
        created_clients.append(client)
        return client

    monkeypatch.setattr(httpx, "AsyncClient", make_async_client)
    forbid_discovery(monkeypatch)

    client = FreeLMClient()
    result = await client.generate(
        (route,), settings, "system", "question", 64
    )
    assert result.text == "answer"
    assert len(requests) == 1
    assert requests[0][0] == "POST"
    assert requests[0][1].endswith("/chat/completions")
    assert len(created_clients) == 1
    assert len(created_clients[0].event_hooks["request"]) == 1

    fail_transport = True
    with pytest.raises(AIError) as caught:
        await client.generate((route,), settings, "system", "question", 64)

    assert len(requests) == 2
    assert len(created_clients) == 2
    assert len(created_clients[1].event_hooks["request"]) == 1
    assert caught.value.dispatched is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "http_client",
    [
        pytest.param(SimpleNamespace(), id="missing-event-hooks"),
        pytest.param(
            SimpleNamespace(event_hooks=object()),
            id="event-hooks-not-mapping",
        ),
        pytest.param(SimpleNamespace(event_hooks={}), id="missing-request-hooks"),
        pytest.param(
            SimpleNamespace(event_hooks={"request": ()}),
            id="request-hooks-not-appendable",
        ),
        pytest.param(
            SimpleNamespace(event_hooks={"request": _RejectingRequestHooks()}),
            id="append-raises",
        ),
        pytest.param(
            SimpleNamespace(event_hooks={"request": _NoOpRequestHooks()}),
            id="append-does-not-register",
        ),
    ],
)
async def test_hook_registration_failure_blocks_chat_and_releases_reservation(
    monkeypatch, http_client
):
    import freelm

    settings = make_settings()
    slot = settings.collective_participants[0]
    route = slot.routes[0]
    ai = FreeLMClient()
    monkeypatch.setattr(ai, "_make_provider", lambda *args, **kwargs: object())
    chat_called = False

    class FakeClient:
        def __init__(self, *args, **kwargs):
            self._client = http_client

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def chat(self, *args, **kwargs):
            nonlocal chat_called
            chat_called = True
            raise AssertionError("chat must not run without a dispatch hook")

    monkeypatch.setattr(freelm, "AsyncFreeLLM", FakeClient)
    dispatch = CollectiveAI(settings, ai, asyncio.Semaphore(1))

    with pytest.raises(AIError) as caught:
        await dispatch.generate(
            (route,),
            "generation",
            "system",
            "Q",
            512,
            participant=slot.name,
        )

    assert caught.value.code == "transport_hook_unavailable"
    assert caught.value.dispatched is False
    assert not chat_called
    entries = list(dispatch.budget._entries.values())
    assert len(entries) == 1 and entries[0][2] == "released"
    snapshot = await dispatch.budget.snapshot()
    assert snapshot["spent"]["generation"] == 0
    assert snapshot["committed"] == snapshot["spent"]


@pytest.mark.asyncio
async def test_chat_preparation_failure_before_post_releases_reservation(monkeypatch):
    import freelm

    settings = make_settings()
    slot = settings.collective_participants[0]
    route = slot.routes[0]
    ai = FreeLMClient()
    monkeypatch.setattr(ai, "_make_provider", lambda *args, **kwargs: object())
    chat_entered = asyncio.Event()

    class FakeClient:
        def __init__(self, *args, **kwargs):
            self._client = SimpleNamespace(
                event_hooks={"request": [], "response": []}
            )

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def chat(self, *args, **kwargs):
            chat_entered.set()
            raise RuntimeError("preparation failed before POST")

    monkeypatch.setattr(freelm, "AsyncFreeLLM", FakeClient)
    dispatch = CollectiveAI(settings, ai, asyncio.Semaphore(1))

    with pytest.raises(AIError) as caught:
        await dispatch.generate(
            (route,),
            "generation",
            "system",
            "Q",
            512,
            participant=slot.name,
        )

    assert chat_entered.is_set()
    assert caught.value.dispatched is False
    assert dispatch.budget._entries
    assert all(entry[2] == "released" for entry in dispatch.budget._entries.values())
    snapshot = await dispatch.budget.snapshot()
    assert snapshot["spent"]["generation"] == 0
    assert snapshot["committed"] == snapshot["spent"]


@pytest.mark.asyncio
async def test_pre_hook_ai_error_cannot_claim_dispatched(monkeypatch):
    import freelm

    settings = make_settings()
    slot = settings.collective_participants[0]
    route = slot.routes[0]
    ai = FreeLMClient()
    monkeypatch.setattr(ai, "_make_provider", lambda *args, **kwargs: object())

    class FakeClient:
        def __init__(self, *args, **kwargs):
            self._client = SimpleNamespace(
                event_hooks={"request": [], "response": []}
            )

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def chat(self, *args, **kwargs):
            raise AIError(
                "provider_error",
                "preparation failed before POST",
                dispatched=True,
            )

    monkeypatch.setattr(freelm, "AsyncFreeLLM", FakeClient)
    dispatch = CollectiveAI(settings, ai, asyncio.Semaphore(1))

    with pytest.raises(AIError) as caught:
        await dispatch.generate(
            (route,),
            "generation",
            "system",
            "Q",
            512,
            participant=slot.name,
        )

    assert caught.value.dispatched is False
    snapshot = await dispatch.budget.snapshot()
    assert snapshot["spent"]["generation"] == 0
    assert snapshot["committed"] == snapshot["spent"]


@pytest.mark.asyncio
async def test_post_hook_ai_error_cannot_release_reserve(monkeypatch):
    import freelm

    settings = make_settings()
    slot = settings.collective_participants[0]
    route = slot.routes[0]
    ai = FreeLMClient()
    monkeypatch.setattr(ai, "_make_provider", lambda *args, **kwargs: object())

    class FakeClient:
        def __init__(self, *args, **kwargs):
            self._client = SimpleNamespace(
                event_hooks={"request": [], "response": []}
            )

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def chat(self, *args, **kwargs):
            request = SimpleNamespace(
                method="POST",
                url=SimpleNamespace(path="/chat/completions"),
            )
            for hook in self._client.event_hooks["request"]:
                await hook(request)
            raise AIError(
                "provider_error",
                "failure after chat POST",
                dispatched=False,
            )

    monkeypatch.setattr(freelm, "AsyncFreeLLM", FakeClient)
    dispatch = CollectiveAI(settings, ai, asyncio.Semaphore(1))

    with pytest.raises(AIError) as caught:
        await dispatch.generate(
            (route,),
            "generation",
            "system",
            "Q",
            512,
            participant=slot.name,
        )

    assert caught.value.dispatched is None
    snapshot = await dispatch.budget.snapshot()
    assert snapshot["spent"]["generation"] == reserve_tokens(settings, route)
    assert snapshot["committed"] == snapshot["spent"]


@pytest.mark.asyncio
async def test_cancellation_before_chat_post_releases_reservation(monkeypatch):
    import freelm

    settings = make_settings()
    slot = settings.collective_participants[0]
    route = slot.routes[0]
    ai = FreeLMClient()
    monkeypatch.setattr(ai, "_make_provider", lambda *args, **kwargs: object())
    chat_entered = asyncio.Event()
    never_release = asyncio.Event()

    class FakeClient:
        def __init__(self, *args, **kwargs):
            self._client = SimpleNamespace(
                event_hooks={"request": [], "response": []}
            )

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def chat(self, *args, **kwargs):
            chat_entered.set()
            await never_release.wait()

    monkeypatch.setattr(freelm, "AsyncFreeLLM", FakeClient)
    dispatch = CollectiveAI(settings, ai, asyncio.Semaphore(1))
    task = asyncio.create_task(dispatch.generate(
        (route,),
        "generation",
        "system",
        "Q",
        512,
        participant=slot.name,
    ))
    try:
        await asyncio.wait_for(chat_entered.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        never_release.set()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    entries = list(dispatch.budget._entries.values())
    assert len(entries) == 1 and entries[0][2] == "released"
    snapshot = await dispatch.budget.snapshot()
    assert snapshot["spent"]["generation"] == 0
    assert snapshot["committed"] == snapshot["spent"]


@pytest.mark.asyncio
async def test_transport_failure_after_actual_chat_post_charges_full_reserve(monkeypatch):
    settings = make_settings()
    slot = settings.collective_participants[0]
    route = slot.routes[0]
    post_started = asyncio.Event()

    async def handler(request):
        post_started.set()
        raise httpx.ConnectError("network failure", request=request)

    install_mock_transport(monkeypatch, handler)
    forbid_discovery(monkeypatch)

    dispatch = CollectiveAI(settings, FreeLMClient(), asyncio.Semaphore(1))
    with pytest.raises(AIError) as caught:
        await dispatch.generate(
            (route,),
            "generation",
            "system",
            "Q",
            512,
            participant=slot.name,
        )

    assert post_started.is_set()
    assert caught.value.dispatched is not False
    snapshot = await dispatch.budget.snapshot()
    assert snapshot["spent"]["generation"] == reserve_tokens(settings, route)
    assert snapshot["committed"] == snapshot["spent"]


@pytest.mark.asyncio
async def test_cancellation_after_actual_chat_post_keeps_full_reserve(monkeypatch):
    settings = make_settings()
    slot = settings.collective_participants[0]
    route = slot.routes[0]
    post_started = asyncio.Event()
    never_release = asyncio.Event()
    requests = []

    async def handler(request):
        requests.append(
            (request.method, request.url, json.loads(request.content))
        )
        post_started.set()
        await never_release.wait()
        return httpx.Response(200, json=chat_payload(route.model))

    install_mock_transport(monkeypatch, handler)
    forbid_discovery(monkeypatch)

    dispatch = CollectiveAI(settings, FreeLMClient(), asyncio.Semaphore(1))
    task = asyncio.create_task(dispatch.generate(
        (route,),
        "generation",
        "system",
        "Q",
        512,
        participant=slot.name,
    ))
    try:
        await asyncio.wait_for(post_started.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        never_release.set()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    assert len(requests) == 1
    assert requests[0][0] == "POST"
    assert requests[0][2]["model"] == route.model
    snapshot = await dispatch.budget.snapshot()
    assert snapshot["spent"]["generation"] == reserve_tokens(settings, route)
    assert snapshot["committed"] == snapshot["spent"]
