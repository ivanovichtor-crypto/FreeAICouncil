from types import SimpleNamespace

import pytest
from freelm.errors import NoProvidersAvailable, ProviderError, Transient

from app.ai import FreeLMClient


def wrapped(error, nested):
    if not nested:
        return error
    candidate = SimpleNamespace(provider=SimpleNamespace(name="groq"), model="test")
    return NoProvidersAvailable([(candidate, error)])


@pytest.mark.parametrize("nested", [False, True], ids=["direct", "nested"])
@pytest.mark.parametrize("message", ["timeout: ", "timeout: read deadline exceeded",
                                     "timeout: no answer within the call's deadline"])
def test_freelm_transient_timeout(nested, message):
    # FreeLM 0.5.2 client._ado and _timed_out use this exact marker.
    error = wrapped(Transient("groq", 0, message), nested)
    assert FreeLMClient._classify_error(error) == "timeout"


@pytest.mark.parametrize("nested", [False, True], ids=["direct", "nested"])
@pytest.mark.parametrize("error", [
    Transient("groq", 0, "transport: connection refused"),
    Transient("groq", 0, "transport: proxy timeout negotiating connection"),
    Transient("groq", 0, ""),
    Transient("groq", 0, "unknown timeout"),
    ProviderError("groq", 0, "timeout: arbitrary provider message"),
    Transient("groq", 503, "timeout: upstream response"),
])
def test_transport_error_is_not_timeout(nested, error):
    expected = "provider_unavailable" if error.status == 503 else "provider_error"
    assert FreeLMClient._classify_error(wrapped(error, nested)) == expected
