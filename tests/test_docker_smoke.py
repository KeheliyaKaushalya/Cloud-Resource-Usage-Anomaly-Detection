"""Exercise the Compose smoke check against a real in-process API, not Docker."""
import pytest
from fastapi.testclient import TestClient

from backend.api import create_app
from dashboard.api_client import APIClient
from scripts.docker_smoke import seed, verify


def dashboard_client(http):
    def transport(method, url, *, timeout, allow_redirects, **kwargs):
        return http.request(method, url, follow_redirects=allow_redirects, **kwargs)
    return APIClient(base_url="http://testserver", transport=transport)


def test_smoke_batch_survives_app_recreation():
    # Autouse database fixture gives both apps the same isolated temporary DB.
    with TestClient(create_app()) as http:
        request_id = seed(dashboard_client(http))
    with TestClient(create_app()) as http:
        client = dashboard_client(http)
        rows = verify(client, request_id)
        assert len(rows) == 2
        assert len(client.history().items) == 2  # verify does not submit another batch


def test_smoke_rejects_missing_request():
    with TestClient(create_app()) as http:
        with pytest.raises(RuntimeError, match="Persisted batch"):
            verify(dashboard_client(http), "a" * 32)


def test_smoke_rejects_invalid_request_before_network():
    with pytest.raises(ValueError, match="request ID"):
        verify(None, "not-a-request")
