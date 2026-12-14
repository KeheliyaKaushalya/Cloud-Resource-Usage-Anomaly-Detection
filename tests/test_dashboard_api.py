"""HTTP client contracts, integration with FastAPI, and history navigation."""
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest
import requests

from dashboard.api_client import APIClient, APIError, DEFAULT_API_URL
from dashboard.history import HistoryNavigator


class Response:
    def __init__(self, status=200, body=None, headers=None):
        self.status_code = status
        self.body = body
        self.headers = headers or {}

    def json(self):
        if isinstance(self.body, Exception):
            raise self.body
        return self.body


def fake_transport(response):
    calls = []

    def transport(*args, **kwargs):
        calls.append((args, kwargs))
        if isinstance(response, Exception):
            raise response
        return response
    return transport, calls


def through_http_contract(client):
    def transport(method, url, *, params, json, timeout, allow_redirects):
        return client.request(method, urlsplit(url).path, params=params, json=json,
                              follow_redirects=allow_redirects)
    return APIClient(transport=transport)


def test_configuration(monkeypatch):
    monkeypatch.delenv("API_BASE_URL", raising=False)
    assert APIClient().base_url == DEFAULT_API_URL
    monkeypatch.setenv("API_BASE_URL", "http://api:8000/")
    assert APIClient().base_url == "http://api:8000"
    assert APIClient("https://example.test").base_url == "https://example.test"


@pytest.mark.parametrize("url", ["", "api:8000", "file:///tmp/x", "http://user:pass@api", "http://api/path", "http://api?x=1", "http://api#x", "http://api:bad"])
def test_invalid_origin(url):
    with pytest.raises(APIError, match="API_BASE_URL"):
        APIClient(url)


def test_success_contract_and_timeout_parameters(metrics):
    response = Response(body={"prediction": 1, "anomaly_probability": .9, "confidence": .9,
                              "decision_threshold": .5, "timestamp": "2025-07-01T00:00:00",
                              "feature_importance": {"CPU_Usage": .3}},
                        headers={"X-Prediction-Request-ID": "a" * 32})
    transport, calls = fake_transport(response)
    saved = APIClient(transport=transport).predict(metrics)
    assert saved.request_id == "a" * 32
    assert saved.result.prediction == 1
    assert calls == [(("POST", DEFAULT_API_URL + "/predict"),
                      {"params": None, "json": metrics, "timeout": (3.0, 20.0), "allow_redirects": False})]


@pytest.mark.parametrize("error", [requests.Timeout("secret"), requests.ConnectionError("secret"), requests.RequestException("secret")])
def test_transport_failures_never_retry(error, metrics):
    transport, calls = fake_transport(error)
    api = APIClient(transport=transport)
    with pytest.raises(APIError) as caught:
        api.predict(metrics)
    assert caught.value.outcome_unknown
    assert "secret" not in str(caught.value)
    assert len(calls) == 1
    with pytest.raises(APIError) as caught:
        api.health()
    assert not caught.value.outcome_unknown


@pytest.mark.parametrize("status", [301, 400, 404, 405, 429, 500, 503])
def test_non_success_responses(status, metrics):
    transport, calls = fake_transport(Response(status, {"detail": "secret"}))
    with pytest.raises(APIError) as caught:
        APIClient(transport=transport).predict(metrics)
    assert caught.value.status == status
    assert caught.value.outcome_unknown == (status < 400 or status >= 500)
    assert "secret" not in str(caught.value)
    assert len(calls) == 1


def test_validation_error_reports_locations_only(metrics):
    response = Response(422, {"detail": [{"loc": ["body", "CPU_Usage"], "msg": "secret", "input": "secret"}]})
    transport, _ = fake_transport(response)
    with pytest.raises(APIError) as caught:
        APIClient(transport=transport).predict(metrics)
    assert caught.value.issues == ("body.CPU_Usage",)
    assert not caught.value.outcome_unknown
    assert "secret" not in str(caught.value)


@pytest.mark.parametrize("body", [None, {}, {"prediction": 1}, ValueError("secret")])
def test_bad_success_payload(body, metrics):
    transport, _ = fake_transport(Response(body=body))
    with pytest.raises(APIError, match="incompatible") as caught:
        APIClient(transport=transport).predict(metrics)
    assert caught.value.outcome_unknown


def test_missing_persistence_confirmation(metrics):
    response = Response(body={"prediction": 0, "anomaly_probability": .2, "confidence": .8,
                              "decision_threshold": .5, "timestamp": "2025-07-01T00:00:00",
                              "feature_importance": {}})
    transport, _ = fake_transport(response)
    with pytest.raises(APIError, match="did not confirm") as caught:
        APIClient(transport=transport).predict(metrics)
    assert caught.value.outcome_unknown


def test_real_api_contract_and_history(client, metrics):
    api = through_http_contract(client)
    assert api.health().status == "healthy"
    info = api.model_info()
    assert info.model_type == "Random Forest"
    assert metrics["Workload_Type"] in info.workload_types
    saved = api.predict(metrics)
    page = api.history(request_id=saved.request_id)
    assert len(page.items) == 1
    item = page.items[0]
    assert item.user_id == metrics["User_ID"]
    assert item.prediction == saved.result.prediction
    assert item.anomaly_probability == saved.result.anomaly_probability
    assert item.decision_threshold == info.decision_threshold
    assert api.prediction_detail(item.id) == item
    assert page.next_before_id is None


def test_real_api_validation_and_missing_record(client, metrics):
    api = through_http_contract(client)
    with pytest.raises(APIError) as error:
        api.predict({**metrics, "CPU_Usage": 125})
    assert error.value.status == 422
    assert "body.CPU_Usage" in error.value.issues
    assert api.history().items == []
    with pytest.raises(APIError) as error:
        api.prediction_detail(1)
    assert error.value.status == 404


def test_history_navigation_real_api(client, metrics):
    api = through_http_contract(client)
    for _ in range(3):
        api.predict(metrics)
    api.predict({**metrics, "User_ID": "other"})
    nav = HistoryNavigator()
    nav.search(api, limit=1, user_id=metrics["User_ID"], prediction=1)
    first = nav.page.items[0].id
    nav.next(api)
    second = nav.page.items[0].id
    assert second < first
    assert nav.filters["user_id"] == metrics["User_ID"]
    nav.next(api)
    assert nav.page.next_before_id is None
    nav.next(api)
    assert len(nav.cursors) == 3
    nav.previous(api)
    assert nav.page.items[0].id == second
    nav.previous(api)
    assert nav.page.items[0].id == first
    nav.search(api, limit=10, user_id="other")
    assert len(nav.cursors) == 1
    assert len(nav.page.items) == 1
    assert nav.page.items[0].user_id == "other"


def test_navigation_failure_preserves_loaded_state():
    class Client:
        def history(self, **kwargs):
            if kwargs.get("before_id") or kwargs.get("user_id"):
                raise APIError("failure")
            return SimpleNamespace(items=[], next_before_id=10)
    nav = HistoryNavigator()
    nav.search(Client(), limit=10)
    old = nav.page
    with pytest.raises(APIError):
        nav.next(Client())
    with pytest.raises(APIError):
        nav.search(Client(), user_id="new")
    assert nav.cursors == [None]
    assert nav.filters == {"limit": 10}
    assert nav.page is old


@pytest.mark.parametrize("event_id", [0, -1, True, "1", 2**63])
def test_invalid_detail_id_never_requests(event_id):
    transport, calls = fake_transport(Response())
    with pytest.raises(APIError):
        APIClient(transport=transport).prediction_detail(event_id)
    assert not calls
