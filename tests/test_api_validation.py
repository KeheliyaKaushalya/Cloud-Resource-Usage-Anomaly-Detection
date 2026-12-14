"""Exercise HTTP hardening, including cases ordinary JSON clients cannot encode."""
import json
from datetime import datetime, timedelta

import numpy as np
from fastapi.testclient import TestClient
import pytest

from backend.api import create_app
from backend.config import MAX_BATCH_SIZE, MAX_IO_READING
from src.preprocess import SCALED


def assert_invalid(response, fake_model, loc):
    assert response.status_code == 422, response.text
    body = response.json()
    assert body["code"] == "validation_error"
    assert any(error["loc"] == loc for error in body["detail"])
    assert all(set(error) == {"loc", "msg", "type"} for error in body["detail"])
    assert fake_model.inputs == []


@pytest.mark.parametrize("field", ["CPU_Usage", "Memory_Usage", "Disk_IO", "Network_IO"])
@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), float("-inf"), True, "42"])
def test_nonfinite_and_coerced_numbers(client, fake_model, metrics, field, invalid):
    # Test raw JSON because httpx refuses to encode NaN and infinity.
    body = json.dumps(dict(metrics, **{field: invalid}))
    response = client.post("/predict", content=body, headers={"Content-Type": "application/json"})
    assert_invalid(response, fake_model, ["body", field])


@pytest.mark.parametrize("field", ["Disk_IO", "Network_IO"])
@pytest.mark.parametrize("invalid", [-0.01, MAX_IO_READING + 1, 1e308])
def test_io_range(client, fake_model, metrics, field, invalid):
    assert_invalid(client.post("/predict", json=dict(metrics, **{field: invalid})),
                   fake_model, ["body", field])


@pytest.mark.parametrize("value", [0, MAX_IO_READING])
def test_io_boundaries(client, metrics, value):
    assert client.post("/predict", json=dict(metrics, Disk_IO=value, Network_IO=value)).status_code == 200


@pytest.mark.parametrize("value", ["", "NaT", "2025-02-29T12:00:00", "2025-07-01", 1750000000,
                                  "9999-01-01T00:00:00", "2025-07-01T10:00:00+01:99",
                                  "2025-07-01T25:00:00", "0001-01-01T00:00:00+23:00"])
def test_timestamp_rejects_invalid_values(client, fake_model, metrics, value):
    assert_invalid(client.post("/predict", json=dict(metrics, timestamp=value)),
                   fake_model, ["body", "timestamp"])


def test_timezone_normalization_and_fractional_seconds(client, fake_model, metrics, prediction_service):
    readings = [dict(metrics, timestamp="2025-07-01T10:00:00.123456Z"),
                dict(metrics, timestamp="2025-07-01T15:30:01+05:30"),
                dict(metrics, timestamp="2025-07-01 10:00:02")]
    response = client.post("/predict/batch", json={"metrics": readings})
    assert response.status_code == 200, response.text
    assert [r["index"] for r in response.json()["results"]] == [0, 1, 2]
    raw = prediction_service.preprocessor["scaler"].inverse_transform(fake_model.inputs[0][SCALED])
    assert raw[:, SCALED.index("hour")].tolist() == pytest.approx([10, 10, 10])


def test_timezone_crosses_day_boundary(client, fake_model, metrics, prediction_service):
    response = client.post("/predict", json=dict(metrics, timestamp="2025-07-01T01:00:00+05:30"))
    assert response.status_code == 200
    raw = prediction_service.preprocessor["scaler"].inverse_transform(fake_model.inputs[0][SCALED])[0]
    assert raw[SCALED.index("hour")] == pytest.approx(19)
    assert raw[SCALED.index("day_of_week")] == pytest.approx(0)  # Monday in UTC


@pytest.mark.parametrize("field", ["User_ID", "Workload_Type"])
@pytest.mark.parametrize("invalid", ["", "   ", "a" * 129, "ab\x00cd", 123])
def test_identifier_validation(client, fake_model, metrics, field, invalid):
    assert_invalid(client.post("/predict", json=dict(metrics, **{field: invalid})),
                   fake_model, ["body", field])


def test_trimmed_and_unseen_user_still_supported(client, fake_model, metrics):
    response = client.post("/predict", json=dict(metrics, User_ID=" new_user ", Workload_Type=" Web_Service "))
    assert response.status_code == 200
    assert fake_model.inputs[0]["User_ID"].tolist() == [-1]


def test_extra_fields_are_rejected(client, fake_model, metrics):
    assert_invalid(client.post("/predict", json=dict(metrics, unexpected="private-input")),
                   fake_model, ["body", "unexpected"])


def test_unknown_field_with_invalid_unicode_does_not_crash(client, fake_model, metrics):
    response = client.post("/predict", content=json.dumps(dict(metrics, **{"\ud800": "value"})),
                           headers={"Content-Type": "application/json"})
    assert response.status_code == 422, response.text
    assert fake_model.inputs == []


def test_batch_limit_rejects_before_inference(client, fake_model, metrics):
    response = client.post("/predict/batch", json={"metrics": [metrics] * (MAX_BATCH_SIZE + 1)})
    assert_invalid(response, fake_model, ["body", "metrics"])


def test_maximum_batch_size_accepted(client, metrics):
    start = datetime(2025, 7, 1)
    readings = [dict(metrics, timestamp=(start + timedelta(seconds=i)).isoformat())
                for i in range(MAX_BATCH_SIZE)]
    response = client.post("/predict/batch", json={"metrics": readings})
    assert response.status_code == 200, response.text
    assert response.json()["total"] == MAX_BATCH_SIZE
    assert [r["index"] for r in response.json()["results"]] == list(range(MAX_BATCH_SIZE))


def test_duplicate_user_and_normalized_timestamp_rejected(client, fake_model, metrics):
    readings = [dict(metrics, timestamp="2025-07-01T10:00:00"),
                dict(metrics, timestamp="2025-07-01T15:30:00+05:30", CPU_Usage=1)]
    response = client.post("/predict/batch", json={"metrics": readings})
    assert_invalid(response, fake_model, ["body", "metrics", 1, "timestamp"])
    assert response.json()["detail"][0]["type"] == "duplicate_reading"


def test_different_users_can_share_a_timestamp(client, metrics):
    response = client.post("/predict/batch", json={"metrics": [metrics, dict(metrics, User_ID="user_2")]})
    assert response.status_code == 200


def test_invalid_batch_is_atomic(client, fake_model, metrics):
    response = client.post("/predict/batch", json={"metrics": [metrics, dict(metrics, Disk_IO=-1)]})
    assert_invalid(response, fake_model, ["body", "metrics", 1, "Disk_IO"])


def test_malformed_json_returns_safe_error(client, fake_model):
    response = client.post("/predict", content='{"private-input":', headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    assert response.json()["code"] == "validation_error"
    assert "private-input" not in response.text
    assert fake_model.inputs == []


def test_http_errors_preserve_status_and_allow_header(client):
    assert client.get("/does-not-exist").json() == {"code": "not_found", "detail": "Not Found"}
    response = client.get("/predict")
    assert response.status_code == 405
    assert "POST" in response.headers["allow"]
    assert response.json()["code"] == "method_not_allowed"


def test_openapi_documents_limits_and_error_contract(client):
    spec = client.get("/openapi.json").json()
    schemas = spec["components"]["schemas"]
    assert schemas["BatchMetrics"]["properties"]["metrics"]["maxItems"] == MAX_BATCH_SIZE
    assert schemas["BatchMetrics"]["properties"]["metrics"]["minItems"] == 1
    assert schemas["CloudMetrics"]["properties"]["CPU_Usage"]["maximum"] == 100
    for endpoint in ["/predict", "/predict/batch"]:
        responses = spec["paths"][endpoint]["post"]["responses"]
        assert responses["422"]["content"]["application/json"]["schema"]["$ref"].endswith("/ValidationErrorResponse")
        assert responses["500"]["content"]["application/json"]["schema"]["$ref"].endswith("/ErrorResponse")


def test_cors_defaults_allow_local_but_not_unknown_origins(prediction_service, monkeypatch):
    monkeypatch.delenv("API_CORS_ORIGINS", raising=False)
    with TestClient(create_app(service_factory=lambda: prediction_service)) as client:
        headers = {"Access-Control-Request-Method": "POST", "Origin": "http://localhost:8501"}
        response = client.options("/predict", headers=headers)
        assert response.status_code == 200
        assert response.headers["access-control-allow-origin"] == headers["Origin"]
        assert "access-control-allow-credentials" not in response.headers
        headers["Origin"] = "https://untrusted.example"
        response = client.options("/predict", headers=headers)
        assert response.status_code == 400
        assert "access-control-allow-origin" not in response.headers


def test_custom_cors_origins_and_wildcard_rejection(prediction_service, monkeypatch):
    monkeypatch.setenv("API_CORS_ORIGINS", " https://dashboard.example, https://other.example ")
    with TestClient(create_app(service_factory=lambda: prediction_service)) as client:
        response = client.get("/health", headers={"Origin": "https://dashboard.example"})
        assert response.headers["access-control-allow-origin"] == "https://dashboard.example"
    monkeypatch.setenv("API_CORS_ORIGINS", "*")
    with pytest.raises(ValueError, match="explicit origins"):
        create_app(service_factory=lambda: prediction_service)


def test_internal_error_is_safe_and_readable_from_allowed_origin(prediction_service, monkeypatch, metrics, caplog):
    monkeypatch.delenv("API_CORS_ORIGINS", raising=False)
    def fail(_reading):
        raise RuntimeError("private stack detail")
    monkeypatch.setattr(prediction_service, "predict", fail)
    with TestClient(create_app(service_factory=lambda: prediction_service)) as client:
        response = client.post("/predict", json=metrics, headers={"Origin": "http://localhost:8501"})
    assert response.status_code == 500
    assert response.json() == {"code": "internal_error", "detail": "Internal server error"}
    assert response.headers["access-control-allow-origin"] == "http://localhost:8501"
    assert "private stack detail" not in response.text
    assert "private stack detail" in caplog.text


@pytest.mark.parametrize("scores", [[], [float("nan")], [1.1], [-0.1], [0.2, 0.3]])
def test_invalid_model_scores_are_server_errors(client, fake_model, metrics, monkeypatch, scores):
    # The model must return exactly one finite probability per input row.
    monkeypatch.setattr(fake_model, "predict_proba", lambda _: np.column_stack(
        (1 - np.array(scores), np.array(scores))))
    response = client.post("/predict", json=metrics)
    assert response.status_code == 500
    assert response.json() == {"code": "internal_error", "detail": "Internal server error"}
