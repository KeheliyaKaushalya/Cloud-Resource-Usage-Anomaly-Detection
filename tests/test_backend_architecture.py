"""Lifecycle, dependency isolation and service-level inference regression tests."""
import copy
import subprocess
import sys

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from backend.api import create_app
from backend.prediction_service import PredictionService
from src.paths import PROJECT_ROOT
from src.preprocess import SCALED


def test_import_and_app_creation_do_not_load_artifacts():
    # Fresh interpreter so an earlier import cannot conceal eager loading.
    code = '''
from unittest.mock import patch
with patch("src.models.load_serving_bundle", side_effect=AssertionError("eager load")):
    from backend.api import app, create_app
    from backend.schemas import CloudMetrics
    assert not hasattr(app.state, "prediction_service")
    assert not hasattr(create_app().state, "prediction_service")
'''
    result = subprocess.run([sys.executable, "-c", code], cwd=PROJECT_ROOT,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr


def test_model_service_is_loaded_once_per_lifespan(prediction_service, metrics):
    loads = []

    def factory():
        loads.append(True)
        return prediction_service

    app = create_app(service_factory=factory)
    assert loads == []
    with TestClient(app) as client:
        assert app.state.prediction_service is prediction_service
        for _ in range(2):
            assert client.post("/predict", json=metrics).status_code == 200
            assert client.get("/model/info").status_code == 200
        assert loads == [True]
    assert not hasattr(app.state, "prediction_service")
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert loads == [True, True]


def test_invalid_artifact_fails_startup_without_partial_state():
    def factory():
        raise FileNotFoundError("missing artifact")

    app = create_app(service_factory=factory)
    with pytest.raises(FileNotFoundError, match="missing artifact"):
        with TestClient(app):
            pytest.fail("Invalid artifact must prevent startup")
    assert not hasattr(app.state, "prediction_service")


def test_two_app_instances_keep_separate_prediction_policies(api_bundle, prediction_service, metrics):
    other = PredictionService(api_bundle)
    other.model = type(prediction_service.model)(other.preprocessor["scaler"])
    prediction_service.decision_threshold = 0.1
    other.decision_threshold = 0.95
    with TestClient(create_app(service_factory=lambda: prediction_service)) as first:
        with TestClient(create_app(service_factory=lambda: other)) as second:
            a = first.post("/predict", json=metrics).json()
            b = second.post("/predict", json=metrics).json()
            assert a["anomaly_probability"] == b["anomaly_probability"]
            assert (a["prediction"], b["prediction"]) == (1, 0)
            assert first.get("/model/info").json()["decision_threshold"] == 0.1
            assert second.get("/model/info").json()["decision_threshold"] == 0.95


def test_service_can_predict_without_http(prediction_service, fake_model, metrics):
    earlier = dict(metrics, CPU_Usage=25.0, timestamp="2026-04-27T10:25:00")
    readings = [metrics, earlier]
    original = copy.deepcopy(readings)
    result = prediction_service.predict_batch(readings)
    assert result["total"] == 2
    assert [r["prediction"] for r in result["results"]] == [1, 0]
    assert readings == original
    raw = pd.DataFrame(prediction_service.preprocessor["scaler"].inverse_transform(
        fake_model.inputs[0][SCALED]), columns=SCALED)
    assert raw["cpu_rolling_mean"].tolist() == pytest.approx([(85.5 + 25) / 2, 25])
    # A separate single request must not retain the preceding batch history.
    single = prediction_service.predict(metrics)
    raw = pd.DataFrame(prediction_service.preprocessor["scaler"].inverse_transform(
        fake_model.inputs[1][SCALED]), columns=SCALED)
    assert raw["cpu_rolling_mean"].tolist() == pytest.approx([85.5])
    assert single["prediction"] == 1


def test_metadata_returns_independent_collections(prediction_service):
    info = prediction_service.model_info()
    original = copy.deepcopy(info)
    info["workload_types"].clear()
    info["validation_metrics"].clear()
    assert prediction_service.model_info() == original


def test_workload_validation_uses_app_service(client, prediction_service, fake_model, metrics):
    prediction_service.workload_types = ("Backup",)
    response = client.post("/predict", json=metrics)
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "Workload_Type"]
    assert "Backup" in response.json()["detail"][0]["msg"]
    assert fake_model.inputs == []
    assert client.get("/model/info").json()["workload_types"] == ["Backup"]


def test_invalid_batch_workloads_report_all_member_indices(client, fake_model, metrics):
    response = client.post("/predict/batch", json={"metrics": [
        metrics, dict(metrics, Workload_Type="Unknown", timestamp="2026-04-27T10:31:00"),
        dict(metrics, Workload_Type="Other", timestamp="2026-04-27T10:32:00")
    ]})
    assert response.status_code == 422
    assert [err["loc"] for err in response.json()["detail"]] == [
        ["body", "metrics", 1, "Workload_Type"], ["body", "metrics", 2, "Workload_Type"]
    ]
    assert fake_model.inputs == []


def test_batch_response_is_documented_in_openapi(client):
    spec = client.get("/openapi.json").json()
    response = spec["paths"]["/predict/batch"]["post"]["responses"]["200"]
    assert response["content"]["application/json"]["schema"]["$ref"].endswith("/BatchPredictionResponse")
    assert set(spec["components"]["schemas"]["BatchPredictionItem"]["properties"]) == {
        "index", "prediction", "anomaly_probability", "confidence", "decision_threshold"
    }
