"""HTTP contract tests; predictions are controlled by the model test double."""
from datetime import datetime

import pytest


def test_root(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {
        "message": "Cloud Anomaly Detection API",
        "status": "running",
        "version": "1.0.0",
    }


def test_health_check(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    datetime.fromisoformat(body["timestamp"])


@pytest.mark.parametrize("cpu, label, probability, confidence", [
    (85.5, 1, 0.9, 0.9), (45.2, 0, 0.2, 0.8),
])
def test_single_prediction(client, fake_model, metrics, cpu, label, probability, confidence, prediction_service):
    metrics["CPU_Usage"] = cpu
    response = client.post("/predict", json=metrics)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["prediction"] == label
    assert body["anomaly_probability"] == pytest.approx(probability)
    assert body["confidence"] == pytest.approx(confidence)
    datetime.fromisoformat(body["timestamp"])
    frame, = fake_model.inputs
    preprocessor = prediction_service.preprocessor
    from src.preprocess import SCALED
    raw = dict(zip(SCALED, preprocessor["scaler"].inverse_transform(frame[SCALED])[0]))
    assert raw["CPU_Usage"] == pytest.approx(cpu)
    assert raw["hour"] == pytest.approx(10)
    expected = dict(sorted(zip(frame.columns, fake_model.feature_importances_),
                           key=lambda item: item[1], reverse=True)[:5])
    assert body["feature_importance"] == pytest.approx(expected)


def test_batch_prediction(client, fake_model, metrics):
    second = dict(metrics, CPU_Usage=45.2, timestamp="2026-04-27T10:35:00")
    response = client.post("/predict/batch", json={"metrics": [metrics, second]})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["total"] == 2
    assert body["anomalies_detected"] == 1
    assert [row["index"] for row in body["results"]] == [0, 1]
    assert [row["prediction"] for row in body["results"]] == [1, 0]
    assert [row["anomaly_probability"] for row in body["results"]] == pytest.approx([0.9, 0.2])
    assert [row["confidence"] for row in body["results"]] == pytest.approx([0.9, 0.8])
    frame, = fake_model.inputs
    assert len(frame) == 2


def test_model_info(client, fake_model):
    response = client.get("/model/info")
    assert response.status_code == 200
    body = response.json()
    assert body["model_type"] == "Random Forest"
    assert body["n_features"] == len(fake_model.feature_importances_)
    assert body["n_estimators"] == fake_model.n_estimators
    assert body["performance"] is None
    assert body["evaluation_status"] == "validation_only"
    from src.evaluate import evaluate_bundle
    from src.models import load_serving_bundle
    report = evaluate_bundle(load_serving_bundle())
    assert body["validation_rows"] == report["rows"]
    assert body["validation_anomaly_count"] == report["anomaly_count"]
    assert body["validation_decision_rule"] == "validation_max_f1"
    assert body["validation_metrics"] == report["models"]["Random Forest"]["metrics"]
    assert body["decision_threshold"] == report["models"]["Random Forest"]["threshold"]


@pytest.mark.parametrize("endpoint", ["/predict", "/predict/batch"])
def test_model_failure_returns_server_error(prediction_service, fake_model, metrics, monkeypatch, endpoint, caplog):
    def fail(frame):
        raise RuntimeError("simulated model failure")

    monkeypatch.setattr(fake_model, "predict_proba", fail)
    payload = metrics if endpoint == "/predict" else {"metrics": [metrics]}
    from fastapi.testclient import TestClient
    from backend.api import create_app
    with TestClient(create_app(service_factory=lambda: prediction_service),
                    raise_server_exceptions=False) as client:
        response = client.post(endpoint, json=payload)
    assert response.status_code == 500
    assert response.json() == {"code": "internal_error", "detail": "Internal server error"}
    assert "simulated model failure" not in response.text
    assert "simulated model failure" in caplog.text


def test_batch_preserves_request_order(client, metrics):
    earlier = dict(metrics, CPU_Usage=45.2, timestamp="2026-04-27T10:25:00")
    response = client.post("/predict/batch", json={"metrics": [metrics, earlier]})
    assert response.status_code == 200, response.text
    assert [row["prediction"] for row in response.json()["results"]] == [1, 0]
