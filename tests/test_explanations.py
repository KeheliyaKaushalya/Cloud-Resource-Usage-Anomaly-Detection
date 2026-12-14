"""Real-model TreeSHAP, optional API contract and dashboard transport checks."""
import math
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.api import create_app
from backend.prediction_service import PredictionService
from backend.schemas import CloudMetrics, PredictionResponse
from dashboard.api_client import APIClient, APIError
from src.preprocess import preprocess_data


@pytest.fixture(scope="module")
def real_service(api_bundle):
    return PredictionService(api_bundle)


@pytest.fixture
def real_client(real_service):
    with TestClient(create_app(service_factory=lambda: real_service)) as client:
        yield client


def test_default_prediction_unchanged(client, metrics, monkeypatch):
    def forbidden(*args):
        pytest.fail("Ordinary predictions must not compute SHAP")
    monkeypatch.setattr("backend.explanations.explain_probability", forbidden)
    for suffix in ("", "?explain=false"):
        response = client.post("/predict" + suffix, json=metrics)
        assert response.status_code == 200
        assert "explanation" not in response.json()
    assert client.post("/predict/batch", json={"metrics": [metrics]}).status_code == 200


@pytest.mark.parametrize("cpu,user", [(85.5,"user_1"), (25.5,"user_1"), (85.5,"unseen_user")])
def test_real_shap_exact_probability_and_transformed_values(real_service, metrics, cpu, user):
    reading = CloudMetrics.model_validate({**metrics, "CPU_Usage": cpu, "User_ID": user}).model_dump()
    expected = preprocess_data(pd.DataFrame([reading]), preprocessor=real_service.preprocessor)
    result = real_service.predict(reading, explain=True)
    normal = real_service.predict(reading)
    for field in ("prediction", "anomaly_probability", "confidence", "decision_threshold", "feature_importance"):
        assert result[field] == normal[field]
    explanation = result["explanation"]
    rows = explanation["contributions"]
    assert [row["feature"] for row in rows] == list(expected.columns)
    np.testing.assert_allclose([row["transformed_value"] for row in rows], expected.iloc[0])
    assert math.fsum(row["shap_value"] for row in rows) + explanation["baseline_probability"] == pytest.approx(result["anomaly_probability"], abs=1e-6)
    assert result["anomaly_probability"] == pytest.approx(real_service.model.predict_proba(expected)[0,1])
    assert np.isfinite([row["shap_value"] for row in rows]).all()


def test_explanation_uses_same_frame_once(real_service, metrics, monkeypatch):
    from backend import prediction_service, explanations
    original_transform = prediction_service.preprocess_data
    original_explain = explanations.explain_probability
    frames = []
    def transform(*args, **kwargs):
        frame = original_transform(*args, **kwargs)
        frames.append(frame)
        return frame
    def explain(model, frame, score):
        assert len(frames) == 1
        pd.testing.assert_frame_equal(frame, frames[0])
        return original_explain(model, frame, score)
    monkeypatch.setattr(prediction_service, "preprocess_data", transform)
    monkeypatch.setattr(explanations, "explain_probability", explain)
    real_service.predict(CloudMetrics.model_validate(metrics).model_dump(), explain=True)


def test_explained_api_persists_once_and_preserves_history_contract(real_client, metrics):
    response = real_client.post("/predict?explain=true", json=metrics)
    assert response.status_code == 200
    result = PredictionResponse.model_validate(response.json())
    assert result.explanation is not None
    request_id = response.headers["X-Prediction-Request-ID"]
    history = real_client.get("/predictions", params={"request_id": request_id}).json()["items"]
    assert len(history) == 1
    assert history[0]["anomaly_probability"] == result.anomaly_probability
    assert "explanation" not in history[0]


def test_invalid_explanation_request_never_persists(client, metrics):
    assert client.post("/predict?explain=true", json={**metrics,"CPU_Usage": 120}).status_code == 422
    assert client.post("/predict?explain=unknown", json=metrics).status_code == 422
    assert client.get("/predictions").json()["items"] == []


@pytest.mark.parametrize("kind", ["exception", "wrong_sum", "missing"])
def test_explanation_failure_is_safe_and_precedes_persistence(real_client, real_service, metrics, monkeypatch, kind):
    def fail(*args):
        if kind == "exception":
            raise RuntimeError("private model details")
        return {"method":"tree_shap_path_dependent", "baseline_probability":0,
                "contributions":[{"feature":"CPU_Usage","transformed_value":0,"shap_value":-5}]}
    if kind == "missing":
        original = real_service.predict
        monkeypatch.setattr(real_service, "predict", lambda reading, **kw: original(reading))
    else:
        monkeypatch.setattr("backend.explanations.explain_probability", fail)
    response = real_client.post("/predict?explain=true", json=metrics)
    assert response.status_code == 500
    assert response.json() == {"code":"internal_error","detail":"Internal server error"}
    assert "X-Prediction-Request-ID" not in response.headers
    assert real_client.get("/predictions").json()["items"] == []
    assert real_client.post("/predict", json=metrics).status_code == 200


def test_dashboard_client_real_explanation(real_client, metrics):
    calls = []
    def transport(method,url,*,params,json,timeout,allow_redirects):
        calls.append(params)
        return real_client.request(method,urlsplit(url).path,params=params,json=json)
    result = APIClient(transport=transport).predict(metrics, explain=True)
    assert calls == [{"explain":"true"}]
    assert result.result.explanation is not None
    assert len(result.request_id) == 32


@pytest.mark.parametrize("kind", ["missing", "duplicate", "nonfinite", "wrong_sum"])
def test_dashboard_rejects_unconfirmed_or_invalid_explanations(real_client, metrics, kind):
    response = real_client.post("/predict?explain=true", json=metrics)
    body = response.json()
    if kind == "missing":
        body.pop("explanation")
    elif kind == "duplicate":
        body["explanation"]["contributions"].append(body["explanation"]["contributions"][0])
    elif kind == "nonfinite":
        body["explanation"]["contributions"][0]["shap_value"] = float("nan")
    else:
        body["explanation"]["contributions"][0]["shap_value"] += 1
    from types import SimpleNamespace
    calls = []
    def transport(*args, **kwargs):
        calls.append(args)
        return SimpleNamespace(status_code=200, headers=response.headers, json=lambda: body)
    with pytest.raises(APIError) as caught:
        APIClient(transport=transport).predict(metrics, explain=True)
    assert caught.value.outcome_unknown
    assert len(calls) == 1
