"""Model loading failures and real-artifact smoke tests (not accuracy tests)."""
import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.models import load_model
from src.preprocess import preprocess_data


def test_missing_model_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "missing.pkl")


@pytest.mark.parametrize("bundle", [{}, {"Random Forest": {"accuracy": 0.9}}])
def test_missing_random_forest_bundle(tmp_path, bundle):
    path = tmp_path / "invalid.pkl"
    joblib.dump(bundle, path)
    with pytest.raises(ValueError, match="Invalid serving bundle schema"):
        load_model(path)


def test_real_model_prediction_smoke(metrics):
    model = load_model()
    frame = preprocess_data(pd.DataFrame([metrics]))
    prediction = model.predict(frame)
    probabilities = model.predict_proba(frame)
    assert prediction.shape == (1,)
    assert prediction[0] in (0, 1)
    assert probabilities.shape == (1, 2)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    assert probabilities.sum(axis=1) == pytest.approx([1.0])
    assert prediction[0] == model.classes_[np.argmax(probabilities[0])]


def test_real_api_prediction_smoke(metrics):
    from backend.api import app

    with TestClient(app) as client:
        response = client.post("/predict", json=metrics)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["prediction"] in (0, 1)
    assert 0 <= body["anomaly_probability"] <= 1
    assert body["prediction"] == int(body["anomaly_probability"] >= body["decision_threshold"])
    assert body["confidence"] == pytest.approx(body["anomaly_probability"] if body["prediction"] else 1 - body["anomaly_probability"])
