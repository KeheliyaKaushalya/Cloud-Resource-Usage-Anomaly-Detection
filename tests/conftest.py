"""Reusable, independent test inputs and deterministic API model doubles."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.preprocess import FEATURE_ORDER


@pytest.fixture
def metrics():
    return {
        "CPU_Usage": 85.5,
        "Memory_Usage": 70.2,
        "Disk_IO": 150.3,
        "Network_IO": 90.1,
        "Workload_Type": "Web_Service",
        "User_ID": "user_1",
        "timestamp": "2026-04-27T10:30:00",
    }


class DeterministicModel:
    """A test double, not an anomaly detection algorithm."""

    feature_importances_ = np.arange(1, len(FEATURE_ORDER) + 1, dtype=float)
    feature_importances_ /= feature_importances_.sum()
    n_estimators = 10
    classes_ = np.array([0, 1])

    def __init__(self, scaler):
        self.inputs = []
        self.cpu_threshold = (80 - scaler.mean_[0]) / scaler.scale_[0]

    def predict(self, frame):
        assert list(frame.columns) == FEATURE_ORDER
        return (frame["CPU_Usage"].to_numpy() >= self.cpu_threshold).astype(int)

    def predict_proba(self, frame):
        assert list(frame.columns) == FEATURE_ORDER
        self.inputs.append(frame.copy())
        anomaly = np.where(frame["CPU_Usage"].to_numpy() >= self.cpu_threshold, 0.9, 0.2)
        return np.column_stack((1 - anomaly, anomaly))


@pytest.fixture(scope="session")
def api_bundle():
    from src.models import load_serving_bundle

    return load_serving_bundle()


@pytest.fixture
def fake_model(api_bundle):
    return DeterministicModel(api_bundle["preprocessor"]["scaler"])


@pytest.fixture
def prediction_service(api_bundle, fake_model):
    from backend.prediction_service import PredictionService

    service = PredictionService(api_bundle)
    service.model = fake_model
    return service


@pytest.fixture
def client(prediction_service):
    from backend.api import create_app

    with TestClient(create_app(service_factory=lambda: prediction_service)) as test_client:
        yield test_client


@pytest.fixture(autouse=True)
def isolate_prediction_database(monkeypatch, tmp_path):
    """Never let HTTP tests create or modify the user's configured database."""
    from sqlalchemy.engine import URL

    url = URL.create("sqlite", database=str(tmp_path / "test_predictions.sqlite3"))
    monkeypatch.setenv("DATABASE_URL", url.render_as_string(hide_password=False))


@pytest.fixture(autouse=True)
def isolate_serving_registry(monkeypatch):
    """Tests never serve from an operator-configured registry by accident."""
    monkeypatch.delenv("MODEL_REGISTRY_PATH", raising=False)
