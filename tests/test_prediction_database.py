"""Prediction history integration tests, using disposable SQLite files."""
from datetime import datetime, timezone
import hashlib

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import event, inspect, select
from sqlalchemy.engine import URL

from backend.api import create_app
from backend.database import Database, Prediction, PredictionEvent
from backend.prediction_service import PredictionService
from src.models import SERVING_PATH


def history(client, **params):
    response = client.get("/predictions", params=params)
    assert response.status_code == 200, response.text
    return response.json()


def test_database_initialized_at_startup_and_disposed(prediction_service, tmp_path):
    path = tmp_path / "fresh.sqlite3"
    app = create_app(service_factory=lambda: prediction_service,
                     database_url=URL.create("sqlite", database=str(path)))
    assert not path.exists()
    assert not hasattr(app.state, "database")
    with TestClient(app) as client:
        assert path.is_file()
        assert "prediction_events" in inspect(app.state.database.engine).get_table_names()
        assert history(client) == {"items": [], "next_before_id": None}
    assert not hasattr(app.state, "database")
    assert not hasattr(app.state, "prediction_repository")
    assert not hasattr(app.state, "prediction_service")


def test_single_prediction_saved_with_normalized_timestamp_and_header(client, metrics):
    metrics = dict(metrics, timestamp="2025-07-01T16:00:00+05:30", User_ID=" user_1 ")
    response = client.post("/predict", json=metrics)
    assert response.status_code == 200, response.text
    request_id = response.headers["X-Prediction-Request-ID"]
    stored, = history(client, request_id=request_id)["items"]
    assert stored["request_id"] == request_id
    assert stored["request_index"] == 0
    assert stored["reading_timestamp"] == "2025-07-01T10:30:00Z"
    assert datetime.fromisoformat(stored["recorded_at"]).tzinfo == timezone.utc
    assert stored["user_id"] == "user_1"
    assert stored["workload_type"] == metrics["Workload_Type"]
    for key, source in [("cpu_usage", "CPU_Usage"), ("memory_usage", "Memory_Usage"),
                        ("disk_io", "Disk_IO"), ("network_io", "Network_IO")]:
        assert stored[key] == metrics[source]
    for key in ["prediction", "anomaly_probability", "confidence", "decision_threshold"]:
        assert stored[key] == response.json()[key]
    assert stored["model_name"] == "Random Forest"
    # A deterministic test double must not claim the real artifact's fingerprint.
    assert stored["bundle_sha256"] is None
    assert client.get(f'/predictions/{stored["id"]}').json() == stored


def test_batch_persistence_uses_original_request_order(client, metrics):
    earlier = dict(metrics, timestamp="2026-04-27T10:25:00", CPU_Usage=25.0)
    response = client.post("/predict/batch", json={"metrics": [metrics, earlier]})
    assert response.status_code == 200, response.text
    rows = history(client, request_id=response.headers["X-Prediction-Request-ID"])["items"]
    assert len(rows) == 2
    rows.sort(key=lambda row: row["request_index"])
    assert [row["cpu_usage"] for row in rows] == [85.5, 25.0]
    assert [row["prediction"] for row in rows] == [1, 0]
    for row, result in zip(rows, response.json()["results"]):
        assert row["request_index"] == result["index"]
        for field in ("prediction", "anomaly_probability", "confidence", "decision_threshold"):
            assert row[field] == result[field]
    assert rows[0]["recorded_at"] == rows[1]["recorded_at"]


def test_history_survives_restart_and_apps_are_isolated(prediction_service, tmp_path, metrics):
    def app(path):
        return create_app(service_factory=lambda: prediction_service,
                          database_url=URL.create("sqlite", database=str(path)))
    first_path = tmp_path / "first.sqlite3"
    with TestClient(app(first_path)) as first:
        assert first.post("/predict", json=metrics).status_code == 200
        original = history(first)
    with TestClient(app(first_path)) as restarted:
        assert history(restarted) == original
        with TestClient(app(tmp_path / "other.sqlite3")) as other:
            assert history(other)["items"] == []
            assert history(restarted) == original


def test_keyset_pagination_and_filters(client, metrics):
    for i in range(5):
        reading = dict(metrics, User_ID="user_1" if i % 2 == 0 else "user_2",
                       CPU_Usage=85.5 if i % 2 == 0 else 10)
        assert client.post("/predict", json=reading).status_code == 200
    first = history(client, limit=2)
    second = history(client, limit=2, before_id=first["next_before_id"])
    third = history(client, limit=2, before_id=second["next_before_id"])
    ids = [row["id"] for page in (first, second, third) for row in page["items"]]
    assert ids == sorted(set(ids), reverse=True) and len(ids) == 5
    assert third["next_before_id"] is None
    # New rows do not shift the existing cursor into a previously returned page.
    assert client.post("/predict", json=metrics).status_code == 200
    assert history(client, limit=2, before_id=first["next_before_id"]) == second
    filtered = history(client, user_id="user_2", prediction=0, limit=1)
    assert len(filtered["items"]) == 1 and filtered["next_before_id"] is not None
    tail = history(client, user_id="user_2", prediction=0, limit=1,
                   before_id=filtered["next_before_id"])
    assert tail["next_before_id"] is None
    assert tail["items"][0]["id"] < filtered["items"][0]["id"]
    assert all(row["user_id"] == "user_2" and row["prediction"] == 0
               for page in (filtered, tail) for row in page["items"])
    assert history(client, user_id="missing")["items"] == []


@pytest.mark.parametrize("params", [{"limit": 0}, {"limit": 101}, {"before_id": 0},
                                     {"before_id": 2**63}, {"prediction": 2},
                                     {"user_id": ""}, {"user_id": "ab\x00cd"}, {"request_id": "invalid"}])
def test_invalid_history_filters(client, params):
    response = client.get("/predictions", params=params)
    assert response.status_code == 422
    assert response.json()["code"] == "validation_error"


def test_unknown_and_invalid_prediction_id(client):
    response = client.get("/predictions/999")
    assert response.status_code == 404
    assert response.json() == {"code": "not_found", "detail": "Prediction not found"}
    for path in ("0", "invalid", str(2**63)):
        assert client.get(f"/predictions/{path}").status_code == 422


def test_invalid_requests_and_inference_failure_do_not_write(client, metrics, fake_model, monkeypatch):
    assert client.post("/predict", json=dict(metrics, CPU_Usage=-1)).status_code == 422
    assert client.post("/predict/batch", json={"metrics": [metrics, metrics]}).status_code == 422
    def fail(_frame):
        raise RuntimeError("failed inference")
    monkeypatch.setattr(fake_model, "predict_proba", fail)
    assert client.post("/predict", json=metrics).status_code == 500
    assert history(client)["items"] == []


@pytest.mark.parametrize("endpoint", ["/predict", "/predict/batch"])
def test_write_failure_rolls_back_after_flush_and_is_sanitized(client, metrics, endpoint):
    sessions = client.app.state.database.sessions
    flushed = []
    def fail_after_flush(session):
        session.flush()  # Real INSERT statements must be rolled back.
        flushed.extend(session.scalars(select(PredictionEvent)).all())
        raise RuntimeError("private database failure")
    event.listen(sessions, "before_commit", fail_after_flush)
    payload = metrics if endpoint == "/predict" else {"metrics": [metrics, dict(metrics, User_ID="user_2")]}
    try:
        response = client.post(endpoint, json=payload)
        assert response.status_code == 500
        assert response.json() == {"code": "internal_error", "detail": "Internal server error"}
        assert "X-Prediction-Request-ID" not in response.headers
        assert len(flushed) == (1 if endpoint == "/predict" else 2)
        assert history(client)["items"] == []
    finally:
        event.remove(sessions, "before_commit", fail_after_flush)
    assert client.post(endpoint, json=payload).status_code == 200
    assert len(history(client)["items"]) == len(flushed)


def test_bad_batch_result_order_is_not_persisted(client, prediction_service, metrics, monkeypatch):
    real_predict = prediction_service.predict_batch
    def reverse(readings):
        result = real_predict(readings)
        result["results"].reverse()
        return result
    monkeypatch.setattr(prediction_service, "predict_batch", reverse)
    assert client.post("/predict/batch", json={"metrics": [metrics, dict(metrics, User_ID="user_2")]}).status_code == 500
    assert history(client)["items"] == []


def test_legacy_table_and_rows_remain_untouched(prediction_service, tmp_path, metrics):
    url = URL.create("sqlite", database=str(tmp_path / "legacy.sqlite3"))
    db = Database(url)
    try:
        Prediction.__table__.create(db.engine)
        with db.sessions.begin() as session:
            session.add(Prediction(timestamp=datetime(2025, 1, 1), user_id="legacy", prediction=0))
        with TestClient(create_app(service_factory=lambda: prediction_service, database_url=url)) as client:
            assert history(client)["items"] == []
            assert client.post("/predict", json=metrics).status_code == 200
            assert len(history(client)["items"]) == 1
        with db.sessions() as session:
            legacy, = session.scalars(select(Prediction)).all()
            assert legacy.user_id == "legacy" and legacy.prediction == 0
    finally:
        db.close()


def test_database_startup_failure_does_not_leave_partial_state(prediction_service, tmp_path):
    app = create_app(service_factory=lambda: prediction_service,
                     database_url=URL.create("sqlite", database=str(tmp_path / "missing" / "db.sqlite3")))
    from sqlalchemy.exc import OperationalError
    with pytest.raises(OperationalError):
        with TestClient(app):
            pytest.fail("Database initialization must fail before serving requests")
    for attr in ("database", "prediction_repository", "prediction_service"):
        assert not hasattr(app.state, attr)


def test_real_model_fingerprint_is_persisted(tmp_path, metrics):
    url = URL.create("sqlite", database=str(tmp_path / "real.sqlite3"))
    with TestClient(create_app(database_url=url)) as client:
        response = client.post("/predict", json=metrics)
        assert response.status_code == 200, response.text
        row, = history(client, request_id=response.headers["X-Prediction-Request-ID"])["items"]
        assert row["bundle_sha256"] == hashlib.sha256(SERVING_PATH.read_bytes()).hexdigest()
        assert row["anomaly_probability"] == response.json()["anomaly_probability"]


def test_history_openapi_and_cors_header(client, metrics):
    spec = client.get("/openapi.json").json()
    assert "/predictions" in spec["paths"]
    assert "/predictions/{prediction_id}" in spec["paths"]
    assert "X-Prediction-Request-ID" in spec["paths"]["/predict"]["post"]["responses"]["200"]["headers"]
    response = client.post("/predict", json=metrics, headers={"Origin": "http://localhost:8501"})
    assert response.status_code == 200
    assert "X-Prediction-Request-ID" in response.headers["access-control-expose-headers"]


def test_in_memory_database_rejected_for_persistent_history():
    with pytest.raises(ValueError, match="persistent SQLite file"):
        Database("sqlite:///:memory:")


def test_concurrent_requests_commit_independently(client, metrics):
    from concurrent.futures import ThreadPoolExecutor

    def predict(i):
        return client.post("/predict", json=dict(metrics, User_ID=f"concurrent_{i}"))

    with ThreadPoolExecutor(max_workers=4) as workers:
        responses = list(workers.map(predict, range(8)))
    assert all(response.status_code == 200 for response in responses)
    request_ids = {response.headers["X-Prediction-Request-ID"] for response in responses}
    assert len(request_ids) == 8
    rows = history(client)["items"]
    assert {row["request_id"] for row in rows} == request_ids
    assert {row["user_id"] for row in rows} == {f"concurrent_{i}" for i in range(8)}
