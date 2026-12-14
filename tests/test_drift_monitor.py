"""Drift statistics and bounded, model-specific read-only monitoring."""
from datetime import datetime, timedelta, timezone
import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import update

from backend.api import create_app
from backend.database import Database, PredictionEvent
from backend.prediction_repository import PredictionRepository
from pipelines.drift_monitor import monitor, sample_predictions, write_report
from src.drift import (MODEL, build_report, categorical_drift, load_reference,
                       numeric_drift, psi, severity)
from src.models import SERVING_PATH
from src.model_registry import digest
from src.paths import DATA_DIR
from src.thresholds import threshold_predictions


@pytest.fixture(scope="module")
def reference(api_bundle):
    return load_reference(api_bundle, DATA_DIR / "cloud_dataset.csv")


def test_identical_numeric_distribution():
    x = np.arange(100)
    result = numeric_drift(x, x)
    assert result["psi"] == 0 and result["ks_statistic"] == 0
    assert result["severity"] == "low"
    assert sum(result["current_counts"]) == len(x)


def test_shift_detected_and_outliers_counted():
    result = numeric_drift(np.arange(100), np.arange(100) + 200)
    assert result["severity"] == "high"
    assert result["ks_statistic"] == 1 and result["outside_reference_fraction"] == 1
    assert sum(result["current_counts"]) == 100


@pytest.mark.parametrize("shift", [-1, 0, 1])
def test_constant_reference(shift):
    result = numeric_drift(np.ones(100), np.ones(100) + shift)
    assert result["severity"] == ("low" if shift == 0 else "high")
    assert result["bins"]["kind"] == "constant"
    assert result["outside_reference_fraction"] == abs(shift)


def test_tied_quantiles():
    result = numeric_drift([0] * 99 + [1], [0] * 99 + [1])
    assert result["psi"] == 0
    assert sum(result["reference_counts"]) == 100
    assert numeric_drift([0] * 99 + [1], [1] * 100)["severity"] == "high"


@pytest.mark.parametrize("bad", [[np.nan], [np.inf], [], [[1, 2]]])
def test_bad_numeric(bad):
    with pytest.raises(ValueError):
        numeric_drift([1, 2], bad)


def test_psi_boundaries():
    assert [severity(x) for x in [0, .099, .1, .249, .25]] == ["low", "low", "moderate", "moderate", "high"]
    assert psi([1, 0], [0, 1]) > .25
    with pytest.raises(ValueError):
        psi([0, 0], [1, 2])


def test_categorical_unknown_and_no_identifiers():
    result = categorical_drift(["secret-a"] * 100, ["secret-b"] * 100)
    assert result["severity"] == "high"
    assert result["total_variation"] == 1 and result["unseen_category_fraction"] == 1
    assert "secret" not in json.dumps(result)


def test_categorical_same_distribution():
    assert categorical_drift(["a", "b"] * 20, ["b", "a"] * 100)["psi"] == 0
    with pytest.raises(ValueError):
        categorical_drift(["a"], [None])


def test_reference_matches_original_training_partition(reference):
    assert len(reference) == 10080
    assert reference.Timestamp.max().isoformat() == "2025-07-01T16:47:00"
    assert reference.CPU_Usage.min() < 0


def test_changed_dataset_rejected(api_bundle, tmp_path):
    path = tmp_path / "changed.csv"
    path.write_bytes((DATA_DIR / "cloud_dataset.csv").read_bytes() + b"\n")
    with pytest.raises(ValueError, match="fingerprint"):
        load_reference(api_bundle, path)


def test_windows_line_endings(api_bundle, tmp_path):
    path = tmp_path / "windows.csv"
    path.write_bytes((DATA_DIR / "cloud_dataset.csv").read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    assert len(load_reference(api_bundle, path)) == 10080


def test_insufficient_has_no_drift_verdict(api_bundle, reference):
    report = build_report(api_bundle, reference, pd.DataFrame())
    assert report["status"] == "insufficient_data"
    assert report["features"] == {} and report["prediction_distribution"] is None


def test_report_same_inputs_and_score_baseline(api_bundle, reference):
    frame = reference.copy()
    scores = np.resize(api_bundle["validation_results"][MODEL]["proba"], len(frame))
    threshold = api_bundle["threshold_policy"]["models"][MODEL]["threshold"]
    frame["anomaly_probability"] = scores
    frame["decision_threshold"] = threshold
    frame["prediction"] = threshold_predictions(scores, threshold)
    report = build_report(api_bundle, reference, frame)
    assert all(v["psi"] == 0 for v in report["features"].values())
    assert report["score_reference_rows"] == 2160
    assert report["reference_out_of_api_range"]["CPU_Usage"] > 0
    assert report["status"] == "low"
    json.dumps(report, allow_nan=False)
    frame["prediction"] = 1 - frame["prediction"]
    with pytest.raises(ValueError, match="policy"):
        build_report(api_bundle, reference, frame)


def test_sample_bounded_version_time_and_order(tmp_path, metrics, prediction_service):
    database = Database(f"sqlite:///{tmp_path / 'sample.sqlite3'}")
    database.initialize()
    try:
        repo = PredictionRepository(database.sessions)
        reading = {**metrics, "timestamp": datetime(2025, 7, 1)}
        result = prediction_service.predict(reading)
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        for version in ["a", "b", "a", "a", "a"]:
            repo.save_request([reading], [result], model_name=MODEL, bundle_sha256=version)
        with database.sessions.begin() as session:
            session.execute(update(PredictionEvent).where(PredictionEvent.id == 1).values(recorded_at=now-timedelta(days=2)))
            session.execute(update(PredictionEvent).where(PredictionEvent.id == 5).values(recorded_at=now+timedelta(days=2)))
        frame, capped = sample_predictions(database.sessions, "a", start=now-timedelta(days=1), end=now+timedelta(minutes=1), limit=1)
        assert capped and frame.id.tolist() == [4]
        frame, capped = sample_predictions(database.sessions, "a", start=now-timedelta(days=1), end=now+timedelta(minutes=1), limit=10)
        assert not capped and frame.id.tolist() == [4, 3]
    finally:
        database.close()


def test_real_api_persistence_and_report(tmp_path, metrics):
    path = tmp_path / "real.sqlite3"
    url = f"sqlite:///{path}"
    readings = [{**metrics, "CPU_Usage": 99, "Memory_Usage": 99,
                 "User_ID": "novel-user", "timestamp": (datetime(2025, 7, 1)+timedelta(minutes=i)).isoformat()}
                for i in range(120)]
    with TestClient(create_app(database_url=url)) as client:
        response = client.post("/predict/batch", json={"metrics": readings})
        assert response.status_code == 200, response.text
    before = path.read_bytes()
    report = monitor(database_url=url, minimum_rows=100, limit=110)
    assert report["current_rows"] == 110 and report["window"]["capped"]
    assert report["bundle_sha256"] == digest(SERVING_PATH.read_bytes())
    assert report["status"] == "high"
    assert report["window"]["sampled_requests"] == 1
    assert report["features"]["CPU_Usage"]["severity"] == "high"
    assert report["features"]["User_ID"]["unseen_category_fraction"] == 1
    assert path.read_bytes() == before
    saved = write_report(report, tmp_path / "reports")
    assert json.loads(saved.read_text()) == report
    assert write_report(report, saved.parent) != saved


def test_missing_db_not_created(tmp_path):
    path = tmp_path / "missing.sqlite3"
    with pytest.raises(ValueError, match="not found"):
        monitor(database_url=f"sqlite:///{path}")
    assert not path.exists()


@pytest.mark.parametrize("kwargs", [{"hours": 0}, {"hours": float("nan")}, {"limit": 99}, {"limit": 10001}, {"minimum_rows": 1}])
def test_invalid_monitor_options(kwargs):
    with pytest.raises(ValueError):
        monitor(**kwargs)
