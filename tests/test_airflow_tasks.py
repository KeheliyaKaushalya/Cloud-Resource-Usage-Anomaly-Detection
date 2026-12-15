"""Task contracts without the optional Airflow runtime."""
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
import shutil

import pytest
import requests
from fastapi.testclient import TestClient

from backend.api import create_app
from pipelines import airflow_tasks as tasks, model_training
from src.build_serving_bundle import TrainingConfig
from src.models import SERVING_PATH
from src.paths import DATA_DIR


@pytest.fixture(scope="module")
def candidate(tmp_path_factory):
    root = tmp_path_factory.mktemp("airflow-training")
    before = sha256(SERVING_PATH.read_bytes()).hexdigest()
    path = model_training.run_training(DATA_DIR / "cloud_dataset.csv", root,
        TrainingConfig(rf_estimators=5, xgb_estimators=5, if_estimators=5))
    assert sha256(SERVING_PATH.read_bytes()).hexdigest() == before
    return path


def test_training_delegates_to_validated_pipeline(monkeypatch, tmp_path):
    source = tmp_path / "input.csv"
    result = tmp_path / "candidate"
    def train(**kwargs):
        assert kwargs == {"data_path": source, "output_dir": tmp_path}
        return result
    monkeypatch.setattr(model_training, "run_training", train)
    assert tasks.train_candidate(data_path=source, output_dir=tmp_path) == result


def test_real_candidate_verifies(candidate):
    assert tasks.verify_candidate(str(candidate), root=candidate.parent) == candidate
    manifest = json.loads((candidate / "manifest.json").read_text())
    assert manifest["test_scored"] is False and manifest["promoted"] is False


@pytest.mark.parametrize("value", [None, "", "relative/path"])
def test_invalid_candidate_path(value, tmp_path):
    with pytest.raises(ValueError):
        tasks.verify_candidate(value, root=tmp_path)


def test_candidate_outside_training_root(candidate, tmp_path):
    with pytest.raises(ValueError, match="direct child"):
        tasks.verify_candidate(str(candidate), root=tmp_path)


def test_modified_candidate_rejected(candidate, tmp_path):
    path = tmp_path / candidate.name
    shutil.copytree(candidate, path)
    with (path / "validation_metrics.csv").open("ab") as file:
        file.write(b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        tasks.verify_candidate(path, root=tmp_path)


def test_tracking_disabled_never_contacts_mlflow(candidate, monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setattr(tasks.experiment_tracking, "track_completed_run", lambda _: pytest.fail("unexpected upload"))
    assert tasks.track_candidate(candidate, root=candidate.parent) is None


def test_tracking_enabled_imports_only_verified_candidate(candidate, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://tracker:5000")
    def track(path):
        assert path == candidate
        return "run-123"
    monkeypatch.setattr(tasks.experiment_tracking, "track_completed_run", track)
    assert tasks.track_candidate(candidate, root=candidate.parent) == "run-123"


def test_tracking_failure_keeps_candidate(candidate, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://tracker:5000")
    def fail(_):
        raise OSError("tracker unavailable")
    monkeypatch.setattr(tasks.experiment_tracking, "track_completed_run", fail)
    with pytest.raises(OSError, match="unavailable"):
        tasks.track_candidate(candidate, root=candidate.parent)
    assert tasks.verify_candidate(candidate, root=candidate.parent) == candidate


@pytest.mark.parametrize("status,payload", [(503, {}), (302, {}), (200, {}), (200, {"bundle_sha256": "invalid"})])
def test_bad_serving_fingerprint_rejected(status, payload, monkeypatch):
    def get(url, **kwargs):
        assert url.endswith("/model/info")
        assert kwargs == {"timeout": (3, 10), "allow_redirects": False}
        return SimpleNamespace(status_code=status, json=lambda: payload)
    monkeypatch.setattr(requests, "get", get)
    with pytest.raises(RuntimeError):
        tasks.serving_fingerprint()


def test_drift_real_empty_database(monkeypatch, tmp_path):
    with TestClient(create_app()) as client:
        monkeypatch.setattr(requests, "get", lambda *_args, **_kwargs: client.get("/model/info"))
        result = tasks.monitor_drift(output_dir=tmp_path)
    assert result["status"] == "insufficient_data" and result["current_rows"] == 0
    report = json.loads(Path(result["report"]).read_text())
    assert report["bundle_sha256"] == sha256(SERVING_PATH.read_bytes()).hexdigest()


@pytest.mark.parametrize("before,monitor,after", [("a", "b", "a"), ("a", "a", "b")])
def test_drift_model_mismatch_never_publishes(before, monitor, after, monkeypatch, tmp_path):
    fingerprints = iter([before, after])
    monkeypatch.setattr(tasks, "serving_fingerprint", lambda: next(fingerprints))
    monkeypatch.setattr(tasks.drift_monitor, "monitor", lambda: {"bundle_sha256": monitor})
    with pytest.raises(RuntimeError, match="Serving model"):
        tasks.monitor_drift(output_dir=tmp_path)
    assert not list(tmp_path.iterdir())


def test_cli_training_prints_path_only(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(tasks, "train_candidate", lambda: tmp_path)
    tasks.main(["train"])
    assert capsys.readouterr().out.strip() == str(tmp_path)
