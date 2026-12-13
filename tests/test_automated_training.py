"""Candidate training is reproducible, isolated and validation-only."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from pipelines.data_ingestion import ingest_training_data
from pipelines import model_training
from src import training_preprocessing
from src.build_serving_bundle import TrainingConfig, save_bundle
from src.models import SERVING_PATH, load_serving_bundle
from src.paths import DATA_DIR, PROJECT_ROOT

DATA = DATA_DIR / "cloud_dataset.csv"
SMALL = TrainingConfig(rf_estimators=5, xgb_estimators=5, if_estimators=5)


def test_fingerprint_normalizes_line_endings(tmp_path):
    original = DATA.read_bytes().replace(b"\r\n", b"\n")
    copy = tmp_path / "crlf.csv"
    copy.write_bytes(original.replace(b"\n", b"\r\n"))
    left, right = ingest_training_data(DATA), ingest_training_data(copy)
    assert left.sha256 == right.sha256 == hashlib.sha256(original).hexdigest()
    pd.testing.assert_frame_equal(left.frame, right.frame)
    assert left.quality == right.quality
    assert left.quality["negative_numeric"]["CPU_Usage"] > 0


@pytest.mark.parametrize("change, message", [
    (lambda df: df.drop(columns="CPU_Usage"), "Missing columns"),
    (lambda df: df.assign(Anomaly_Label=2), "only 0 and 1"),
    (lambda df: df.assign(Anomaly_Label=0), "train requires both classes"),
    (lambda df: df.assign(CPU_Usage="invalid"), "Unable to parse"),
    (lambda df: df.assign(CPU_Usage=np.nan), "entirely missing"),
])
def test_invalid_data_rejected_before_training(tmp_path, change, message):
    path = tmp_path / "invalid.csv"
    change(pd.read_csv(DATA)).to_csv(path, index=False)
    with pytest.raises(ValueError, match=message):
        ingest_training_data(path)


def test_invalid_validation_population_rejected(tmp_path):
    frame = pd.read_csv(DATA)
    frame.loc[frame.Timestamp >= "2025-07-01 16:48:00", "Anomaly_Label"] = 0
    path = tmp_path / "single-class-validation.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="validation requires both classes"):
        ingest_training_data(path)


@pytest.mark.parametrize("params", [{"rf_estimators": 0}, {"random_state": -1},
    {"xgb_learning_rate": float("nan")}, {"if_contamination": 0.7}])
def test_invalid_config(params):
    with pytest.raises(ValueError):
        TrainingConfig(**params)


def test_candidate_training_integrity(tmp_path, monkeypatch):
    old_hash = hashlib.sha256(SERVING_PATH.read_bytes()).hexdigest()
    report_path = PROJECT_ROOT / "reports" / "test_report.json"
    old_report = report_path.read_bytes()
    seen = []
    original = training_preprocessing.engineer_partition

    def observe(frame, medians):
        seen.append(len(frame))
        assert frame.Timestamp.max() < pd.Timestamp("2025-07-01T20:24:00")
        return original(frame, medians)

    monkeypatch.setattr(training_preprocessing, "engineer_partition", observe)
    run = model_training.run_training(DATA, tmp_path, SMALL)
    assert seen == [10080, 2160]
    assert run.parent == tmp_path.resolve()
    assert {p.name for p in run.iterdir()} == {"serving_bundle.pkl", "manifest.json", "validation_metrics.csv", "validation_report.json"}
    manifest = json.loads((run / "manifest.json").read_text())
    report = json.loads((run / "validation_report.json").read_text())
    bundle = load_serving_bundle(run / "serving_bundle.pkl")
    assert manifest["test_scored"] is False and manifest["promoted"] is False
    assert manifest["scored_partition"] == report["partition"] == "validation"
    assert manifest["training_config"]["rf_estimators"] == bundle["models"]["Random Forest"].n_estimators == 5
    assert bundle["models"]["XGBoost"].n_estimators == 5
    assert bundle["models"]["Isolation Forest"].n_estimators == 5
    assert manifest["dataset_sha256"] == report["dataset_sha256"] == bundle["dataset_sha256"]
    for name, digest in manifest["files"].items():
        assert hashlib.sha256((run / name).read_bytes()).hexdigest() == digest
    assert report["bundle_sha256"] == manifest["files"]["serving_bundle.pkl"]
    assert hashlib.sha256(SERVING_PATH.read_bytes()).hexdigest() == old_hash
    assert report_path.read_bytes() == old_report


def test_failure_leaves_no_candidate(tmp_path, monkeypatch):
    def fail(*args):
        raise RuntimeError("simulated fit failure")
    monkeypatch.setattr(model_training, "train_bundle", fail)
    with pytest.raises(RuntimeError, match="simulated fit failure"):
        model_training.run_training(DATA, tmp_path, SMALL)
    assert list(tmp_path.iterdir()) == []


def test_invalid_bundle_does_not_overwrite_existing_file(tmp_path):
    path = tmp_path / "model.pkl"
    path.write_bytes(b"previous artifact")
    with pytest.raises(ValueError, match="Invalid serving bundle"):
        save_bundle({}, path)
    assert path.read_bytes() == b"previous artifact"
    assert list(tmp_path.iterdir()) == [path]


def test_cli_reports_failure(tmp_path, caplog):
    assert model_training.main(["--data", str(tmp_path / "missing.csv"), "--output-dir", str(tmp_path)]) == 1
    assert "Training failed" in caplog.text
    assert not list(tmp_path.iterdir())
