"""Tracking imports completed artifacts, never trains or promotes a model."""
import hashlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

from pipelines import experiment_tracking as tracking, hyperparameter_search as tuning, model_training as training
from src.paths import DATA_DIR, PROJECT_ROOT
from src.models import SERVING_PATH


class RecordingClient:
    """Record the MLflow client contract without optional network dependencies."""
    def __init__(self):
        self.experiments = {}
        self.runs = {}
        self.fail_file = None

    def get_experiment_by_name(self, name):
        return self.experiments.get(name)

    def create_experiment(self, name):
        self.experiments[name] = SimpleNamespace(experiment_id="1", lifecycle_stage="active")
        return "1"

    def create_run(self, experiment_id, *, run_name, tags):
        rid = str(len(self.runs) + 1)
        self.runs[rid] = dict(experiment=experiment_id, name=run_name, tags=dict(tags),
                              params={}, metrics={}, files={}, status="RUNNING")
        return SimpleNamespace(info=SimpleNamespace(run_id=rid))

    def log_param(self, run_id, key, value, *, synchronous):
        assert synchronous is True
        self.runs[run_id]["params"][key] = value

    def log_metric(self, run_id, key, value, *, step, synchronous):
        assert synchronous is True
        self.runs[run_id]["metrics"].setdefault(key, {})[step] = value

    def log_artifact(self, run_id, local_path):
        path = Path(local_path)
        if path.name == self.fail_file:
            raise OSError("simulated artifact upload failure")
        self.runs[run_id]["files"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()

    def set_terminated(self, run_id, *, status):
        self.runs[run_id]["status"] = status

    def set_tag(self, run_id, key, value):
        self.runs[run_id]["tags"][key] = value


@pytest.fixture(scope="module")
def completed_search(tmp_path_factory):
    out = tmp_path_factory.mktemp("tracking-search")
    grid = {"Random Forest": [dict(rf_estimators=5, rf_max_depth=3), dict(rf_estimators=7, rf_max_depth=3)],
            "XGBoost": [dict(xgb_estimators=5, xgb_max_depth=3)],
            "Isolation Forest": [dict(if_estimators=5)]}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(tuning, "GRID", grid)
        return tuning.run_search(DATA_DIR / "cloud_dataset.csv", out)


@pytest.fixture
def candidate(completed_search):
    report = json.loads((completed_search / "search_report.json").read_text())
    return completed_search / report["candidate_path"]


def test_candidate_import_exact_metrics_and_artifacts(candidate):
    client = RecordingClient()
    rid = tracking.track_completed_run(candidate, client=client, experiment_name="demo")
    run = client.runs[rid]
    report = json.loads((candidate / "validation_report.json").read_text())
    manifest = json.loads((candidate / "manifest.json").read_text())
    assert run["status"] == "FINISHED"
    assert run["tags"]["test_scored"] == "false" and run["tags"]["promoted"] == "false"
    assert run["tags"]["bundle_sha256"] == manifest["files"]["serving_bundle.pkl"]
    assert run["tags"]["dataset_sha256"] == manifest["dataset_sha256"]
    assert run["params"]["rf_estimators"] == manifest["training_config"]["rf_estimators"]
    for name, model in report["models"].items():
        prefix = f"validation.{tracking.MODEL_KEYS[name]}."
        for key, metric in model["metrics"].items():
            assert run["metrics"][prefix + key][0] == metric
        assert run["metrics"][prefix + "threshold"][0] == model["threshold"]
    assert set(run["files"]) == {"manifest.json", *tracking.TRAINING_FILES}
    assert all(run["files"][k] == v for k, v in manifest["files"].items())


def test_search_import_hierarchy_and_fold_steps(completed_search):
    client = RecordingClient()
    rid = tracking.track_completed_run(completed_search, client=client)
    report = json.loads((completed_search / "search_report.json").read_text())
    parent = client.runs[rid]
    assert parent["tags"]["run_kind"] == "hyperparameter_search"
    assert len(client.runs) == len(report["trials"]) + 2
    assert set(parent["files"]) == {"search_report.json", "search_trials.csv"}
    for trial in report["trials"]:
        name = tracking.MODEL_KEYS[trial["model"]]
        child = next(r for r in client.runs.values() if r["name"] == f"{name}-trial-{trial['candidate']}")
        assert child["tags"]["mlflow.parentRunId"] == rid
        assert child["tags"]["selected"] == str(trial["selected"]).lower()
        assert child["metrics"]["search.mean_average_precision"][0] == trial["mean_average_precision"]
        assert child["metrics"]["fold.average_precision"] == {i: f["average_precision"] for i, f in enumerate(trial["folds"], 1)}
        if trial["selected"]:
            assert parent["metrics"][f"search.{name}.best_mean_average_precision"][0] == trial["mean_average_precision"]
    saved = client.runs[parent["tags"]["candidate_mlflow_run_id"]]
    assert saved["tags"]["mlflow.parentRunId"] == rid
    assert saved["tags"]["run_kind"] == "candidate_training"
    assert all(r["status"] == "FINISHED" for r in client.runs.values())


def test_import_does_not_modify_artifacts(completed_search):
    paths = [p for p in completed_search.rglob("*") if p.is_file()] + [SERVING_PATH, PROJECT_ROOT / "reports/test_report.json", PROJECT_ROOT / "reports/test_metrics.csv"]
    before = {p: hashlib.sha256(p.read_bytes()).digest() for p in paths}
    tracking.track_completed_run(completed_search, client=RecordingClient())
    assert before == {p: hashlib.sha256(p.read_bytes()).digest() for p in paths}


@pytest.mark.parametrize("filename", tracking.TRAINING_FILES)
def test_candidate_tampered_artifact_rejected(candidate, tmp_path, filename):
    copy = tmp_path / candidate.name
    shutil.copytree(candidate, copy)
    with (copy / filename).open("ab") as f:
        f.write(b"tampered")
    client = RecordingClient()
    with pytest.raises(ValueError, match="checksum mismatch"):
        tracking.track_completed_run(copy, client=client)
    assert not client.runs


def test_search_tampered_trials_rejected(completed_search, tmp_path):
    copy = tmp_path / completed_search.name
    shutil.copytree(completed_search, copy)
    (copy / "search_trials.csv").write_text("tampered")
    client = RecordingClient()
    with pytest.raises(ValueError, match="checksum mismatch"):
        tracking.track_completed_run(copy, client=client)
    assert not client.runs


@pytest.mark.parametrize("relative", ["../outside", "candidate/..", "candidate/subdir/child"])
def test_invalid_search_candidate_path(completed_search, tmp_path, relative):
    copy = tmp_path / completed_search.name
    shutil.copytree(completed_search, copy)
    report_path = copy / "search_report.json"
    report = json.loads(report_path.read_text())
    report["candidate_path"] = relative
    report_path.write_text(json.dumps(report))
    client = RecordingClient()
    with pytest.raises(ValueError, match="candidate path"):
        tracking.track_completed_run(copy, client=client)
    assert not client.runs


@pytest.mark.parametrize("key,value", [("test_scored", True), ("promoted", True), ("scored_partition", "test"), ("status", "failed")])
def test_reject_non_candidate_manifest(candidate, tmp_path, key, value):
    copy = tmp_path / candidate.name
    shutil.copytree(candidate, copy)
    manifest_path = copy / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest[key] = value
    manifest_path.write_text(json.dumps(manifest))
    client = RecordingClient()
    with pytest.raises(ValueError, match="Only completed"):
        tracking.track_completed_run(copy, client=client)
    assert not client.runs


def test_failed_artifact_upload_marks_parent_and_candidate_failed(completed_search):
    client = RecordingClient()
    client.fail_file = "serving_bundle.pkl"
    with pytest.raises(OSError, match="simulated"):
        tracking.track_completed_run(completed_search, client=client)
    assert client.runs["1"]["status"] == "FAILED"
    assert next(r for r in client.runs.values() if r["tags"]["run_kind"] == "candidate_training")["status"] == "FAILED"
    assert all(r["status"] == "FINISHED" for r in client.runs.values() if r["tags"]["run_kind"] == "search_trial")
    assert (completed_search / "search_report.json").is_file()


def test_repeat_import_is_explicitly_distinct(candidate):
    client = RecordingClient()
    first = tracking.track_completed_run(candidate, client=client)
    second = tracking.track_completed_run(candidate, client=client)
    assert first != second
    assert client.runs[first]["tags"]["local_run_id"] == client.runs[second]["tags"]["local_run_id"]
    assert len(client.experiments) == 1


def test_experiment_env_override(candidate, monkeypatch):
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "my-experiment")
    client = RecordingClient()
    tracking.track_completed_run(candidate, client=client)
    assert "my-experiment" in client.experiments


@pytest.mark.parametrize("module,method", [(training, "run_training"), (tuning, "run_search")])
def test_pipeline_tracking_opt_in_only(module, method, candidate, monkeypatch):
    monkeypatch.setattr(module, method, lambda *a, **k: candidate)
    seen = []
    monkeypatch.setattr(tracking, "track_or_report", seen.append)
    assert module.main([]) == 0 and seen == []
    assert module.main(["--track-mlflow"]) == 0 and seen == [candidate]


@pytest.mark.parametrize("module,method", [(training, "run_training"), (tuning, "run_search")])
def test_tracking_failure_returns_nonzero_and_preserves_local_path(module, method, candidate, monkeypatch, capsys, caplog):
    monkeypatch.setattr(module, method, lambda *a, **k: candidate)
    def fail(*a, **k):
        raise OSError("tracking unavailable")
    monkeypatch.setattr(tracking, "track_completed_run", fail)
    assert module.main(["--track-mlflow"]) == 1
    assert str(candidate) in capsys.readouterr().out
    assert "Local run preserved" in caplog.text
    assert (candidate / "manifest.json").is_file()


def test_import_cli(candidate, monkeypatch, capsys):
    monkeypatch.setattr(tracking, "_client", RecordingClient)
    assert tracking.main([str(candidate)]) == 0
    assert "MLflow run ID: 1" in capsys.readouterr().out


def test_real_mlflow_sqlite_import(completed_search, tmp_path):
    """Run in optional integration CI with the real package, not the fake."""
    mlflow = pytest.importorskip("mlflow", reason="optional MLflow dependency not installed")
    client = mlflow.MlflowClient(tracking_uri=f"sqlite:///{(tmp_path / 'tracking.db').as_posix()}")
    artifact_root = tmp_path / "artifacts"
    artifact_root.mkdir()
    experiment_id = client.create_experiment("integration", artifact_location=artifact_root.as_uri())
    rid = tracking.track_completed_run(completed_search, client=client, experiment_name="integration")
    parent = client.get_run(rid)
    assert parent.info.status == "FINISHED"
    assert parent.data.tags["test_scored"] == "false"
    children = client.search_runs([experiment_id], filter_string=f"tags.`mlflow.parentRunId` = '{rid}'")
    report = json.loads((completed_search / "search_report.json").read_text())
    assert len(children) == len(report["trials"]) + 1
    assert all(r.info.status == "FINISHED" for r in children)
    trial = next(r for r in children if r.data.tags["run_kind"] == "search_trial")
    assert [m.step for m in sorted(client.get_metric_history(trial.info.run_id, "fold.average_precision"), key=lambda m: m.step)] == [1, 2]
    saved = client.get_run(parent.data.tags["candidate_mlflow_run_id"])
    assert saved.data.tags["mlflow.parentRunId"] == rid
    files = {f.path for f in client.list_artifacts(saved.info.run_id)}
    assert files == {"manifest.json", *tracking.TRAINING_FILES}
    local = Path(client.download_artifacts(saved.info.run_id, "serving_bundle.pkl"))
    assert hashlib.sha256(local.read_bytes()).hexdigest() == saved.data.tags["bundle_sha256"]
