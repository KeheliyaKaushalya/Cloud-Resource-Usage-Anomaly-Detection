"""Publish completed candidate/search runs to MLflow without loading model pickles.

Only use trusted local experiment directories. Tracking is opt-in and happens
*after* atomic local publication, so an unavailable tracker cannot erase a run.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import logging
import math
import os
from pathlib import Path

log = logging.getLogger(__name__)
DEFAULT_TRACKING_URI = "http://127.0.0.1:5000"
DEFAULT_EXPERIMENT = "cloud-resource-anomaly-detection"
TRAINING_FILES = ("serving_bundle.pkl", "validation_metrics.csv", "validation_report.json")
MODEL_KEYS = {"Random Forest": "random_forest", "XGBoost": "xgboost", "Isolation Forest": "isolation_forest"}


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _verify(path, digest):
    if path.is_symlink() or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Artifact checksum mismatch: {path.name}")


def _candidate(path):
    manifest = _read(path / "manifest.json")
    if (manifest["schema_version"] != 1 or manifest["status"] != "completed"
            or manifest["role"] != "candidate" or manifest["scored_partition"] != "validation"
            or manifest["test_scored"] is not False or manifest["promoted"] is not False
            or manifest["run_id"] != path.name):
        raise ValueError("Only completed, unpromoted validation candidates can be tracked")
    for name in TRAINING_FILES:
        _verify(path / name, manifest["files"][name])
    report = _read(path / "validation_report.json")
    if (report["partition"] != "validation" or report["dataset_sha256"] != manifest["dataset_sha256"]
            or report["bundle_sha256"] != manifest["files"]["serving_bundle.pkl"]
            or set(report["models"]) != set(MODEL_KEYS)):
        raise ValueError("Candidate report provenance mismatch")
    return manifest, report


def _search(path):
    report = _read(path / "search_report.json")
    if (report["schema_version"] != 1 or report["search_partition"] != "original_training_only"
            or report["test_scored"] is not False or report["promoted"] is not False):
        raise ValueError("Only completed, unpromoted training-only searches can be tracked")
    _verify(path / "search_trials.csv", report["trials_csv_sha256"])
    relative = Path(report["candidate_path"])
    if relative.is_absolute() or len(relative.parts) != 2 or relative.parts[0] != "candidate" or relative.parts[1] == "..":
        raise ValueError("Invalid candidate path")
    candidate = (path / relative).resolve()
    if not candidate.is_relative_to(path):
        raise ValueError("Candidate path escapes search directory")
    _verify(candidate / "manifest.json", report["candidate_manifest_sha256"])
    manifest, validation = _candidate(candidate)
    if (manifest["dataset_sha256"] != report["dataset_sha256"]
            or manifest["training_config"] != report["selected_config"]):
        raise ValueError("Search candidate provenance mismatch")
    trials = report["trials"]
    for name in MODEL_KEYS:
        selected = [t for t in trials if t["model"] == name and t["selected"] is True]
        if len(selected) != 1:
            raise ValueError("Search must have one selected trial per model")
    if any(t["model"] not in MODEL_KEYS for t in trials):
        raise ValueError("Unknown trial model")
    return report, candidate, manifest, validation


def _client():
    try:
        from mlflow import MlflowClient
    except ImportError as exc:
        raise RuntimeError("MLflow is optional; install requirements-mlflow.txt to enable tracking") from exc
    return MlflowClient(tracking_uri=os.getenv("MLFLOW_TRACKING_URI") or DEFAULT_TRACKING_URI)


def _experiment(client, name):
    experiment = client.get_experiment_by_name(name)
    if experiment is None:
        # Handle concurrent creation by looking up again if creation races.
        try:
            return client.create_experiment(name)
        except Exception:
            experiment = client.get_experiment_by_name(name)
            if experiment is None:
                raise
    if experiment.lifecycle_stage != "active":
        raise ValueError("MLflow experiment is not active")
    return experiment.experiment_id


@contextmanager
def _run(client, experiment_id, name, tags, parent=None):
    tags = dict(tags)
    if parent is not None:
        tags["mlflow.parentRunId"] = parent
    run_id = client.create_run(experiment_id, run_name=name, tags=tags).info.run_id
    try:
        yield run_id
        client.set_terminated(run_id, status="FINISHED")
    except BaseException:
        # Best effort: the tracking server might itself be unavailable.
        try:
            client.set_terminated(run_id, status="FAILED")
        except Exception:
            log.warning("Could not mark MLflow run %s FAILED", run_id)
        raise


def _params(client, run_id, params):
    for key, value in params.items():
        client.log_param(run_id, key, value, synchronous=True)


def _metrics(client, run_id, metrics, step=0):
    for key, value in metrics.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"Invalid experiment metric: {key}")
        client.log_metric(run_id, key, float(value), step=step, synchronous=True)


def _artifacts(client, run_id, path, names):
    for name in names:
        client.log_artifact(run_id, str(path / name))


def _tags(kind, local_id, dataset_sha256):
    return {"run_kind": kind, "local_run_id": local_id, "dataset_sha256": dataset_sha256,
            "test_scored": "false", "promoted": "false", "tracking_mode": "completed_run_import"}


def _log_candidate(client, experiment_id, path, manifest, report, parent=None):
    tags = {**_tags("candidate_training", manifest["run_id"], manifest["dataset_sha256"]),
            "bundle_sha256": manifest["files"]["serving_bundle.pkl"], "scored_partition": "validation",
            "validation_role": "threshold_calibration_and_descriptive_metrics"}
    with _run(client, experiment_id, f"training-{path.name}", tags, parent) as run_id:
        _params(client, run_id, {**manifest["training_config"],
                **{f"version.{k}": v for k, v in manifest["library_versions"].items()},
                "threshold_objective": manifest["threshold_policy"]["objective"]})
        _metrics(client, run_id, {"training.duration_seconds": manifest["duration_seconds"],
                                 "training.rows": manifest["split_metadata"]["train"]["rows"],
                                 "validation.rows": report["rows"],
                                 "validation.anomaly_count": report["anomaly_count"]})
        for name, model in report["models"].items():
            prefix = f"validation.{MODEL_KEYS[name]}."
            _metrics(client, run_id, {prefix + k: v for k, v in model["metrics"].items()})
            _metrics(client, run_id, {prefix + "threshold": model["threshold"]})
        _artifacts(client, run_id, path, ("manifest.json", *TRAINING_FILES))
    return run_id


def _log_search(client, experiment_id, path, report, candidate, manifest, validation):
    tags = {**_tags("hyperparameter_search", path.name, report["dataset_sha256"]),
            "scored_partition": "original_training_only", "selection_metric": report["selection_metric"]}
    with _run(client, experiment_id, f"search-{path.name}", tags) as parent:
        _params(client, parent, {**report["selected_config"], "fold_count": len(report["folds"]),
                                 "trial_count": len(report["trials"]), "tie_break": report["tie_break"]})
        _artifacts(client, parent, path, ("search_report.json", "search_trials.csv"))
        for trial in report["trials"]:
            name = MODEL_KEYS[trial["model"]]
            tags = {**_tags("search_trial", path.name, report["dataset_sha256"]),
                    "model": name, "selected": str(trial["selected"]).lower(),
                    "scored_partition": "training_fold_validation"}
            with _run(client, experiment_id, f"{name}-trial-{trial['candidate']}", tags, parent) as child:
                _params(client, child, {**trial["parameters"], "random_state": report["random_state"],
                                        "candidate_index": trial["candidate"]})
                _metrics(client, child, {f"search.{k}": trial[k] for k in
                         ("mean_average_precision", "std_average_precision", "mean_roc_auc")})
                for step, fold in enumerate(trial["folds"], 1):
                    _metrics(client, child, {f"fold.{k}": fold[k] for k in ("average_precision", "roc_auc")}, step=step)
            if trial["selected"]:
                _metrics(client, parent, {f"search.{name}.best_mean_average_precision": trial["mean_average_precision"]})
        candidate_id = _log_candidate(client, experiment_id, candidate, manifest, validation, parent)
        client.set_tag(parent, "candidate_mlflow_run_id", candidate_id)
    return parent


def track_completed_run(path, *, client=None, experiment_name=None):
    """Import a trusted completed run; return the MLflow run ID.

    Each invocation creates a new import. No global active MLflow run, implicit
    autologging, dataset upload, pickle deserialization or registry promotion.
    """
    path = Path(path).resolve()
    if (path / "search_report.json").is_file():
        data = _search(path)
        publish = _log_search
    else:
        data = _candidate(path)
        publish = _log_candidate
    client = _client() if client is None else client
    experiment_id = _experiment(client, experiment_name or os.getenv("MLFLOW_EXPERIMENT_NAME") or DEFAULT_EXPERIMENT)
    run_id = publish(client, experiment_id, path, *data)
    log.info("MLflow import completed: %s", run_id)
    return run_id


def track_or_report(path):
    """Make tracking failure explicit without losing the published candidate."""
    try:
        print(f"MLflow run ID: {track_completed_run(path)}")
    except Exception:
        log.error('Local run preserved at %s; tracking failed. Retry with python -m pipelines.experiment_tracking "%s"', path, path)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path, help="Trusted completed training or search run")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        track_or_report(args.run_directory.resolve())
    except Exception as exc:
        log.error("MLflow import failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
