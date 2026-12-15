"""Task entry points run in the application environment, not Airflow's Python."""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import re

from pipelines import drift_monitor, experiment_tracking, model_training
from src.paths import DATA_DIR


def train_candidate(*, data_path=DATA_DIR / "cloud_dataset.csv", output_dir=model_training.RUNS_DIR):
    # Reuses the validated snapshot, chronological split and atomic publication.
    return model_training.run_training(data_path=data_path, output_dir=output_dir)


def verify_candidate(value, *, root=model_training.RUNS_DIR):
    if not value:
        raise ValueError("Missing candidate path from the training task")
    path = Path(value)
    if not path.is_absolute() or path.is_symlink() or path.resolve().parent != Path(root).resolve():
        raise ValueError("Candidate must be a direct child of the configured training directory")
    path = path.resolve()
    if (path / "manifest.json").is_symlink() or (path / "search_report.json").exists():
        raise ValueError("Expected a regular candidate manifest, not a search run")
    # Same provenance/checksum verification used by the existing tracking workflow.
    experiment_tracking._candidate(path)
    return path


def track_candidate(value, *, root=model_training.RUNS_DIR):
    path = verify_candidate(value, root=root)
    if not os.getenv("MLFLOW_TRACKING_URI", "").strip():
        return None
    # Optional import only: failure does not erase the local candidate.
    return experiment_tracking.track_completed_run(path)


def serving_fingerprint():
    import requests
    base = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
    response = requests.get(base + "/model/info", timeout=(3, 10), allow_redirects=False)
    if response.status_code != 200:
        raise RuntimeError("Unable to verify the serving model")
    fingerprint = response.json().get("bundle_sha256")
    if not isinstance(fingerprint, str) or not re.fullmatch(r"[0-9a-f]{64}", fingerprint):
        raise RuntimeError("API did not report a valid model fingerprint")
    return fingerprint


def monitor_drift(*, output_dir=drift_monitor.DEFAULT_OUTPUT):
    # Fail closed when a registry promotion is not yet loaded by the running API.
    before = serving_fingerprint()
    report = drift_monitor.monitor()
    if report["bundle_sha256"] != before or serving_fingerprint() != before:
        raise RuntimeError("Serving model changed or differs from monitor; check registry and restart API")
    path = drift_monitor.write_report(report, output_dir)
    return {"status": report["status"], "current_rows": report["current_rows"],
            "bundle_sha256": before, "report": str(path)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("train", "verify", "track", "drift"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    if args.task == "train":
        print(train_candidate())  # Last stdout line becomes the only training XCom.
    elif args.task == "verify":
        print(f"Verified candidate: {verify_candidate(os.getenv('CANDIDATE_PATH'))}")
    elif args.task == "track":
        run = track_candidate(os.getenv("CANDIDATE_PATH"))
        print(f"MLflow run ID: {run}" if run else "Tracking disabled; local candidate retained")
    else:
        print(json.dumps(monitor_drift(), allow_nan=False))


if __name__ == "__main__":
    main()
