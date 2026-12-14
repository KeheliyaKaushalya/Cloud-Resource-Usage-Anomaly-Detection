"""Train an isolated candidate: python -m pipelines.model_training --help."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import shutil
from tempfile import mkdtemp
from uuid import uuid4

from pipelines.data_ingestion import ingest_training_data
from src.build_serving_bundle import TrainingConfig, save_bundle, train_bundle
from src.evaluate import evaluate_bundle, write_report
from src.models import load_serving_bundle
from src.paths import DATA_DIR, OUTPUTS_DIR

RUNS_DIR = OUTPUTS_DIR / "leakage_free" / "training_runs"
log = logging.getLogger(__name__)


def run_training(data_path=DATA_DIR / "cloud_dataset.csv", output_dir=RUNS_DIR,
                 config: TrainingConfig = TrainingConfig()) -> Path:
    """Publish a complete, uniquely named candidate directory, or nothing.

    Reports describe validation only. No promotion or holdout scoring occurs.
    """
    return run_training_snapshot(ingest_training_data(data_path), output_dir, config)


def run_training_snapshot(source, output_dir=RUNS_DIR, config: TrainingConfig = TrainingConfig()) -> Path:
    """Train the already validated snapshot; avoid rereading a changing CSV."""
    started = datetime.now(timezone.utc)
    log.info("Validated %d input rows; dataset SHA-256 %s", source.quality["input_rows"], source.sha256)
    if any(source.quality["negative_numeric"].values()) or any(source.quality["percentage_above_100"].values()):
        log.warning("Physical range violations found; preserved as supplied (see manifest)")
    if any(source.quality["missing_or_nonfinite_numeric"].values()) or source.quality["missing_workload"]:
        log.warning("Missing/nonfinite features found; training imputation policy applies")
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = f"{started:%Y%m%dT%H%M%SZ}-{uuid4().hex}"
    destination = output_dir / run_id
    staging = Path(mkdtemp(prefix=".training-", dir=output_dir))
    try:
        artifact = save_bundle(train_bundle(source, config), staging / "serving_bundle.pkl")
        bundle = load_serving_bundle(artifact)
        digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
        report = evaluate_bundle(bundle)
        report["bundle_sha256"] = digest
        write_report(report, staging)
        finished = datetime.now(timezone.utc)
        manifest = {
            "schema_version": 1, "run_id": run_id, "status": "completed", "role": "candidate",
            "started_at": started.isoformat(), "completed_at": finished.isoformat(),
            "duration_seconds": (finished - started).total_seconds(),
            "dataset_sha256": source.sha256, "data_quality": source.quality,
            "training_config": asdict(config), "library_versions": bundle["library_versions"],
            "split_metadata": bundle["split_metadata"], "training_strategies": bundle["training_strategies"],
            "threshold_policy": bundle["threshold_policy"], "scored_partition": "validation",
            "test_scored": False, "promoted": False,
            "files": {name: hashlib.sha256((staging / name).read_bytes()).hexdigest()
                      for name in ("serving_bundle.pkl", "validation_metrics.csv", "validation_report.json")},
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        # Same-filesystem rename: readers never see a partially completed run.
        staging.rename(destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    log.info("Candidate published: %s (active model unchanged)", destination)
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_DIR / "cloud_dataset.csv")
    parser.add_argument("--output-dir", type=Path, default=RUNS_DIR)
    for name, default in asdict(TrainingConfig()).items():
        parser.add_argument("--" + name.replace("_", "-"), type=type(default), default=default)
    parser.add_argument("--track-mlflow", action="store_true", help="Import the completed run into MLflow")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        config = TrainingConfig(**{name: getattr(args, name) for name in asdict(TrainingConfig())})
        result = run_training(args.data, args.output_dir, config)
    except Exception as exc:
        log.error("Training failed: %s", exc)
        return 1
    print(result)
    if args.track_mlflow:
        from pipelines.experiment_tracking import track_or_report
        try:
            track_or_report(result)
        except Exception as exc:
            log.error("MLflow import failed: %s", exc)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
