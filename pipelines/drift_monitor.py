"""Generate a bounded local drift report from persisted predictions (read-only)."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
from uuid import uuid4

import pandas as pd
from sqlalchemy import select
from sqlalchemy.engine import make_url

from backend.database import Database, PredictionEvent, configured_database_url
from src.drift import MAX_ROWS, MIN_ROWS, MODEL, build_report, load_reference
from src.model_registry import load_serving_snapshot
from src.paths import DATA_DIR, OUTPUTS_DIR

DEFAULT_OUTPUT = OUTPUTS_DIR / "leakage_free" / "drift_reports"
COLUMNS = {"CPU_Usage": "cpu_usage", "Memory_Usage": "memory_usage", "Disk_IO": "disk_io",
           "Network_IO": "network_io", "Workload_Type": "workload_type", "User_ID": "user_id",
           "prediction": "prediction", "anomaly_probability": "anomaly_probability",
           "decision_threshold": "decision_threshold"}


def sample_predictions(sessions, version, *, start, end, limit):
    """One bounded query, newest recorded events first; no table writes."""
    if not 1 <= limit <= MAX_ROWS or start >= end:
        raise ValueError("Invalid monitoring window or sample limit")
    cols = [getattr(PredictionEvent, col).label(name) for name, col in COLUMNS.items()]
    query = (select(*cols, PredictionEvent.recorded_at, PredictionEvent.id, PredictionEvent.request_id)
             .where(PredictionEvent.bundle_sha256 == version, PredictionEvent.model_name == MODEL,
                    PredictionEvent.recorded_at >= start, PredictionEvent.recorded_at < end)
             .order_by(PredictionEvent.recorded_at.desc(), PredictionEvent.id.desc()).limit(limit + 1))
    with sessions() as session:
        rows = list(session.execute(query).mappings())
    frame = pd.DataFrame(rows[:limit], columns=[*COLUMNS, "recorded_at", "id", "request_id"])
    return frame, len(rows) > limit


def monitor(*, hours=24, limit=5000, minimum_rows=MIN_ROWS, data_path=DATA_DIR / "cloud_dataset.csv",
            database_url=None, now=None):
    if not math.isfinite(hours) or not 0 < hours <= 24 * 365 or not 20 <= minimum_rows <= limit <= MAX_ROWS:
        raise ValueError("Require 0 < hours <= 8760 and 20 <= minimum_rows <= limit <= 10000")
    end = now or datetime.now(timezone.utc)
    if end.tzinfo is None or end.utcoffset() is None:
        raise ValueError("Monitoring end time must be timezone-aware")
    end = end.astimezone(timezone.utc).replace(tzinfo=None)
    start = end - timedelta(hours=hours)
    bundle, version, source = load_serving_snapshot()
    reference = load_reference(bundle, data_path)
    url = make_url(database_url if database_url is not None else configured_database_url())
    if url.get_backend_name() == "sqlite" and (not url.database or not Path(url.database).is_file()):
        raise ValueError("Prediction database not found; start the API and store predictions first")
    database = Database(url)
    try:
        current, capped = sample_predictions(database.sessions, version, start=start, end=end, limit=limit)
    finally:
        database.close()
    result = build_report(bundle, reference, current, minimum_rows=minimum_rows)
    result.update(schema_version=1, model_name=MODEL, bundle_sha256=version, model_source=source,
                  window={"field": "recorded_at", "start_inclusive": start.isoformat()+"Z",
                          "end_exclusive": end.isoformat()+"Z", "limit": limit, "capped": capped,
                          "sample_order": "newest recorded_at then id",
                          "sampled_requests": int(current.request_id.nunique()),
                          "oldest_sample_recorded_at": current.recorded_at.min().isoformat()+"Z" if len(current) else None,
                          "newest_sample_recorded_at": current.recorded_at.max().isoformat()+"Z" if len(current) else None},
                  limitations=["Only persisted events matching the selected model fingerprint; check running API /model/info after promotion.",
                               "Repeated readings count as separate events; capped samples may include partial batches. Temporal dependence and request selection can affect distributions.",
                               "PSI thresholds are heuristic; KS p-values are descriptive, not independent hypothesis tests.",
                               "Reference is raw training data before resampling; score baseline is saved validation scores with different rolling context.",
                               "No ground-truth live labels: score drift is not accuracy or concept drift."])
    return result


def write_report(report, output_dir=DEFAULT_OUTPUT):
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex
    path = root / (name + ".json")
    temp = root / (name + ".tmp")
    try:
        temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=float, default=24)
    parser.add_argument("--limit", type=int, default=5000)
    parser.add_argument("--minimum-rows", type=int, default=MIN_ROWS)
    parser.add_argument("--data", type=Path, default=DATA_DIR / "cloud_dataset.csv")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    report = monitor(hours=args.hours, limit=args.limit, minimum_rows=args.minimum_rows, data_path=args.data)
    path = write_report(report, args.output_dir)
    print(json.dumps({"status": report["status"], "current_rows": report["current_rows"],
                      "bundle_sha256": report["bundle_sha256"], "report": str(path)}, indent=2))


if __name__ == "__main__":
    main()
