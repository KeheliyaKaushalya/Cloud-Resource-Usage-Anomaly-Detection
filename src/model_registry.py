"""Local, content-addressed serving registry. Trusted model artifacts only.

The SQLite transaction is the publication boundary: immutable-by-API bundle
bytes, the active pointer and its audit trail live in one database. Serving
opens it read-only and pins one verified snapshot for its entire lifespan.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import sqlite3

from src.evaluate import evaluate_bundle, evaluate_validation
from src.models import SERVING_PATH, load_serving_bundle
from src.paths import DATA_DIR, OUTPUTS_DIR

DEFAULT_REGISTRY = OUTPUTS_DIR / "leakage_free" / "model_registry" / "registry.sqlite3"
DEFAULT_DATA = DATA_DIR / "cloud_dataset.csv"
SERVED_MODEL = "Random Forest"
GATE_METRICS = ("f1", "recall", "average_precision")
FILES = ("serving_bundle.pkl", "validation_metrics.csv", "validation_report.json")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _now():
    return datetime.now(timezone.utc).isoformat()


def _json(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def _version(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("Version must be a full lowercase SHA-256 fingerprint")
    return value


def _reason(value):
    if not isinstance(value, str) or not value.strip() or len(value.strip()) > 500:
        raise ValueError("Approval reason must contain 1–500 characters")
    return value.strip()


def _verified_bundle(raw, version):
    if digest(raw) != _version(version):
        raise ValueError("Registered bundle checksum mismatch")
    return load_serving_bundle(BytesIO(raw))


def _validation(bundle, data_path):
    # Re-score the frozen policy on the original validation partition only.
    report = evaluate_validation(bundle, data_path)
    # Serving metadata uses saved validation scores. Ensure that those scores
    # agree with actual frozen-policy inference on the verified CSV snapshot.
    saved = evaluate_bundle(bundle)
    for name, result in report["models"].items():
        metrics = result["metrics"]
        cached = saved["models"][name]["metrics"]
        if any(not math.isclose(value, cached[key], rel_tol=1e-10, abs_tol=1e-10)
               for key, value in metrics.items()):
            raise ValueError("Saved validation metrics differ from recomputed model metrics")
    return {"dataset_sha256": report["dataset_sha256"], "rows": report["rows"],
            "split_metadata": report["split_metadata"],
            "metrics": {name: result["metrics"] for name, result in report["models"].items()}}


def read_candidate(path):
    """Validate completed local manifest and exact artifact bytes before loading."""
    path = Path(path)
    def read(name):
        file = path / name
        if file.is_symlink() or not file.is_file():
            raise ValueError(f"Missing or linked candidate file: {name}")
        return file.read_bytes()
    manifest = json.loads(read("manifest.json"))
    if (manifest.get("schema_version") != 1 or manifest.get("status") != "completed"
            or manifest.get("role") != "candidate" or manifest.get("run_id") != path.name
            or manifest.get("scored_partition") != "validation"
            or manifest.get("test_scored") is not False or manifest.get("promoted") is not False):
        raise ValueError("Only completed validation-only candidates can be registered")
    artifacts = {name: read(name) for name in FILES}
    for name, raw in artifacts.items():
        if digest(raw) != manifest["files"][name]:
            raise ValueError(f"Candidate checksum mismatch: {name}")
    raw = artifacts["serving_bundle.pkl"]
    version = digest(raw)
    bundle = _verified_bundle(raw, version)
    report = json.loads(artifacts["validation_report.json"])
    if (report.get("partition") != "validation" or report.get("bundle_sha256") != version
            or report.get("dataset_sha256") != bundle["dataset_sha256"]
            or manifest.get("dataset_sha256") != bundle["dataset_sha256"]
            or manifest.get("training_config") != bundle.get("training_config")
            or manifest.get("library_versions") != bundle["library_versions"]
            or manifest.get("threshold_policy") != bundle["threshold_policy"]
            or set(report.get("models", {})) != set(bundle["models"])):
        raise ValueError("Candidate provenance mismatch")
    return raw, bundle, manifest


class Registry:
    def __init__(self, path=DEFAULT_REGISTRY, data_path=DEFAULT_DATA):
        self.path = Path(path).resolve()
        self.data_path = Path(data_path).resolve()

    @contextmanager
    def _connection(self, *, write=False, create=False):
        if create:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        mode = "rwc" if create else "rw" if write else "ro"
        connection = sqlite3.connect(f"{self.path.as_uri()}?mode={mode}", uri=True, timeout=30)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield connection
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    @staticmethod
    def _active(db):
        row = db.execute("SELECT version FROM active WHERE singleton=1").fetchone()
        if row is None:
            raise ValueError("Registry has not been initialized")
        return row["version"]

    @staticmethod
    def _record(db, version):
        row = db.execute("SELECT * FROM versions WHERE version=?", (_version(version),)).fetchone()
        if row is None:
            raise ValueError("Unknown registered version")
        return row

    @staticmethod
    def _insert(db, raw, bundle, source, validation):
        version = digest(raw)
        db.execute("INSERT INTO versions VALUES (?, ?, ?, ?, ?, ?)",
                   (version, raw, bundle["dataset_sha256"], _json(source), _json(validation), _now()))
        return version

    @staticmethod
    def _event(db, action, old, new, reason, comparison=None):
        db.execute("INSERT INTO events(action, previous_version, version, reason, comparison_json, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                   (action, old, new, reason, _json(comparison) if comparison is not None else None, _now()))

    def initialize(self, baseline=SERVING_PATH):
        raw = Path(baseline).read_bytes()
        bundle = _verified_bundle(raw, digest(raw))
        validation = _validation(bundle, self.data_path)
        with self._connection(write=True, create=True) as db:
            db.execute("CREATE TABLE IF NOT EXISTS versions(version TEXT PRIMARY KEY, bundle BLOB NOT NULL, dataset_sha256 TEXT NOT NULL, source_json TEXT NOT NULL, validation_json TEXT NOT NULL, created_at TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS active(singleton INTEGER PRIMARY KEY CHECK(singleton=1), version TEXT NOT NULL REFERENCES versions(version))")
            db.execute("CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, action TEXT NOT NULL, previous_version TEXT REFERENCES versions(version), version TEXT NOT NULL REFERENCES versions(version), reason TEXT NOT NULL, comparison_json TEXT, created_at TEXT NOT NULL)")
            if db.execute("SELECT 1 FROM active").fetchone():
                raise ValueError("Registry already initialized; existing active version unchanged")
            version = self._insert(db, raw, bundle, {"kind": "baseline"}, validation)
            db.execute("INSERT INTO active VALUES (1, ?)", (version,))
            self._event(db, "initialize", None, version, "Snapshot of trusted baseline")
        return version

    def register(self, candidate):
        raw, bundle, manifest = read_candidate(candidate)
        validation = _validation(bundle, self.data_path)
        version = digest(raw)
        with self._connection(write=True) as db:
            active = self._record(db, self._active(db))
            if active["dataset_sha256"] != bundle["dataset_sha256"]:
                raise ValueError("Candidate dataset differs from active dataset")
            existing = db.execute("SELECT bundle FROM versions WHERE version=?", (version,)).fetchone()
            if existing is not None:
                _verified_bundle(existing["bundle"], version)
                return version  # Content-addressed registration is idempotent.
            self._insert(db, raw, bundle, {"kind": "candidate", "manifest": manifest}, validation)
            self._event(db, "register", None, version, "Verified completed candidate")
        return version

    def _compare(self, db, version):
        active_id = self._active(db)
        active = _verified_bundle(self._record(db, active_id)["bundle"], active_id)
        candidate = _verified_bundle(self._record(db, version)["bundle"], version)
        if active["dataset_sha256"] != candidate["dataset_sha256"]:
            raise ValueError("Cannot compare versions trained on different datasets")
        before, after = (_validation(b, self.data_path) for b in (active, candidate))
        if (before["rows"], before["split_metadata"]) != (after["rows"], after["split_metadata"]):
            raise ValueError("Validation partitions differ")
        checks = {metric: {"active": before["metrics"][SERVED_MODEL][metric],
                           "candidate": after["metrics"][SERVED_MODEL][metric]}
                  for metric in GATE_METRICS}
        for entry in checks.values():
            entry["passed"] = entry["candidate"] + 1e-12 >= entry["active"]
        return {"active_version": active_id, "candidate_version": version,
                "partition": "validation", "rows": before["rows"], "dataset_sha256": before["dataset_sha256"],
                "gate_model": SERVED_MODEL, "checks": checks, "eligible": all(c["passed"] for c in checks.values()),
                "active_metrics": before["metrics"], "candidate_metrics": after["metrics"]}

    def compare(self, version):
        with self._connection() as db:
            return self._compare(db, version)

    def promote(self, version, *, expected_active, reason):
        reason = _reason(reason)
        with self._connection(write=True) as db:
            old = self._active(db)
            if old != _version(expected_active):
                raise ValueError("Active version changed; compare again before approving")
            if old == _version(version):
                raise ValueError("Version is already active")
            comparison = self._compare(db, version)
            if not comparison["eligible"]:
                raise ValueError("Promotion rejected: serving-model validation gate failed")
            db.execute("UPDATE active SET version=? WHERE singleton=1", (version,))
            self._event(db, "promote", old, version, reason, comparison)
        return comparison

    def rollback(self, *, expected_active, reason):
        reason = _reason(reason)
        with self._connection(write=True) as db:
            old = self._active(db)
            if old != _version(expected_active):
                raise ValueError("Active version changed; inspect status again")
            event = db.execute("SELECT previous_version, version FROM events WHERE action IN ('promote','rollback') ORDER BY id DESC LIMIT 1").fetchone()
            if event is None or event["version"] != old:
                raise ValueError("No previous active version to roll back to")
            target = event["previous_version"]
            _verified_bundle(self._record(db, target)["bundle"], target)
            db.execute("UPDATE active SET version=? WHERE singleton=1", (target,))
            self._event(db, "rollback", old, target, reason)
        return target

    def status(self):
        with self._connection() as db:
            active = self._active(db)
            rows = db.execute("SELECT version, dataset_sha256, source_json, created_at FROM versions ORDER BY created_at, version").fetchall()
            return {"active_version": active, "versions": [{**dict(row), "source_json": json.loads(row["source_json"])} for row in rows]}

    def history(self):
        with self._connection() as db:
            return [{**dict(row), "comparison_json": json.loads(row["comparison_json"]) if row["comparison_json"] else None}
                    for row in db.execute("SELECT * FROM events ORDER BY id")]

    def load_active(self):
        with self._connection() as db:
            version = self._active(db)
            bundle = _verified_bundle(self._record(db, version)["bundle"], version)
        return bundle, version


def load_serving_snapshot():
    """Explicit opt-in; configured-but-missing/corrupt registry fails closed."""
    configured = os.environ.get("MODEL_REGISTRY_PATH")
    if configured is not None:
        if not configured.strip():
            raise ValueError("MODEL_REGISTRY_PATH must be a nonempty registry path")
        bundle, version = Registry(configured).load_active()
        return bundle, version, "registry"
    raw = SERVING_PATH.read_bytes()
    version = digest(raw)
    return _verified_bundle(raw, version), version, "legacy"
