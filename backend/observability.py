"""Per-application Prometheus metrics, with bounded labels and no reading data."""
from contextlib import contextmanager
from datetime import datetime
import json
from pathlib import Path
import re
from time import perf_counter

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram
from prometheus_client.core import GaugeMetricFamily
from src.paths import OUTPUTS_DIR

REPORT_DIR = OUTPUTS_DIR / "leakage_free" / "drift_reports"
REPORT_NAME = re.compile(r"\d{8}T\d{6}-[0-9a-f]{32}\.json")
STATUSES = ("low", "moderate", "high", "insufficient_data")
ROUTES = frozenset(("/", "/health", "/predict", "/predict/batch", "/model/info",
                    "/predictions", "/predictions/{prediction_id}", "/docs", "/redoc",
                    "/openapi.json", "/docs/oauth2-redirect"))
METHODS = frozenset(("GET", "POST", "HEAD", "OPTIONS", "PUT", "PATCH", "DELETE"))
BUCKETS = (.005, .01, .025, .05, .1, .25, .5, 1, 2.5, 5, 10, 30)


class DriftCollector:
    """Read only the newest published local report; never compute drift on scrape.

    No report, malformed report, or mismatch with the running model is unavailable,
    not a low-drift verdict. Expose the observation time for freshness queries.
    """
    def __init__(self, fingerprint, report_dir):
        self.fingerprint = fingerprint
        self.report_dir = Path(report_dir)

    def snapshot(self):
        try:
            version = self.fingerprint()
            if not isinstance(version, str) or not re.fullmatch(r"[0-9a-f]{64}", version):
                return None
            newest = max((p for p in self.report_dir.iterdir()
                          if REPORT_NAME.fullmatch(p.name) and p.is_file() and not p.is_symlink()),
                         key=lambda p: (p.stat().st_mtime_ns, p.name), default=None)
            if newest is None:
                return None
            with newest.open("rb") as handle:
                raw = handle.read(1024 * 1024 + 1)
            if len(raw) > 1024 * 1024:
                return None
            report = json.loads(raw)
            if (report["schema_version"] != 1 or report["model_name"] != "Random Forest"
                    or report["bundle_sha256"] != version or report["status"] not in STATUSES):
                return None
            rows = report["current_rows"]
            if type(rows) is not int or not 0 <= rows <= 10000:
                return None
            stamp = datetime.fromisoformat(report["window"]["end_exclusive"])
            if stamp.tzinfo is None or stamp.utcoffset() is None:
                return None
            return report["status"], rows, stamp.timestamp()
        except (OSError, ValueError, KeyError, TypeError, OverflowError):
            return None

    def collect(self):
        snapshot = self.snapshot()
        yield GaugeMetricFamily("cloud_drift_report_available", "Valid latest report for the running model", value=int(snapshot is not None))
        if snapshot is None:
            return
        status, rows, stamp = snapshot
        severity = GaugeMetricFamily("cloud_drift_status", "Latest report status (one-hot)", labels=["status"])
        for label in STATUSES:
            severity.add_metric([label], int(label == status))
        yield severity
        yield GaugeMetricFamily("cloud_drift_sample_rows", "Readings in latest drift report", value=rows)
        yield GaugeMetricFamily("cloud_drift_report_timestamp_seconds", "End of latest report observation window (Unix seconds)", value=stamp)


class AppMetrics:
    def __init__(self, fingerprint, report_dir=None):
        self.registry = CollectorRegistry()
        r = self.registry
        self.requests = Counter("cloud_http_requests", "Completed HTTP requests", ["method", "route", "status"], registry=r)
        self.duration = Histogram("cloud_http_request_duration_seconds", "HTTP request duration", ["method", "route"], buckets=BUCKETS, registry=r)
        self.in_progress = Gauge("cloud_http_in_progress", "HTTP requests currently executing", registry=r)
        self.operations = Histogram("cloud_prediction_operation_duration_seconds", "Inference (including optional SHAP) or database save duration", ["mode", "operation", "outcome"], buckets=BUCKETS, registry=r)
        self.failures = Counter("cloud_prediction_operation_failures", "Inference or persistence exceptions", ["mode", "operation"], registry=r)
        self.predictions = Counter("cloud_predictions", "Committed prediction readings", ["mode", "result"], registry=r)
        for mode in ("single", "batch"):
            for result in ("normal", "anomaly"):
                self.predictions.labels(mode, result)
            for operation in ("inference", "persistence"):
                self.failures.labels(mode, operation)
                for outcome in ("success", "error"):
                    self.operations.labels(mode, operation, outcome)
        r.register(DriftCollector(fingerprint, REPORT_DIR if report_dir is None else report_dir))

    @contextmanager
    def operation(self, mode, operation):
        start = perf_counter()
        outcome = "error"
        try:
            yield
            outcome = "success"
        except Exception:
            self.failures.labels(mode, operation).inc()
            raise
        finally:
            self.operations.labels(mode, operation, outcome).observe(perf_counter() - start)

    def committed(self, mode, total, anomalies):
        self.predictions.labels(mode, "anomaly").inc(anomalies)
        self.predictions.labels(mode, "normal").inc(total - anomalies)


class RequestMetricsMiddleware:
    """ASGI middleware: record route templates, never raw URLs or IDs."""
    def __init__(self, app, metrics):
        self.app = app
        self.metrics = metrics

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("path") == "/metrics":
            return await self.app(scope, receive, send)
        start = perf_counter()
        status = 500
        self.metrics.in_progress.inc()

        async def observe_send(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, observe_send)
        finally:
            route = getattr(scope.get("route"), "path", None)
            route = route if route in ROUTES else "unmatched"
            method = scope.get("method")
            method = method if method in METHODS else "OTHER"
            self.metrics.requests.labels(method, route, str(status)).inc()
            self.metrics.duration.labels(method, route).observe(perf_counter() - start)
            self.metrics.in_progress.dec()
