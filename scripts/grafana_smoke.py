"""Verify provisioned dashboards and Prometheus queries via local Grafana.

Read-only: no prediction, dashboard, or database writes. Run on the host.
--expect-ci-seed additionally checks exact values in a fresh disposable stack.
"""
import argparse
from base64 import b64encode
import json
import math
import os
from pathlib import Path
import time
from urllib.parse import urlencode
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[1]
DASHBOARD_PATH = ROOT / "monitoring/grafana/dashboards/cloud-anomaly-overview.json"
DASHBOARD_UID = "cloud-anomaly-overview"
DATASOURCE_UID = "cloud-prometheus"
JOB = 'job="cloud-backend"'


class VerificationError(RuntimeError):
    """The running stack has not met its expected contract."""


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class GrafanaClient:
    def __init__(self, password, port=3000):
        if not password:
            raise ValueError("Set GRAFANA_ADMIN_PASSWORD to the current Grafana admin password")
        if not 1 <= port <= 65535:
            raise ValueError("GRAFANA_PORT must be between 1 and 65535")
        self.url = f"http://127.0.0.1:{port}"
        self.authorization = "Basic " + b64encode(("admin:" + password).encode()).decode("ascii")
        # Never send local credentials through an environment HTTP proxy or redirect.
        self.opener = build_opener(ProxyHandler({}), NoRedirect())

    def get(self, path):
        request = Request(self.url + path, headers={"Authorization": self.authorization,
                                                   "Accept": "application/json"})
        with self.opener.open(request, timeout=5) as response:
            return json.load(response)

    def query(self, expression):
        path = f"/api/datasources/proxy/uid/{DATASOURCE_UID}/api/v1/query?"
        payload = self.get(path + urlencode({"query": expression}))
        if payload.get("status") != "success" or payload.get("data", {}).get("resultType") != "vector":
            raise VerificationError("Prometheus did not return a successful instant vector")
        rows = payload["data"]["result"]
        if not isinstance(rows, list):
            raise VerificationError("Prometheus returned an invalid result")
        return rows


def panel_queries(dashboard):
    """Return provisioned query expressions by stable panel ID and target ref."""
    return {(panel["id"], target["refId"]): target["expr"]
            for panel in dashboard["panels"] for target in panel["targets"]}


def scalar_sample(rows):
    if len(rows) != 1:
        raise VerificationError("Expected exactly one Prometheus sample")
    value = float(rows[0]["value"][1])
    if not math.isfinite(value):
        raise VerificationError("Expected a finite Prometheus sample")
    return value


def verify(client, expected_dashboard, expect_ci_seed=False):
    if client.get("/api/health").get("database") != "ok":
        raise VerificationError("Grafana database is not ready")
    source = client.get(f"/api/datasources/uid/{DATASOURCE_UID}")
    if (source.get("uid") != DATASOURCE_UID or source.get("type") != "prometheus"
            or source.get("url") != "http://prometheus:9090"
            or source.get("access") != "proxy" or not source.get("isDefault")):
        raise VerificationError("Provisioned Prometheus data source differs from the source contract")
    actual = client.get(f"/api/dashboards/uid/{DASHBOARD_UID}")["dashboard"]
    if (actual.get("uid") != DASHBOARD_UID or actual.get("title") != expected_dashboard["title"]
            or panel_queries(actual) != panel_queries(expected_dashboard)):
        raise VerificationError("Provisioned dashboard differs from the repository")

    checks = {f'up{{{JOB}}}': 1}
    if expect_ci_seed:
        # CI starts with an empty database and one successful two-reading batch.
        checks.update({
            f'sum(cloud_predictions_total{{{JOB},mode="batch"}})': 2,
            f'cloud_drift_report_available{{{JOB}}}': 1,
            f'cloud_drift_sample_rows{{{JOB}}}': 2,
            f'cloud_drift_status{{{JOB},status="insufficient_data"}}': 1,
        })
    for expression, expected in checks.items():
        if scalar_sample(client.query(expression)) != expected:
            raise VerificationError(f"Unexpected observation for {expression}; expected {expected}")

    # Exercise every real dashboard expression through the actual Grafana data
    # source proxy. Replace Grafana's rate-interval macro with a valid interval.
    # Empty results for absent traffic/report data are valid, not test failures.
    expressions = panel_queries(actual)
    for expression in expressions.values():
        client.query(expression.replace("$__rate_interval", "5m"))

    return {"dashboard_uid": DASHBOARD_UID, "panel_queries_verified": len(expressions),
            "prometheus_data_source": DATASOURCE_UID, "backend_up": True,
            "fresh_ci_seed_verified": expect_ci_seed}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expect-ci-seed", action="store_true", help="Require the fresh CI stack's exact seed metrics")
    parser.add_argument("--timeout", type=int, default=150, help="Seconds to wait for provisioning and scraping")
    args = parser.parse_args(argv)
    if args.timeout < 1:
        parser.error("--timeout must be positive")
    try:
        client = GrafanaClient(os.environ.get("GRAFANA_ADMIN_PASSWORD"),
                               int(os.environ.get("GRAFANA_PORT", "3000")))
        dashboard = json.loads(DASHBOARD_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Grafana configuration error: {exc}\n")
    deadline = time.monotonic() + args.timeout
    while True:
        try:
            print(json.dumps(verify(client, dashboard, args.expect_ci_seed), indent=2))
            return
        except (OSError, ValueError, KeyError, TypeError, VerificationError) as exc:
            if isinstance(exc, HTTPError) and exc.code in (401, 403):
                parser.exit(1, "Grafana rejected authentication; set the current admin password.\n")
            if time.monotonic() >= deadline:
                parser.exit(1, f"Grafana verification timed out: {exc}\n")
            time.sleep(3)


if __name__ == "__main__":
    main()
