"""Dashboard contract and smoke verifier tests; no Docker/network required."""
import copy
import json
import re
import unittest
from urllib.parse import parse_qs, urlsplit

from scripts import grafana_smoke as smoke


DASHBOARD = json.loads(smoke.DASHBOARD_PATH.read_text(encoding="utf-8"))
PANELS = DASHBOARD["panels"]
DATASOURCE = {"type": "prometheus", "uid": smoke.DATASOURCE_UID}
METRICS = {
    "up", "cloud_http_requests_total", "cloud_http_request_duration_seconds_bucket",
    "cloud_http_in_progress", "cloud_predictions_total",
    "cloud_prediction_operation_duration_seconds_bucket", "cloud_prediction_operation_failures_total",
    "cloud_drift_report_available", "cloud_drift_status", "cloud_drift_sample_rows",
    "cloud_drift_report_timestamp_seconds",
}


class DashboardTests(unittest.TestCase):
    def test_identity_and_refresh(self):
        self.assertEqual(DASHBOARD["uid"], smoke.DASHBOARD_UID)
        self.assertFalse(DASHBOARD["editable"])
        self.assertEqual(DASHBOARD["refresh"], "15s")
        self.assertEqual(len(PANELS), 14)

    def test_layout_unique_and_nonoverlapping(self):
        self.assertEqual(len({p["id"] for p in PANELS}), len(PANELS))
        cells = set()
        for panel in PANELS:
            pos = panel["gridPos"]
            self.assertGreater(pos["w"], 0)
            self.assertGreater(pos["h"], 0)
            self.assertGreaterEqual(pos["x"], 0)
            self.assertGreaterEqual(pos["y"], 0)
            self.assertLessEqual(pos["x"] + pos["w"], 24)
            for x in range(pos["x"], pos["x"] + pos["w"]):
                for y in range(pos["y"], pos["y"] + pos["h"]):
                    self.assertNotIn((x, y), cells)
                    cells.add((x, y))

    def test_queries_use_only_backend_metric_contract(self):
        used = set()
        for panel in PANELS:
            self.assertEqual(panel["datasource"], DATASOURCE)
            self.assertTrue(panel["description"])
            self.assertIn(panel["type"], {"stat", "timeseries"})
            for target in panel["targets"]:
                self.assertEqual(target["datasource"], DATASOURCE)
                selectors = re.findall(r'([a-zA-Z_:][a-zA-Z_0-9:]*)\{([^}]+)\}', target["expr"])
                self.assertTrue(selectors)
                for metric, labels in selectors:
                    self.assertIn(metric, METRICS)
                    self.assertIn('job="cloud-backend"', labels)
                    used.add(metric)
                if "rate(" in target["expr"]:
                    self.assertIn("$__rate_interval", target["expr"])
                self.assertEqual(target["instant"], panel["type"] == "stat")
                self.assertEqual(target["range"], panel["type"] == "timeseries")
        self.assertEqual(used, METRICS)

    def test_drift_states_distinguish_unavailable_and_insufficient(self):
        panels = {p["title"]: p for p in PANELS}
        status = panels["Latest drift status"]
        labels = status["fieldConfig"]["defaults"]["mappings"][0]["options"]
        self.assertEqual({k: v["text"] for k, v in labels.items()},
                         {"0": "Low", "1": "Moderate", "2": "High", "3": "Insufficient data"})
        self.assertEqual(status["fieldConfig"]["defaults"]["noValue"], "No data")
        self.assertNotIn("or vector(0)", status["targets"][0]["expr"])
        self.assertIn('status="insufficient_data"', status["targets"][0]["expr"])
        availability = panels["Drift report availability"]
        self.assertEqual(availability["fieldConfig"]["defaults"]["mappings"][0]["options"]["0"]["text"],
                         "Unavailable")

    def test_anomaly_share_never_reports_zero_for_no_predictions(self):
        panel = next(p for p in PANELS if p["title"] == "Recent predicted anomaly share")
        expr = panel["targets"][0]["expr"]
        self.assertIn("and on()", expr)
        self.assertIn("> 0", expr)
        self.assertEqual(panel["fieldConfig"]["defaults"]["unit"], "percentunit")


class FakeClient:
    def __init__(self):
        self.source = {"uid": smoke.DATASOURCE_UID, "url": "http://prometheus:9090",
                       "type": "prometheus", "access": "proxy", "isDefault": True}
        self.dashboard = copy.deepcopy(DASHBOARD)
        self.database = "ok"
        self.expressions = []
        self.values = {
            f'up{{{smoke.JOB}}}': 1,
            f'sum(cloud_predictions_total{{{smoke.JOB},mode="batch"}})': 2,
            f'cloud_drift_report_available{{{smoke.JOB}}}': 1,
            f'cloud_drift_sample_rows{{{smoke.JOB}}}': 2,
            f'cloud_drift_status{{{smoke.JOB},status="insufficient_data"}}': 1,
        }

    def get(self, path):
        if path == "/api/health":
            return {"database": self.database}
        if path.startswith("/api/datasources/uid/"):
            return self.source
        if path.startswith("/api/dashboards/uid/"):
            return {"dashboard": self.dashboard}
        raise AssertionError(path)

    def query(self, expression):
        self.expressions.append(expression)
        if expression in self.values:
            return [{"value": [0, str(self.values[expression])]}]
        return []


class SmokeTests(unittest.TestCase):
    def test_local_mode_allows_empty_dashboard_series(self):
        client = FakeClient()
        result = smoke.verify(client, DASHBOARD)
        self.assertEqual(result["panel_queries_verified"], len(PANELS))
        self.assertTrue(result["backend_up"])
        self.assertFalse(result["fresh_ci_seed_verified"])
        self.assertFalse(any("$__" in q for q in client.expressions))

    def test_fresh_ci_exact_seed(self):
        client = FakeClient()
        self.assertTrue(smoke.verify(client, DASHBOARD, True)["fresh_ci_seed_verified"])
        client.values[f'cloud_drift_sample_rows{{{smoke.JOB}}}'] = 0
        with self.assertRaisesRegex(smoke.VerificationError, "Unexpected observation"):
            smoke.verify(client, DASHBOARD, True)

    def test_down_backend_rejected(self):
        client = FakeClient()
        client.values[f'up{{{smoke.JOB}}}'] = 0
        with self.assertRaises(smoke.VerificationError):
            smoke.verify(client, DASHBOARD)

    def test_unhealthy_grafana_rejected(self):
        client = FakeClient()
        client.database = "failed"
        with self.assertRaisesRegex(smoke.VerificationError, "database"):
            smoke.verify(client, DASHBOARD)

    def test_wrong_source_rejected(self):
        client = FakeClient()
        client.source["url"] = "http://localhost:9090"
        with self.assertRaisesRegex(smoke.VerificationError, "data source"):
            smoke.verify(client, DASHBOARD)

    def test_modified_dashboard_rejected(self):
        client = FakeClient()
        client.dashboard["panels"][0]["targets"][0]["expr"] = "vector(1)"
        with self.assertRaisesRegex(smoke.VerificationError, "dashboard"):
            smoke.verify(client, DASHBOARD)

    def test_missing_and_nonfinite_samples_rejected(self):
        for rows in ([], [{"value": [0, "NaN"]}], [{"value": [0, "+Inf"]}]):
            with self.subTest(rows=rows), self.assertRaises(smoke.VerificationError):
                smoke.scalar_sample(rows)

    def test_client_validation_and_proxy_query_encoding(self):
        with self.assertRaises(ValueError):
            smoke.GrafanaClient("")
        with self.assertRaises(ValueError):
            smoke.GrafanaClient("local-test", 0)
        client = smoke.GrafanaClient("local-test")
        recorded = []
        def response(path):
            recorded.append(path)
            return {"status": "success", "data": {"resultType": "vector", "result": []}}
        client.get = response
        query = 'sum(up{job="cloud-backend"})'
        self.assertEqual(client.query(query), [])
        url = urlsplit(recorded[0])
        self.assertEqual(url.path, f"/api/datasources/proxy/uid/{smoke.DATASOURCE_UID}/api/v1/query")
        self.assertEqual(parse_qs(url.query), {"query": [query]})
        client.get = lambda path: {"status": "error"}
        with self.assertRaises(smoke.VerificationError):
            client.query(query)


if __name__ == "__main__":
    unittest.main()
