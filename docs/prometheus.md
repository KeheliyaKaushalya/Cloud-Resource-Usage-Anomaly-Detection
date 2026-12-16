# Prometheus operational monitoring

The running FastAPI process exports Prometheus text metrics at `/metrics`. Use the optional Compose override to collect them every 15 seconds. The old standalone `backend/monitoring.py` prototype is not used; starting that script creates unrelated counters. The base application and Airflow deployment are unchanged.

## Start locally (PowerShell)

```powershell
$compose = @('-f','docker/docker-compose.yml','-f','docker/docker-compose.prometheus.yml')
# If Airflow is already running, include its override too to preserve the service set:
# $compose = @('-f','docker/docker-compose.yml','-f','docker/docker-compose.airflow.yml','-f','docker/docker-compose.prometheus.yml')
docker compose @compose config --quiet
docker compose @compose run --rm --no-deps --entrypoint /bin/promtool prometheus check config /etc/prometheus/prometheus.yml
docker compose @compose up --build -d --wait --wait-timeout 240
docker compose @compose ps
```

Open `http://127.0.0.1:9090/targets`; `cloud-backend` should be UP after a scrape. Raw metrics: `http://127.0.0.1:8000/metrics`. Prometheus uses `backend:8000` inside Docker; do not change the scrape target to localhost or the host-mapped port. `PROMETHEUS_PORT` overrides the local web port. A dedicated volume stores time series (7-day and 512 MB retention settings, whichever threshold is reached first; not a hard disk quota). Do not remove volumes containing application or monitoring data.

## Generate and inspect observations

In the development deployment only, run the existing smoke script once:

```powershell
docker compose @compose exec -T streamlit python -m scripts.docker_smoke
```

It adds two persisted readings. Run a drift report directly or via Airflow:

```powershell
docker compose @compose exec -T backend python -m pipelines.drift_monitor
```

Open `http://127.0.0.1:9090/query` and execute these PromQL expressions. Rate queries need multiple scrapes; no traffic or no reports is not evidence of health or accuracy.

| Expression | Interpretation |
|---|---|
| `up{job="cloud-backend"}` | 1 = scrape succeeded, not a full dependency health check |
| `sum(cloud_predictions_total{job="cloud-backend"})` | committed readings since API process start |
| `sum by (result) (cloud_predictions_total{job="cloud-backend"})` | normal vs anomaly readings |
| `sum by (route) (rate(cloud_http_requests_total{job="cloud-backend"}[5m]))` | requests per second |
| `sum(rate(cloud_http_requests_total{job="cloud-backend",status=~"5.."}[5m]))` | server errors per second |
| `histogram_quantile(0.95,sum by (le,route) (rate(cloud_http_request_duration_seconds_bucket{job="cloud-backend"}[5m])))` | approximate p95 HTTP latency in seconds |
| `histogram_quantile(0.95,sum by (le,mode) (rate(cloud_prediction_operation_duration_seconds_bucket{job="cloud-backend",operation="inference",outcome="success"}[5m])))` | p95 successful inference-stage duration by mode |
| `sum by (operation) (increase(cloud_prediction_operation_failures_total{job="cloud-backend"}[5m]))` | inference/persistence failures |
| `sum(rate(cloud_predictions_total{job="cloud-backend",result="anomaly"}[5m])) / sum(rate(cloud_predictions_total{job="cloud-backend"}[5m]))` | recent predicted anomaly fraction; undefined when denominator is zero |
| `cloud_drift_report_available{job="cloud-backend"}` | 1 = latest report valid for running bundle |
| `cloud_drift_status{job="cloud-backend"} == 1` | latest report status, including insufficient data |
| `cloud_drift_sample_rows{job="cloud-backend"}` | count in latest report |
| `time() - cloud_drift_report_timestamp_seconds{job="cloud-backend"}` | report observation age in seconds |

## Semantics and limitations

- Per-app collector registry; single API worker, as used by the current Compose setup. Counters reset on restart, and `rate`/`increase` handle resets when sampled. These are operational observations, not authoritative database totals. Multi-worker aggregation needs a separate design.
- Prediction counters increment only after successful transactional persistence. A process crash between commit and metric increment can undercount; use the database for exact history. Invalid requests and failed inference/persistence do not count as committed predictions. Inference timing includes preprocessing, scoring, optional SHAP, and response validation; it is per request, not per row. HTTP timing includes response handling. Scrapes do not count themselves.
- Fixed route templates, finite methods/status codes, fixed operation/result/status values; no user IDs, reading payloads, request IDs, model hashes, exception messages or raw URL labels. `/metrics` is unauthenticated, like the current local API. Both exposed ports are loopback-only by default; do not expose them to untrusted networks without access controls.
- Drift metrics read the newest published JSON report by modification time (filename breaks ties) from the existing shared report directory. No report, wrong model, unreadable/malformed report, or oversized file means availability 0, with no severity series; insufficient data is an actual status, not low drift. A valid report may be stale: inspect its observation timestamp and use a freshness condition. No model training, rescoring or database query occurs on scrape. Directory scanning is intended for a small local report collection; archive old reports for long-running deployments. Airflow remains responsible for producing scheduled reports.
- Prometheus is a pull-based time-series database; Grafana dashboards and notification rules follow separately. This step does not collect Airflow internals, host/container resource usage, or live ground-truth accuracy. The pinned image tag is not digest-locked; periodically review supported versions.

## Tests

```powershell
python -m pytest tests/test_observability.py -v
python -m pytest tests -q -rxX
```

The separate Prometheus integration CI job validates the config with promtool, starts disposable containers, writes a batch, generates a report, and verifies actual scraped values via the Prometheus query API.
