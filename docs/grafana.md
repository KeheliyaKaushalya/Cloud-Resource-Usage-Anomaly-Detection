# Grafana dashboards for cloud anomaly monitoring

Grafana visualizes the existing FastAPI Prometheus metrics. The optional
Compose overlay provisions the Prometheus data source and a 14-panel dashboard
automatically. It does not replace the Streamlit product UI, write to the
prediction database, change the model, or run drift monitoring itself.

## Requirements

- Complete the Prometheus setup in [prometheus.md](prometheus.md).
- Docker Desktop with the Linux engine active; run commands from the repo root.
- Grafana OSS uses the pinned official `grafana/grafana:13.4.0-ubuntu` image.
- Choose a unique local admin password; do not put the password into tracked
  files, paste it into chat, or print the resolved Compose configuration.
  Compose passes it as a container environment variable, which is suitable
  for this loopback-only development setup, not hardened production secrets.
  Docker administrators can inspect those environment variables.

## Start Grafana (PowerShell)

If you want to retain Airflow in the same Compose project, use the following:

```powershell
$compose = @(
    "-f", "docker/docker-compose.yml",
    "-f", "docker/docker-compose.airflow.yml",
    "-f", "docker/docker-compose.prometheus.yml",
    "-f", "docker/docker-compose.grafana.yml"
)
$secret = Read-Host "Choose your local Grafana admin password" -AsSecureString
$env:GRAFANA_ADMIN_PASSWORD = [System.Net.NetworkCredential]::new("", $secret).Password
Remove-Variable secret
docker compose @compose config --quiet
docker compose @compose up -d --wait --wait-timeout 240 backend prometheus grafana
docker compose @compose ps
```

If Airflow is not part of your stack, omit its overlay line. The command starts
the three selected services (existing Streamlit/Airflow services are not
removed). If you need all defined services, omit the three service names after
the wait timeout. Keep the same Compose project name and existing volumes.

Use `$env:GRAFANA_PORT = "3001"` before startup if 3000 is occupied; change the
URL below accordingly. Grafana binds only to 127.0.0.1. Its server-side data
source uses `http://prometheus:9090` on the Docker network, regardless of any
host-facing Prometheus port override.

Open <http://127.0.0.1:3000> and sign in as **admin** with your chosen password.
Go to **Dashboards** > **Cloud Anomaly Monitoring** >
**Cloud Resource Anomaly Monitoring**. Dashboard UID: `cloud-anomaly-overview`.
You can also navigate directly to
<http://127.0.0.1:3000/d/cloud-anomaly-overview/cloud-resource-anomaly-monitoring>.

The dashboard is provisioned as read-only so the Git version stays authoritative.
To change a panel, update the dashboard JSON and test/review the change in Git.
Grafana's provider checks the mounted files every 30 seconds.

The named `grafana_state` volume persists the Grafana database (including the
admin account). The environment password initializes a new database, not an
existing account. In a later terminal, set the variable to the *current*
admin password before running the Compose overlay or smoke script. Changing
only the environment variable does not reset an already initialized account.

## Dashboard panels

| Panel | Meaning |
|---|---|
| API scrape status | Prometheus scrape success; not complete API health |
| Committed readings | Counter since API process startup; not database lifetime total |
| Drift report availability | Whether the latest report is valid for the serving model |
| Latest drift status | Low, Moderate, High, or Insufficient data; no report = no data |
| Recent predicted anomaly share | Fraction flagged anomalous over the Grafana rate interval; not model accuracy |
| Requests in progress | Current API requests |
| Drift sample rows | Observations in the latest valid report |
| Drift observation age | Seconds since observation window end; orange at 1h, red at 2h |
| HTTP request rate | Requests per second by normalized route |
| HTTP server error rate | HTTP 5xx responses per second |
| HTTP p95 latency | Approximate 95th percentile duration by route |
| Committed prediction rate | Persisted readings per second by mode and result |
| Inference p95 latency | Successful inference-stage p95 by prediction mode |
| Prediction operation failures | Inference/persistence exceptions per second by mode |

Rate panels use Grafana's `$__rate_interval` with a 15-second data source scrape
interval. Set the time window to the last 15 minutes or one hour, and generate
traffic if plots are empty. A no-traffic anomaly share is undefined, not zero.
No valid drift report is distinct from a report with insufficient samples.
High drift is a warning of distribution shift rather than proof of model
performance degradation. An authentic report can still be stale; check its age.

## Verify locally

1. Run the offline dashboard contract tests and existing regressions.

   ```powershell
   python -m pytest tests/test_grafana.py -v
   python -m pytest -q -rxX
   ```

2. Optionally add two synthetic readings in a **development/test database only**
   (skip if you already have traffic) and generate a fresh drift report:

   ```powershell
   docker compose @compose exec -T -e API_BASE_URL=http://127.0.0.1:8000 backend python -m scripts.docker_smoke
   docker compose @compose exec -T backend python -m pipelines.drift_monitor
   ```

   This deliberately writes test records using the existing smoke script; do not
   run against production data. Airflow may instead generate the drift report.
   Wait for at least two scrapes before interpreting rate panels.

3. Run the read-only Grafana verification from the host:

   ```powershell
   python -m scripts.grafana_smoke
   ```

   Expected output is a JSON object with `dashboard_uid` = `cloud-anomaly-overview`,
   `panel_queries_verified` = 14, `prometheus_data_source` = `cloud-prometheus`,
   `backend_up` = true and `fresh_ci_seed_verified` = false for normal local use.
   It requests every actual provisioned query through Grafana's Prometheus
   proxy, using a concrete 5-minute interval for the rate macro. It checks
   successful query execution, not a browser-rendered appearance; empty data
   is allowed for traffic and drift metrics. Inspect the live dashboard visually
   as well.

4. Check persistence if desired. This restarts only Grafana, preserving state:

   ```powershell
   docker compose @compose up -d --no-deps --force-recreate grafana
   python -m scripts.grafana_smoke
   ```

   For local debugging use `docker compose @compose logs --tail=100 grafana`.
   Stop only Grafana using `docker compose @compose stop grafana`. Do not run
   `down --volumes` on your development stack: that can remove prediction,
   Airflow, Prometheus and Grafana data.

## CI

The separate Grafana integration workflow uses an isolated Compose project and a
random masked admin password. It validates Compose configuration, starts the
services, seeds one two-reading batch, generates a drift report, checks Grafana's
database, provisioned dashboard and data source, and verifies the actual
Prometheus queries via the Grafana proxy. It checks the exact fresh-stack
prediction count and insufficient-data drift status, recreates only Grafana
and repeats verification. The CI job removes only its own disposable state.

## Scope and operational limits

- Existing app metrics and labels are unchanged. No added application dependency.
- Grafana dashboards show operational observations and predicted anomalies, not
  ground-truth ML accuracy, system security, host or container utilization.
- No alerts, external notifications, reverse proxy, TLS, SSO or cloud deployment
  are introduced here; production use requires access and credential controls.
- A pinned image tag is not an immutable digest; schedule image/security reviews.
- The smoke check uses currently supported legacy Grafana HTTP data source and
  dashboard endpoints; Grafana is migrating those APIs to `/apis`. Recheck their
  availability on upgrades.

References:
- [Grafana Docker installation](https://grafana.com/docs/grafana/latest/setup-grafana/installation/docker/)
- [File provisioning](https://grafana.com/docs/grafana/latest/administration/provisioning/)
- [Data source HTTP API](https://grafana.com/docs/grafana/latest/developer-resources/api-reference/http-api/api-legacy/data_source/)
