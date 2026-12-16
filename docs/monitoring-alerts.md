# Monitoring alerts

The Prometheus Compose overlay loads monitoring/rules/cloud-alerts.yml automatically.
It evaluates every 15 seconds for the existing single-backend deployment.
Use http://127.0.0.1:9090/alerts to inspect pending and firing alerts.
No external receiver or account is configured. Prometheus must be running to detect outages.
Grafana and Airflow can remain stopped during rule tests. Scheduled report refresh requires Airflow.

## Local checks from the repository root (PowerShell)

    $alerts = @("-f","docker/docker-compose.yml","-f","docker/docker-compose.prometheus.yml")
    docker compose @alerts config --quiet
    docker compose @alerts run --rm --no-deps --entrypoint /bin/promtool prometheus check config /etc/prometheus/prometheus.yml
    docker compose @alerts run --rm --no-deps -v "${PWD}/monitoring:/work:ro" -w /work/tests --entrypoint /bin/promtool prometheus test rules cloud-alerts.test.yml
    docker compose @alerts up -d --no-deps --force-recreate prometheus
    python -m scripts.alerts_smoke
    python -m pytest -q -rxX

Keep the existing backend running. Recreating Prometheus briefly interrupts scraping and preserves
its named volume. The two-file selection may list other services as orphans. Leave them in place.
If using a custom Compose project name, keep it unchanged. The smoke check honors PROMETHEUS_PORT.
It checks evaluation health and prints each state. A firing rule may be working correctly.
The separate CI workflow intentionally starts only Prometheus to verify a real outage alert.
It uses an isolated disposable project and deletes only its CI volumes.

## Initial thresholds and response

| Alert | Condition and hold | Response |
|---|---|---|
| CloudBackendDown | Scrape failed or target absent for 1 minute | Inspect /targets, backend health and Docker networking. |
| CloudHighServerErrors | Over 5% HTTP 5xx for 2 minutes | Inspect failing routes and recent deployments. Health requests are excluded. |
| CloudSlowInference | Successful inference p95 above 1 second for 2 minutes | Compare batch and single requests, preprocessing and explanation overhead. |
| CloudHighDrift | Valid high report at most 2 hours old for 5 minutes | Check synthetic data and feature changes before considering retraining. |
| CloudStaleDriftReport | Observation window ended over 2 hours ago for 5 minutes | Inspect cloud_data_drift runs and clock alignment. |
| CloudDriftReportUnavailable | Missing metric or invalid/unavailable report for 10 minutes while reachable | Check shared volume and model fingerprint, then generate a new report. |

HTTP and inference rules require an estimated 20 or more events in their rolling five-minute
windows. Inference is measured per successful operation across modes. Low traffic may mask
issues. Tune thresholds and test fixtures together as workload baselines emerge.
An insufficient-data report is valid. Holding a high state for five minutes can occur with
one report across repeated scrapes. It does not imply five independent high reports.
High drift alone does not establish model accuracy loss. No automatic model changes occur.

To generate a fresh report from existing readings without submitting predictions:

    docker compose @alerts exec -T backend python -m pipelines.drift_monitor

For changes to rule contents rerun the rule tests and recreate Prometheus as above.
To disable these rules, revert the rule_files block and rules mount together, then recreate
Prometheus. Do not delete your application or monitoring volumes.
