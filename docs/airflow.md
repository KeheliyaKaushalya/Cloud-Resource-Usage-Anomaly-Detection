# Local Airflow orchestration

Replaces the prototype DAG in `pipelines/airflow_dag.py`. No placeholder AWS
credentials, duplicate database writes, or Slack webhooks are used.

| DAG | Schedule (UTC) | Steps |
| --- | --- | --- |
| `cloud_candidate_training` | Sunday 02:00 | Validate and train the same labeled CSV snapshot; verify candidate checksums and provenance; optionally import into MLflow |
| `cloud_data_drift` | Hourly | Check API fingerprint; monitor trailing 24 hours of persisted predictions; check fingerprint again; publish report |

Both DAGs are initially paused, disable catchup, and allow one active run per DAG.
Unpause to schedule or manually trigger (a paused DAG queues triggers). No automatic
retries create duplicate candidates or MLflow imports. Clearing a completed training
or tracking task can create duplicates; rerun only the failed task as appropriate.
Training reads the dataset baked into the image, never scores the archived test set,
registers, promotes, or replaces the serving model. Rebuild to change the trusted
labeled dataset. Live prediction history is not labeled training data.
Drift is based on actual execution time, not the Airflow logical date; backfill does
not reconstruct history. High drift and insufficient data are successful monitoring
outcomes, not task failures. If registry and API fingerprints differ, monitoring
fails without publishing a report. Restart the API after promotion. Alerting is later.

## Start on Windows (PowerShell)

Prerequisite: working Linux Docker Desktop and verified Phase 5 Step 1 deployment.
No Airflow install in `.venv-step2`. Stop local processes occupying 8000, 8501 or 8080.
From the repository root:

```powershell
$compose = @('-f','docker/docker-compose.yml','-f','docker/docker-compose.airflow.yml')
docker compose @compose config --quiet
docker compose @compose up --build -d
docker compose @compose ps
docker compose @compose logs --tail=100 airflow
```

The official `apache/airflow:3.2.2-python3.13` image runs Airflow; a separate
`/opt/ml-venv` uses application dependency pins. Standalone runs the scheduler,
DAG processor, API server and triggerer with a development SQLite metadata database.
The UI is bound only to localhost:8080. Set `$env:AIRFLOW_PORT = '8081'` if occupied.
Both services accessing application state use UID 10001.

Open http://127.0.0.1:8080. Login as `admin`; retrieve the generated password locally
(do not commit or share it):

```powershell
docker compose @compose exec -T airflow cat /opt/airflow/state/simple_auth_manager_passwords.json.generated
docker compose @compose exec -T airflow airflow dags list
docker compose @compose exec -T airflow airflow dags list-import-errors --local --output json
```

Expected two DAGs and no import errors. Unpause and trigger `cloud_data_drift` in
UI; inspect task logs. Fewer than 100 matching events gives `insufficient_data`.
Unpause and trigger `cloud_candidate_training`, then inspect its three tasks.
Unpausing activates schedules; pause again if only testing manually.

```powershell
docker compose @compose exec -T backend ls -l /app/outputs/leakage_free/training_runs
docker compose @compose exec -T backend ls -l /app/outputs/leakage_free/drift_reports
Invoke-RestMethod http://127.0.0.1:8000/model/info
```

Candidate manifest and validation-only metrics reside in shared `app_state`.
Airflow metadata, logs and login state use separate `airflow_state`. The Windows
host database is not automatically imported. Candidate promotion stays manual.

## Optional MLflow

Default tracking task verifies the candidate and logs `Tracking disabled; local
candidate retained`. To opt in, configure an existing trusted reachable MLflow server:

```powershell
$env:AIRFLOW_ENABLE_MLFLOW = '1'
$env:MLFLOW_TRACKING_URI = 'http://host.docker.internal:5000'
docker compose @compose up --build -d airflow
```

The URI example assumes a server already running and reachable on the Windows host;
configure the server and firewall appropriately, without public exposure. No tracker
server starts here. The optional build uses `requirements-mlflow.txt` in the isolated
ML environment. Tracking uploads the bundle and validation artifacts, not raw CSV.
A failed import preserves the candidate; clear only the failed tracking task after
repairing the tracker. Repeated successful imports can create duplicate MLflow runs.

## Stop and verify

```powershell
docker compose @compose stop airflow
docker compose @compose up -d airflow
python -m pytest tests/test_airflow_tasks.py -q
python -m pytest tests -q -rxX
```

Use both Compose files consistently. `docker compose @compose down` preserves both
volumes. Never use `down --volumes` unless deleting application predictions, reports,
candidates, registry, Airflow history and credentials is intended. Schedules run only
while the service is running. The standalone setup is not production-hardened;
retention, backups, distributed workers, cloud ingestion and alerts are not included.

Python tests exercise task contracts and isolated real artifacts, not the Airflow
runtime. The separate `Airflow integration` CI workflow builds the image, checks
imports, runs both DAGs with `airflow dags test`, and verifies persisted outputs.
Ongoing scheduling and the optional remote MLflow connection need manual verification.

References: [Airflow 3.2.2](https://airflow.apache.org/docs/apache-airflow/3.2.2/),
[CLI](https://airflow.apache.org/docs/apache-airflow/3.2.2/cli-and-env-variables-ref.html),
[Docker runtime UID/GID](https://airflow.apache.org/docs/docker-stack/entrypoint.html).
