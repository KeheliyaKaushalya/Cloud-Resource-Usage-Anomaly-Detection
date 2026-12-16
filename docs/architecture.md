# Architecture and model lifecycle

[Project overview](../README.md) · [Engineering guide](../ENGINEERING.md)

## 1. Where a prediction runs

```mermaid
flowchart TB
  subgraph publicDemo["Streamlit Community Cloud"]
    A["cloud_demo.py · simulated inputs"] --> B["In-process PredictionService"]
    B --> C["Score, TreeSHAP or batch CSV"]
  end
  subgraph localStack["Local Docker Compose"]
    D["app.py · Streamlit"] -->|HTTP| E["FastAPI · validation"]
    E --> F["PredictionService"]
    F --> G["Transactional repository"]
    G --> H[("SQLite history")]
    H -->|History queries| E
  end
  I["Tracked serving bundle"] --> B
  I -->|Default| F
  J["Promoted registry snapshot"] -.->|Optional at startup| F
```

Both paths reuse the fitted preprocessing and the Random Forest decision rule. The public demo loads the tracked bundle directly. The API pins one snapshot at startup. A registry promotion requires restarting the service to pick up the change. The local dashboard’s offline comparison reads the research bundle separately.

For a successful prediction the API commits the request and its rows before returning the request ID. Use the ID to inspect history. An interrupted response may follow a successful commit, so check history before retrying a write.

## 2. How evaluation stays separate from model selection

```mermaid
flowchart TD
  A["Labeled CSV · group by timestamp"] --> B["First 70% · training"]
  A --> C["Next 15% · validation"]
  A --> D["Final 15% · holdout"]
  B --> E["Fit transforms and candidate models"]
  E --> F["Score validation with fitted transforms"]
  C --> F
  F --> G["Choose thresholds and freeze decisions"]
  G --> H["Explicit final assessment"]
  D --> H
  H --> I["Recorded metrics and fingerprints"]
  G --> J["Candidate review"]
  J -->|Manual approval| K["Registry promotion"]
```

Each split starts with fresh per-user rolling windows. Only training data is eligible for resampling. A single reading has no previous observations, so its rolling mean equals the reading and its rolling standard deviation is zero. The API never uses stored prediction history to fill that window.

The final assessment shown here documents the original frozen evaluation. The scheduled candidate pipeline does not reopen the holdout. New model selection needs independent future evaluation data. MLflow can record candidate evidence without changing the serving model.

## 3. How a drift warning reaches the operator

```mermaid
flowchart TD
  A[("API prediction events")] --> B["Airflow · hourly drift check"]
  C["Reference distributions"] --> B
  B --> D["Report for active bundle"]
  D --> E["FastAPI /metrics"]
  E -->|Scraped every 15 seconds| F["Prometheus"]
  F --> G["Grafana"]
  F -->|Firing alerts| H["Alertmanager"]
  H --> I["Mailpit · local inbox"]
```

The [Airflow DAGs](airflow.md) start paused. Once enabled, the drift task checks the serving fingerprint and examines the trailing 24 hours. It compares feature distributions against the original training reference and prediction scores against validation scores. The candidate training DAG runs separately on Sundays at 02:00 UTC.

A valid report can say there are too few rows. A fresh high-drift report can trigger **CloudHighDrift** after five minutes of repeated evaluation. That can be a single report observed many times. Check the report age, sample size, model identity and recent test traffic before deciding to retrain. Drift alone cannot establish a drop in accuracy.

Grafana queries Prometheus. Alert delivery works independently of Grafana. The [notification overlay](notifications.md) keeps messages in Mailpit. External email delivery requires separate configuration.

## Release boundaries

Pull requests exercise the application image. Publishing to GHCR is opt-in by default and verifies the registry digest. The published image can run the dashboard and API using different startup commands. Community Cloud deploys the Python entry point from GitHub independently. Publishing an image does not change the hosted demo.
