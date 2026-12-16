# Cloud Resource Usage Anomaly Detection

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://cloud-resource-usage-anomaly-detection.streamlit.app/)

**[Try the demo](https://cloud-resource-usage-anomaly-detection.streamlit.app/)** · [Architecture](docs/architecture.md) · [Engineering guide](ENGINEERING.md) · [Test results](reports/test_metrics.csv)

When a workload spikes, which readings made the model flag it? This project scores CPU, memory, disk and network activity with a Random Forest. TreeSHAP shows how individual features moved the score toward or away from the decision threshold.

## Try it in a minute

1. Run **Web traffic** with the default values. Compare the anomaly score with the threshold.
2. Select **Heavy compute**, enable **Explain this prediction with TreeSHAP** and run again. Inspect the largest positive and negative contributions.
3. Switch to **24-minute batch**. The load rises for eight minutes, then returns to its starting level. Compare the score during recovery with the first eight minutes and download the CSV.

The public demo uses simulated readings and runs inference inside Streamlit. It saves no prediction history. The Docker application adds a FastAPI service, CSV uploads, persistent history and optional monitoring. Keep the unauthenticated API on a trusted local network.

## Demo walkthrough

### Explain one prediction

Choose **Heavy compute**, enable TreeSHAP and run the prediction. Compare the score with the threshold, then check which features raised or lowered it. Contributions are measured in percentage points.

![Heavy compute prediction with the decision threshold and TreeSHAP contributions](docs/screenshots/prediction.png)

### Follow a workload spike

Switch to **24-minute batch**. The middle eight minutes simulate heavy load. Compare the model score with the threshold during the spike and the recovery. Use **Download results** to inspect the 24 readings.

![Batch simulation showing the flagged reading count and the anomaly score over time](docs/screenshots/batch.png)

## Run the full application locally

Install Docker with Compose and run these commands from the repository root with ports 8000 and 8501 available. Start with the bundled model and leave `MODEL_REGISTRY_PATH` unset.

```shell
docker compose -f docker/docker-compose.yml up --build -d --wait --wait-timeout 240
docker compose -f docker/docker-compose.yml ps
```

Open the [dashboard](http://localhost:8501) or [interactive API documentation](http://localhost:8000/docs). To test a batch, run the smoke check below. It writes two synthetic readings to the local history and prints their request ID.

```shell
docker compose -f docker/docker-compose.yml exec -T streamlit python -m scripts.docker_smoke
```

Stop the application with `docker compose -f docker/docker-compose.yml down`. The named database volume remains available for the next run.

## How the model was evaluated

The dataset contains 14,400 readings from ten users on a single day. Readings from the same minute stay together in a chronological 70% training, 15% validation and 15% test split. Preprocessing is fitted on training data. Validation F1 determines each model’s threshold before the final test.

| Model | Precision | Recall | F1 | False alarms | Missed anomalies |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random Forest (served) | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| XGBoost | 1.0000 | 0.9942 | 0.9971 | 0 | 1 |
| Isolation Forest | 0.6667 | 0.7977 | 0.7263 | 69 | 35 |

[Recorded holdout results](reports/test_report.json) cover 2,160 readings, including 173 anomalies. **The perfect Random Forest score applies only to this split.** Label rules may be easy to learn, and the same users appear throughout the day. Future evaluation needs fresh dates and unseen users. A single API reading also has less rolling context than a sequence.

## Explore the system

| Question | Where to look |
| --- | --- |
| How do the public and local prediction paths differ? | [Architecture diagrams](docs/architecture.md) |
| How are inputs validated and predictions stored? | [API and persistence](ENGINEERING.md#fastapi-backend) |
| How are thresholds chosen? | [Threshold selection](ENGINEERING.md#threshold-optimization-and-frozen-holdout-assessment) |
| How are candidates tracked and promoted? | [MLflow](ENGINEERING.md#optional-mlflow-experiment-tracking) · [Model registry](ENGINEERING.md#local-model-version-registry-and-controlled-promotion) |
| How do I schedule training or investigate drift? | [Airflow](docs/airflow.md) · [Drift monitoring](ENGINEERING.md#data-drift-monitoring) |
| How do I observe the API and test alerts? | [Prometheus](docs/prometheus.md) · [Grafana](docs/grafana.md) · [Alert rules](docs/monitoring-alerts.md) · [Local email delivery](docs/notifications.md) |
| How do I run tests or deploy the app? | [Testing](ENGINEERING.md#testing) · [GHCR](docs/ghcr.md) · [Streamlit Community Cloud](docs/streamlit-cloud.md) |

## Project origins

This repository extends [Mihiri Karunarathne’s original project](https://github.com/mihiri-karunarathne/Cloud-Resource-Usage-Anomaly-Detection). See the [pull requests](https://github.com/KeheliyaKaushalya/Cloud-Resource-Usage-Anomaly-Detection/pulls?q=is%3Apr+is%3Amerged) for the changes in this fork.
