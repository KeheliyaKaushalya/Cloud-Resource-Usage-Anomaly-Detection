# Cloud Resource Usage Anomaly Detection

A machine learning project for identifying unusual cloud resource usage patterns from CPU utilization, memory utilization, disk I/O and network I/O. The repository combines exploratory data analysis, supervised and unsupervised anomaly detection, an interactive Streamlit dashboard and a FastAPI prediction service.

The project is currently a research and application prototype. Its existing model results and inference workflows require further validation before production use.

## Features

- Exploratory data analysis, class distribution analysis, correlation analysis and resource usage visualizations.
- Feature engineering, categorical encoding, scaling and class imbalance handling.
- Random Forest, XGBoost and Isolation Forest model experiments.
- Streamlit dashboard for dataset exploration, preprocessing summaries, model comparison and simulated single-reading predictions.
- FastAPI endpoints for single and batch Random Forest predictions, health checks and model information.
- SQLAlchemy database models for prediction history, model metrics and data quality records.
- Centralized filesystem paths, separate dependency groups and automated API, input and portability tests.
- Prototype Airflow orchestration, Docker deployment and Prometheus instrumentation.

## Architecture

```mermaid
flowchart TD
    A[Cloud usage dataset] --> B[Chronological split and fitted preprocessing]
    B --> C[Serving bundle build and validation]
    C --> D[Matched serving bundle]
    D --> E[Streamlit dashboard]
    D --> F[FastAPI prediction service]
    G[Airflow prototype] -. planned integration .-> F
    G -. planned integration .-> H[(Database)]
    F -. planned instrumentation .-> I[Prometheus / Grafana]
```

The dashboard and API load the same serving bundle and apply the same fitted preprocessing. Dashed connections indicate incomplete or planned integrations, not a verified deployed system.

## Dataset

The included dataset is [`data/cloud_dataset.csv`](data/cloud_dataset.csv). It contains 14,400 readings from 10 user IDs, recorded on July 1, 2025. Each observation contains seven input columns and one binary target column.

| Column | Description |
| --- | --- |
| `Timestamp` | Observation timestamp |
| `CPU_Usage` | CPU utilization |
| `Memory_Usage` | Memory utilization |
| `Disk_IO` | Disk I/O measurement |
| `Network_IO` | Network I/O measurement |
| `Workload_Type` | Workload category |
| `User_ID` | User identifier |
| `Anomaly_Label` | Ground-truth label: 0 = normal, 1 = anomaly |

Workload categories: `Web_Service`, `Database_Query`, `Video_Streaming`, `Crypto_Mining` and `Backup`.

| Class | Records | Share |
| --- | ---: | ---: |
| Normal | 13,143 | 91.27% |
| Anomaly | 1,257 | 8.73% |
| Total | 14,400 | 100% |

The class distribution is imbalanced. Accuracy alone is therefore insufficient to assess anomaly detection performance. Dataset provenance, I/O units and collection methodology are not documented in the repository; the dataset should not be assumed to represent production cloud traffic.

![Dataset feature distributions](notebooks/outputs/figures/feature_distributions.png)

## Machine learning workflow

| Notebook | Purpose |
| --- | --- |
| [`01_eda.ipynb`](notebooks/01_eda.ipynb) | Explore the dataset and visualize resource usage and anomalies |
| [`02_preprocessing.ipynb`](notebooks/02_preprocessing.ipynb) | Split chronologically; fit training-only transforms and apply SMOTENC to training data only |
| [`03_models.ipynb`](notebooks/03_models.ipynb) | Train and compare Random Forest, XGBoost and Isolation Forest on validation data |
| [`04_evaluation.ipynb`](notebooks/04_evaluation.ipynb) | Recompute genuine validation metrics, curves and classification reports for the serving bundle |

Random Forest and XGBoost use labeled examples to classify readings. Isolation Forest detects unusual observations through an unsupervised isolation-based approach.

### Historical model results

The following are historical values stored in [`outputs/model_comparison.csv`](outputs/model_comparison.csv), not independently validated performance estimates.

| Model | Accuracy | ROC-AUC |
| --- | ---: | ---: |
| Random Forest | 99.98% | 1.0000 |
| XGBoost | 99.96% | 1.0000 |
| Isolation Forest | 41.23% | 0.1101 |

**Evaluation caveat:** the historical results above came from a leakage-prone workflow and are not the current serving metrics. The new serving bundle is trained using chronological partitions and training-only imputation, encoding, scaling and SMOTENC. The dashboard and API calculate actual validation metrics from this bundle. The final test partition remains reserved for the frozen model and threshold. Neither validation results nor preprocessing parity establish real-world model accuracy.

## Technology stack

| Area | Technologies |
| --- | --- |
| Language | Python |
| Data processing | Pandas, NumPy, SciPy, imbalanced-learn |
| Machine learning | scikit-learn, XGBoost, joblib |
| Visualization | Matplotlib, Seaborn, Plotly |
| Application | Streamlit, FastAPI, Pydantic, Uvicorn |
| Storage | SQLAlchemy, SQLite, optional PostgreSQL |
| Experimentation and tests | Jupyter, pytest, HTTPX |
| Infrastructure prototypes | Docker Compose, Apache Airflow, Prometheus, Grafana |

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/mihiri-karunarathne/Cloud-Resource-Usage-Anomaly-Detection.git
cd Cloud-Resource-Usage-Anomaly-Detection
```

If contributing from a fork, clone your fork instead and ensure it includes the dependency and path stabilization changes documented here.

### 2. Create a virtual environment

Python 3.13 was used for the previous portability test run. Use an installed compatible interpreter rather than installing another Python version unnecessarily. The full dependency installation has not yet been verified across all supported platforms.

**Windows (PowerShell)**

```powershell
py -0p
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
python3.13 -m venv .venv
source .venv/bin/activate
```

If you already have an active project virtual environment with the required dependencies, reuse it instead.

### 3. Install runtime dependencies

Run the following commands from the repository root:

```bash
python -m pip install -r requirements.txt
python -m pip check
```

The numerical, machine learning and dashboard libraries can require substantial downloads. If a download is interrupted, retry the same command to reuse cached packages where possible.

| Dependency file | Purpose |
| --- | --- |
| `requirements.txt` | Dashboard, API and core ML runtime |
| `requirements-dev.txt` | Runtime plus Jupyter and development/testing tools |
| `requirements-airflow.txt` | Separate optional Airflow environment |

Install `requirements-dev.txt` only when notebook development or the complete development toolset is needed. Airflow is not required to run the dashboard or API.

### 4. Check existing artifacts

The application now uses the tracked `outputs/serving_bundle.pkl`, which contains all three models, their matching fitted encoder, scaler and medians, the feature contract, dependency versions and validation results. Install the pinned ML requirements; the loader checks the bundle's library versions and feature schema. Only load trusted pickle/joblib files. The older model and preprocessing files remain in the repository for historical notebook compatibility, but are no longer loaded by the API or dashboard.

To regenerate the serving bundle with the same training settings (no notebook installation required):

```bash
python -m src.build_serving_bundle
```

This is an explicit offline migration command, not automatic retraining during application startup. It does not score the final test partition. Restart the API and dashboard after rebuilding.

## Running the application

### Streamlit dashboard

```bash
python -m streamlit run app.py
```

Open <http://localhost:8501>.

| Page | Purpose |
| --- | --- |
| Project Overview | Project objectives, dataset and model overview |
| EDA | Dataset preview, distributions, correlations and feature exploration |
| Preprocessing | Existing transformation workflow and saved outputs |
| Model Results | Validation metrics, confusion matrices, ROC and precision–recall curves, CSV export |
| Live Prediction | Simulate input readings and compare predictions from the three models |

Live Prediction is an interactive demonstration, not a live connection to cloud infrastructure. Choose a dataset timestamp for the simulated reading. The shared feature adapter computes ratios, hour, day of week and single-reading rolling statistics, then uses the same training-fitted encoder and numerical scaler as the API. No preceding readings are available, so rolling means equal the current values and rolling standard deviation is zero. The models are experimental and not validated for operational decisions.

### FastAPI backend

In a separate terminal, activate the same virtual environment and run from the repository root:

```bash
python -m uvicorn backend.api:app --reload
```

Open the interactive API documentation at <http://localhost:8000/docs> or the health endpoint at <http://localhost:8000/health>.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/` | Service information |
| GET | `/health` | Basic service health response |
| GET | `/model/info` | Model information, fitted workload categories and labeled validation metrics (final test metrics pending) |
| POST | `/predict` | Single Random Forest prediction |
| POST | `/predict/batch` | Batch Random Forest predictions |

Example request body for `POST /predict` (use **Try it out** in Swagger UI):

```json
{
  "CPU_Usage": 85.5,
  "Memory_Usage": 70.2,
  "Disk_IO": 150.3,
  "Network_IO": 90.1,
  "Workload_Type": "Web_Service",
  "User_ID": "user_1",
  "timestamp": "2026-04-27T10:30:00"
}
```

For batch prediction, wrap an array of these objects in a JSON object with a `metrics` property. The API accepts the five workload categories learned from training (listed above). The old `Batch`, `Interactive` and `Streaming` categories are no longer accepted. New user IDs are encoded as -1 without refitting; this permits inference, but unseen-user accuracy has not been validated. All serving paths use five-reading rolling windows per user over the supplied readings; no history persists across requests. Batch results are returned in original request order. `GET /model/info` exposes the accepted workload types and reports validation metrics separately and leaves final `performance` as `null`.

### Optional database initialization

```bash
python -m backend.database
```

By default, this creates `anomaly_db.sqlite3` in the repository root. Set `DATABASE_URL` to use an existing database such as PostgreSQL instead. Database tables are defined, but API prediction persistence is not yet integrated. The generated local database must not be committed.

## Testing

With the runtime requirements installed, install the minimal additional test dependencies:

```bash
python -m pip install pytest httpx
python -m pytest -v
```

For notebook development and optional coverage tooling, use `requirements-dev.txt` instead.

The suite checks API responses, input handling, model loading, portable paths, leakage-safe preprocessing and shared feature calculations. Invalid timestamp and empty batch handling remain strict expected failures; batch ordering is now fixed. Tests do not establish model accuracy or production readiness.

## Notebook development

This section is optional for users who only want to run the application.

```bash
python -m pip install -r requirements-dev.txt
python -m jupyter notebook
```

Run `02_preprocessing.ipynb` then `03_models.ipynb` for the leakage-free experiment. They resolve project paths from within the repository and write only experimental artifacts to `outputs/leakage_free/` (ignored by Git). Notebook runs do not replace the serving bundle; use the explicit build command above. Run `04_evaluation.ipynb` to evaluate the current serving bundle (not the independent experimental notebook artifacts). The new split uses 70%/15%/15% of distinct timestamps, keeping all readings from the same minute together; rolling windows reset at partition boundaries and are calculated per user. Only the training partition is resampled.

## Reproducible validation evaluation

```bash
python -m src.evaluate
```

This command verifies the dataset fingerprint, applies the saved fitted transformations to the chronological validation partition, and recomputes predictions without fitting models or selecting thresholds. It writes `validation_metrics.csv` and `validation_report.json` under the ignored `outputs/leakage_free/evaluation/` directory. The JSON contains per-class classification reports, confusion matrices, ROC and precision–recall curve coordinates and provenance (dataset fingerprint, validation split, library versions, default model decision rules). The dashboard and `/model/info` use the same metric functions on the saved validation predictions.

Accuracy, balanced accuracy, precision, recall, F1, specificity, false positive and false negative rates, ROC-AUC, trapezoidal PR-AUC and average precision are calculated directly from labels and predictions or continuous anomaly scores. PR-AUC and average precision are distinct summaries. The Isolation Forest score is the negative decision function (higher is more anomalous), not a calibrated probability. Confusion matrix order is normal then anomaly. Undefined positive-class precision/F1 from no predicted positives are zero; evaluation with only one actual class is rejected. Validation prevalence is the precision–recall reference baseline.

The evaluation uses the models' existing default decisions. Do not use these metrics as final test performance; model selection, Isolation Forest improvements and threshold optimization are still pending. The dataset covers a single day and validation uses a supplied sequence of readings, whereas a single API request without history may behave differently.

## Shared feature engineering

`src/feature_engineering.py` defines the common ordered 13-feature schema, resource ratios, time features and rolling statistics. Both timestamp spellings (`Timestamp` and `timestamp`) are supported, but callers must provide exactly one. The function is stateless: it uses only the supplied readings and returns rows in chronological order with their original indices.

Training, FastAPI and Streamlit now use `TRAINING_PROFILE`: five-reading causal rolling windows per user and ratio epsilon `1e-5`. `src/preprocess.py` applies the same training-fitted medians, ordinal encoder and numerical-only scaler in both training and inference. Unknown category codes are -1; API workload validation intentionally rejects unsupported workload values before transformation. No fitting or resampling happens at inference time. Single readings lack history, so rolling means use the current observation and rolling standard deviation is zero. Legacy profiles are retained only as historical definitions, not used for active serving.

The bundle stores a dataset fingerprint (line-ending normalized), library versions and the ordered feature contract. It is a matched artifact, not yet a full model registry. The old artifacts and their inconsistent serialized library versions are preserved for historical reference.

## Repository structure

```text
Cloud-Resource-Usage-Anomaly-Detection/
├── app.py                     # Streamlit dashboard
├── backend/
│   ├── api.py                  # FastAPI endpoints and inference
│   ├── config.py               # Reserved configuration module
│   ├── database.py             # SQLAlchemy models and initialization
│   └── monitoring.py           # Prometheus metric helpers
├── data/
│   └── cloud_dataset.csv
├── notebooks/                  # EDA, preprocessing, training, evaluation
│   └── outputs/                # Notebook figures and results
├── outputs/                    # Matched serving bundle and historical artifacts
├── pipelines/
│   ├── airflow_dag.py          # Prototype orchestration
│   ├── data_ingestion.py       # Reserved ingestion module
│   └── model_training.py       # Reserved training module
├── src/
│   ├── paths.py                # Shared project paths
│   ├── feature_engineering.py  # Shared feature schema and calculation profiles
│   ├── preprocess.py           # Shared fitted transformations
│   ├── training_preprocessing.py # Leakage-safe offline preprocessing
│   ├── models.py               # Matched model bundle loading
│   ├── build_serving_bundle.py  # Explicit artifact migration
│   └── evaluate.py             # Validation metrics and report export
├── tests/                      # API, input and portability tests
├── docker/                     # Prototype deployment configuration
├── report/                     # Project report
├── requirements.txt
├── requirements-dev.txt
├── requirements-airflow.txt
└── README.md
```

## Deployment and configuration status

The repository contains a Dockerfile and Compose configuration for the API, dashboard, PostgreSQL, Airflow, Prometheus and Grafana. The deployment has not been verified end to end. Container startup commands, service dependencies, orchestration configuration and monitoring integration require further work. Local execution is recommended at this stage.

Airflow should be installed separately using [official installation constraints](https://airflow.apache.org/docs/apache-airflow/stable/installation/installing-from-pypi.html) matching the selected Airflow and Python versions. The DAG contains example infrastructure configuration and is not ready for a real cloud deployment.

| Environment variable | Purpose |
| --- | --- |
| `DATABASE_URL` | Optional SQLAlchemy database connection URL |
| `METRICS_WORK_DIR` | Optional shared writable directory for temporary Airflow metric files |

Do not commit real cloud credentials, database passwords, webhooks, local environment files or virtual environments. The API currently has no authentication and should not be exposed publicly as configured.

## Development roadmap

- **Project stabilization:** strengthen automated tests and add continuous integration.
- **ML correctness:** eliminate leakage, unify training and inference transformations, calculate evaluation metrics, improve Isolation Forest and optimize thresholds.
- **Application engineering:** automate training, refactor the API, improve validation, integrate storage and connect the dashboard to the API.
- **Advanced ML:** hyperparameter tuning, SHAP explanations, experiment tracking, model versioning and drift detection.
- **Deployment and MLOps:** complete Docker and Airflow integration, monitoring, anomaly notifications and integration/load testing.

## Contributing

Create focused changes on a separate branch, run the relevant tests, and review the diff before committing. Keep generated caches, secrets and virtual environments out of version control. Do not remove required model artifacts or the dataset unless the replacement workflow is documented and tested.

Submit a pull request against the original repository's default branch with a summary of the change, verification steps and any known limitations.
