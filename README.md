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
    A[Cloud usage dataset] --> B[EDA and preprocessing notebooks]
    B --> C[Model training and evaluation notebooks]
    C --> D[Saved model and preprocessing artifacts]
    D --> E[Streamlit dashboard]
    D --> F[FastAPI prediction service]
    G[Airflow prototype] -. planned integration .-> F
    G -. planned integration .-> H[(Database)]
    F -. planned instrumentation .-> I[Prometheus / Grafana]
```

The dashboard and API currently load saved artifacts independently. Dashed connections indicate incomplete or planned integrations, not a verified deployed system.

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
| [`02_preprocessing.ipynb`](notebooks/02_preprocessing.ipynb) | Engineer features, encode categories, scale data, apply SMOTE and prepare splits |
| [`03_models.ipynb`](notebooks/03_models.ipynb) | Train and compare Random Forest, XGBoost and Isolation Forest |
| [`04_evaluation.ipynb`](notebooks/04_evaluation.ipynb) | Produce evaluation tables and visualizations |

Random Forest and XGBoost use labeled examples to classify readings. Isolation Forest detects unusual observations through an unsupervised isolation-based approach.

### Existing model results

The following are historical values stored in [`outputs/model_comparison.csv`](outputs/model_comparison.csv), not independently validated performance estimates.

| Model | Accuracy | ROC-AUC |
| --- | ---: | ---: |
| Random Forest | 99.98% | 1.0000 |
| XGBoost | 99.96% | 1.0000 |
| Isolation Forest | 41.23% | 0.1101 |

**Evaluation caveat:** the current preprocessing notebook fits transformations and applies SMOTE before splitting the data. This introduces data leakage, and the evaluation notebook contains hardcoded metrics. The reported results must not be interpreted as evidence of real-world model accuracy. An independent test set, calculated metrics and consistent anomaly scoring are planned improvements.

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

The repository includes `outputs/model_results.pkl`, `outputs/preprocessed_data.pkl` and categorical encoders. Preserve these files; they are required by the current application. Existing models were serialized with different library versions from the scaler and encoders, and XGBoost may emit serialization warnings. Loading successfully does not establish prediction correctness. Only load trusted pickle/joblib files.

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
| Model Results | Metrics, confusion matrices, ROC curves and results export |
| Live Prediction | Simulate input readings and compare predictions from the three models |

Live Prediction is an interactive demonstration, not a live connection to cloud infrastructure. Some engineered features are approximated at prediction time.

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
| GET | `/model/info` | Model information (some values are hardcoded) |
| POST | `/predict` | Single Random Forest prediction |
| POST | `/predict/batch` | Batch Random Forest predictions |

Example request body for `POST /predict` (use **Try it out** in Swagger UI):

```json
{
  "CPU_Usage": 85.5,
  "Memory_Usage": 70.2,
  "Disk_IO": 150.3,
  "Network_IO": 90.1,
  "Workload_Type": "Batch",
  "User_ID": "user_test",
  "timestamp": "2026-04-27T10:30:00"
}
```

For batch prediction, wrap an array of these objects in a JSON object with a `metrics` property. The current API accepts `Batch`, `Interactive` and `Streaming` workload values, which do not match the dataset categories. The example follows the existing API contract solely to demonstrate request formatting. Inference preprocessing is not yet aligned with training, so prediction responses should not be relied upon operationally.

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

The current suite checks API responses, basic input handling, model loading and portable filesystem paths. It does not validate end-to-end ML correctness or production readiness. The preceding stabilization test run reported 18 passing tests; local results can differ depending on environment and artifact compatibility.

## Notebook development

This section is optional for users who only want to run the application.

```bash
python -m pip install -r requirements-dev.txt
python -m jupyter notebook
```

Open notebooks in numerical order. They resolve project paths from within the repository without requiring a machine-specific working directory. Running the preprocessing or training notebooks can overwrite existing artifacts. Until the data leakage and evaluation issues are corrected, use a separate experimental branch or copy when retraining.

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
├── outputs/                    # Saved models, encoders, figures and results
├── pipelines/
│   ├── airflow_dag.py          # Prototype orchestration
│   ├── data_ingestion.py       # Reserved ingestion module
│   └── model_training.py       # Reserved training module
├── src/
│   ├── paths.py                # Shared project paths
│   ├── preprocess.py           # Existing preprocessing helper
│   ├── models.py               # Model loading
│   └── evaluate.py             # Reserved evaluation module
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
