# Cloud Resource Usage Anomaly Detection

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://cloud-resource-usage-anomaly-detection.streamlit.app/)

**[Try the live demo](https://cloud-resource-usage-anomaly-detection.streamlit.app/)**
Compare web traffic with a heavy compute workload, then enable TreeSHAP to see which features changed the Random Forest score. Switch to the 24-minute batch to explore a simulated spike and download the results as CSV.

The hosted demo uses synthetic readings and runs inference directly in Streamlit. It saves no prediction history. The full dashboard uses FastAPI and supports persistent history.

A machine learning project for identifying unusual cloud resource usage patterns from CPU utilization, memory utilization, disk I/O and network I/O. The repository combines exploratory data analysis, supervised and unsupervised anomaly detection, an interactive Streamlit dashboard and a FastAPI prediction service.

The project is currently a research and application prototype. Its existing model results and inference workflows require further validation before production use.

## Features

- Exploratory data analysis, class distribution analysis, correlation analysis and resource usage visualizations.
- Feature engineering, categorical encoding, scaling and class imbalance handling.
- Random Forest, XGBoost and Isolation Forest model experiments.
- Streamlit dashboard for dataset exploration, preprocessing summaries, model comparison and simulated single-reading predictions through FastAPI and persisted prediction history.
- FastAPI endpoints for single and batch Random Forest predictions, health checks and model information.
- SQLAlchemy prediction history with transactional persistence, plus legacy model metrics and data quality tables.
- Centralized filesystem paths, separate dependency groups and automated API, input and portability tests.
- Docker Compose application deployment, with prototype Airflow orchestration and Prometheus instrumentation.

## Architecture

```mermaid
flowchart TD
    A[Cloud usage dataset] --> B[Chronological split and fitted preprocessing]
    B --> C[Serving bundle build and validation]
    C --> D[Matched serving bundle]
    D --> E[Streamlit offline model comparison]
    J[Streamlit live prediction and history] --> F
    D --> F[FastAPI prediction service]
    G[Airflow prototype] -. planned integration .-> F
    F --> H[(Prediction history database)]
    G -. planned integration .-> H
    F -. planned instrumentation .-> I[Prometheus / Grafana]
```

Live predictions and history are served by FastAPI; only the offline Model Results page reads the local research bundle. Dashed connections indicate incomplete or planned integrations, not a verified deployed system.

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

Random Forest and XGBoost use labeled examples to classify readings. Isolation Forest detects unusual observations by fitting an unsupervised estimator on known-normal training observations (label-assisted novelty detection).

### Historical model results

The following are historical values stored in [`outputs/model_comparison.csv`](outputs/model_comparison.csv), not independently validated performance estimates.

| Model | Accuracy | ROC-AUC |
| --- | ---: | ---: |
| Random Forest | 99.98% | 1.0000 |
| XGBoost | 99.96% | 1.0000 |
| Isolation Forest | 41.23% | 0.1101 |

**Evaluation caveat:** the historical results above came from a leakage-prone workflow and are not the current serving metrics. The new serving bundle is trained using chronological partitions and training-only imputation, encoding, scaling and SMOTENC. The dashboard and API calculate actual validation metrics from this bundle. The final test partition was assessed only after freezing the three serving models and their validation-selected thresholds (see the final assessment below). These results do not establish real-world model accuracy.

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
| Deployment | Docker Compose (API and dashboard) |
| Infrastructure prototypes | Apache Airflow, Prometheus, Grafana |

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

The application now uses the tracked `outputs/serving_bundle.pkl`, which contains all three models, their matching fitted encoder, scaler and medians, the feature contract, dependency versions, validation results and the frozen decision threshold policy. Install the pinned ML requirements; the loader checks the bundle's library versions and feature schema. Only load trusted pickle/joblib files. The older model and preprocessing files remain in the repository for historical notebook compatibility, but are no longer loaded by the API or dashboard.

To regenerate the serving bundle with the same training settings (no notebook installation required):

```bash
python -m src.build_serving_bundle
```

This legacy command explicitly replaces the active artifact, which invalidates the association with the archived test report unless its exact artifact hash matches. Prefer isolated candidate training below. Restart the API and dashboard after any deliberate artifact replacement.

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
| Live Prediction | Submit a simulated reading to the active FastAPI model and see the committed request ID |
| Prediction History | Filter, page through and inspect committed prediction records |

Live Prediction is an interactive demonstration, not a live connection to cloud infrastructure. Start FastAPI in a separate terminal before using Live Prediction or Prediction History. The dashboard uses `dashboard/api_client.py` for HTTP requests; it does not perform local inference or write directly to SQLite. FastAPI currently serves Random Forest. XGBoost and Isolation Forest remain in the offline Model Results comparison, which reads the local research artifact and does not claim to identify the running backend version. No unvalidated ensemble vote is shown in live prediction.

Set `API_BASE_URL` in the **dashboard process environment** if the API uses a different origin (default `http://127.0.0.1:8000`). For example, in PowerShell:

```powershell
$env:API_BASE_URL = "http://127.0.0.1:8000"
python -m streamlit run app.py
```

The API client uses bounded connect/read timeouts, rejects incompatible responses and never automatically retries a prediction POST. After a timeout or ambiguous failure, check history before submitting again: the server might already have committed the prediction. Successful submissions require the `X-Prediction-Request-ID` header. Changing widgets does not submit predictions; use the form button explicitly. History uses the backend's cursor pagination and filters; page counts are not global totals. Use Search / refresh to fetch the latest records, and the detail lookup to inspect model provenance and raw readings. Previously loaded results are labeled as such. The API remains unauthenticated; use only trusted local/private deployments. CSV prediction and export are a separate step.

Single readings lack preceding rolling history; rolling means equal the current observation and rolling standard deviation is zero. The models are experimental and not validated for operational decisions.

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
| GET | `/model/info` | Model information, fitted workload categories and labeled validation metrics and the active decision threshold (final test report is offline) |
| POST | `/predict` | Single Random Forest prediction |
| POST | `/predict/batch` | Batch Random Forest predictions |
| GET | `/predictions` | Paginated persisted prediction history |
| GET | `/predictions/{prediction_id}` | One persisted prediction |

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

For batch prediction, wrap an array of these objects in a JSON object with a `metrics` property. The API accepts the five workload categories learned from training (listed above). The old `Batch`, `Interactive` and `Streaming` categories are no longer accepted. New user IDs are encoded as -1 without refitting; this permits inference, but unseen-user accuracy has not been validated. All serving paths use five-reading rolling windows per user over the supplied readings; no rolling feature history is carried across requests. Batch results are returned in original request order. `GET /model/info` exposes the accepted workload types and reports validation metrics separately and leaves `performance` as `null` because the endpoint exposes validation metrics only. Both prediction endpoints return `decision_threshold` and use `score >= threshold`. `confidence` is the model probability estimate assigned to the returned class (not a calibrated confidence measure); it may be below 0.5 if the tuned boundary differs from 0.5.

#### Backend architecture and lifecycle

`backend.api:app` remains the Uvicorn entry point. `create_app()` composes the
application and initializes one `PredictionService` per FastAPI lifespan. Importing
the app or request schemas does not deserialize model artifacts. Startup fails if
the trusted serving bundle is missing or incompatible; successful startup reuses
the fitted model, preprocessing and validation metadata until shutdown. Restart
the application after a deliberate artifact replacement.

- `backend/schemas.py` defines validated HTTP request and response contracts, including typed batch responses and documented limits.
- `backend/routes.py` maps HTTP requests to service calls, checks workload categories against the loaded model and rejects duplicate user/timestamp pairs. Static request validation runs first; model-dependent errors retain their single/batch 422 field locations.
- `backend/errors.py` centralizes safe HTTP error responses and internal exception logging.
- `backend/config.py` defines safety limits and the explicit browser CORS allowlist.
- `backend/dependencies.py` retrieves the application-owned service and repository from request state.
- `backend/prediction_service.py` shares scoring between single and batch inference, preserves request order and exposes model metadata without importing FastAPI.

CPU-bound prediction handlers are synchronous, allowing FastAPI to dispatch them to
its worker thread pool. This is not a measured throughput improvement. Each server
process loads its own bundle. Stored prediction records are not reused as rolling feature history.
Tests can create independent apps with `create_app(service_factory=...)` instead of
mutating module-level model globals. Use `TestClient` as a context manager to run
the lifespan. Existing endpoint paths, successful JSON fields and decision policy are unchanged.

#### Request validation and error handling

- CPU and memory percentages must be finite JSON numbers from 0 through 100.
- Disk and network I/O must be finite JSON numbers from 0 through `1e12` (inclusive). The upper bound is a generous numerical safety guard, not a calibrated physical capacity limit. Negative readings, numeric strings, booleans and NaN/infinity are rejected.
- Identifiers must be strings of 1–128 characters after trimming, without embedded control characters or invalid Unicode. Workloads must belong to the fitted encoder's accepted categories; new users still receive the unknown-user code. Unexpected JSON fields are rejected.
- `timestamp` requires a full ISO 8601 date and time with seconds, optional fractional seconds (up to six digits) and optional `Z` or numeric offset. A space separator is also accepted. Naive timestamps are interpreted as UTC; offset-aware values are converted to UTC before extracting hour and weekday. The training dataset's naive clock is unchanged; its original timezone is not documented. Timestamps must fit pandas' nanosecond range.
- Batches must contain 1–1,000 readings. Two readings for the same trimmed user ID and normalized instant are ambiguous and rejected. Different users can share a timestamp. The entire batch is validated before inference; invalid batches produce no partial results.
- Invalid bodies and fields return HTTP 422 with a stable `code` and field locations. The validation response omits raw input values and exception context. For example:

```json
{
  "code": "validation_error",
  "detail": [
    {"loc": ["body", "timestamp"], "msg": "Value error, invalid or out-of-range timestamp", "type": "value_error"}
  ]
}
```

Unexpected inference/application errors are logged server-side and return HTTP 500 with `{"code": "internal_error", "detail": "Internal server error"}` rather than exception details. Invalid model probabilities or score counts fail safely. HTTP 404 and 405 also have a stable `code` and preserve the HTTP status and protocol headers. FastAPI's OpenAPI schema documents the prediction error response contracts and input limits. Framework-level CORS preflight failures retain their normal HTTP behavior.

Browser cross-origin access defaults to `http://localhost:8501` and `http://127.0.0.1:8501`. Set `API_CORS_ORIGINS` to a comma-separated list of explicit origins before startup to allow another browser frontend. An empty value disables cross-origin access; wildcard origins are rejected and cross-origin credentials are disabled. For example, in PowerShell:

```powershell
$env:API_CORS_ORIGINS = "http://localhost:8501,http://localhost:3000"
python -m uvicorn backend.api:app --reload
```

Successful response fields and the trained model/threshold are unchanged. The stricter HTTP input rules intentionally reject some requests previously accepted; offline training data and preprocessing are unchanged. The historical dataset contains negative values and out-of-range CPU readings; the API validation is not retroactive data cleaning. The API has no authentication, rate limiting, request-byte limit or production gateway, and CORS is not an access-control mechanism for non-browser clients. Do not expose it publicly as configured.

### Prediction persistence and history

API startup initializes a persistent SQLite database at `anomaly_db.sqlite3` in the
repository root, regardless of the working directory. No separate server or manual
initialization is needed. The existing `python -m backend.database` command is still
available for manual initialization. `DATABASE_URL` can select a different database;
SQLite file-backed operation is tested. PostgreSQL configuration is supported by the
existing SQLAlchemy driver dependency but has not been integration-tested here. For
example, to use another SQLite file (create its parent directory first):

```powershell
$env:DATABASE_URL = "sqlite:///D:/Projects/local-history.sqlite3"
python -m uvicorn backend.api:app --reload
```

Keep local database files and sidecars out of Git. The default filename is already
ignored; custom locations should be outside the repository or explicitly ignored.
The API rejects in-memory SQLite because history must persist and sessions run in
worker threads. The app owns the engine and session factory for its lifespan; each
repository operation opens and closes a separate session. Startup fails if schema
initialization fails, and shutdown disposes the engine. `/health` is a liveness
endpoint, not a continuous database readiness probe.

`backend/prediction_repository.py` persists one `prediction_events` row per input
reading and provides bounded history queries. This new table leaves the original
`predictions`, `model_metrics`, and `data_quality` tables intact. Legacy rows are not
backfilled because their input timestamps and decision thresholds are unknown.
No automatic migrations of existing table schemas are attempted.

Each stored event includes the normalized input timestamp and the UTC recording
instant, raw validated readings, user/workload identifiers, prediction, anomaly
probability, confidence, threshold, model name and SHA-256 of the exact serving bundle
loaded at startup. Custom/injected services without a known artifact hash store null.
The generated request ID groups batch rows; `request_index` is the original zero-based
request index. Results are validated before persistence. A single database transaction
commits all rows for a request, or rolls back on failure. Invalid requests and failed
inference do not write records. If the database write fails, the API returns a sanitized
500, not a successful prediction. No automatic retries or idempotency guarantees are
provided; submitting the same reading in separate requests intentionally creates separate
events. Existing successful prediction JSON is unchanged; both POST endpoints add an
`X-Prediction-Request-ID` response header after commit.

History endpoints (try in Swagger UI or use the following URLs):

- `GET /predictions?limit=50` — newest event IDs first, with `items` and `next_before_id`.
- `GET /predictions?limit=10&prediction=1&user_id=user_1` — anomaly and/or user filters.
- `GET /predictions?request_id=<X-Prediction-Request-ID>` — group results from one POST.
- `GET /predictions?limit=10&before_id=<next_before_id>` — next page, retaining any filters.
- `GET /predictions/{prediction_id}` — fetch one event, or 404 if absent.

History page sizes are 1–100 (default 50). The cursor is exclusive; null means no more
rows at query time. ID order is insertion order rather than source timestamp order.
History timestamps serialize as UTC, and batch rows can be reconstructed in request order
using `request_index`. The repository uses indexed, parameterized queries.

The database is an inference audit history, not a feature store; it does not change
model inputs, rolling windows or thresholds. Streamlit live predictions now reach FastAPI and are stored through this repository; offline Model Results does not generate prediction events. The prototype
Airflow store task is not integrated with this history yet. No retention/deletion,
user authorization, public deployment controls or backup policy have been added.
History contains user identifiers and raw telemetry; run the API locally and do not
expose it publicly. Keep the database private and define retention before production use.

## Testing

With the runtime requirements installed, install the minimal additional test dependencies:

```bash
python -m pip install pytest httpx
python -m pytest -v
```

For notebook development and optional coverage tooling, use `requirements-dev.txt` instead.

The suite checks API responses, input handling, model loading, portable paths, leakage-safe preprocessing and shared feature calculations. Invalid timestamps and empty batches are now rejected with 422, batch ordering is fixed, and no expected failures remain. The HTTP hardening suite covers numeric limits, malformed JSON, timestamp normalization, identifier validation, batch bounds, duplicate readings, error sanitization and CORS. Persistence tests use isolated temporary SQLite files, including transaction rollback, restart durability, request grouping, cursor pagination, legacy-table preservation and real-model artifact provenance. They never write to the configured application database. Tests do not establish model accuracy or production readiness.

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

This command verifies the dataset fingerprint, applies the saved fitted transformations to the chronological validation partition, and recomputes predictions without fitting models or selecting thresholds. It writes `validation_metrics.csv` and `validation_report.json` under the ignored `outputs/leakage_free/evaluation/` directory. The JSON contains per-class classification reports, confusion matrices, ROC and precision–recall curve coordinates and provenance (dataset fingerprint, validation split, library versions, frozen decision rules and bundle fingerprint). The dashboard and `/model/info` use the same metric functions on the saved validation predictions.

Accuracy, balanced accuracy, precision, recall, F1, specificity, false positive and false negative rates, ROC-AUC, trapezoidal PR-AUC and average precision are calculated directly from labels and predictions or continuous anomaly scores. PR-AUC and average precision are distinct summaries. The Isolation Forest score is the negative decision function (higher is more anomalous), not a calibrated probability. Confusion matrix order is normal then anomaly. Undefined positive-class precision/F1 from no predicted positives are zero; evaluation with only one actual class is rejected. Validation prevalence is the precision–recall reference baseline.

The evaluation uses frozen validation-max-F1 thresholds. The benchmark command below intentionally retains model-default decisions for comparison. Do not interpret validation metrics as final test performance. The dataset covers a single day and validation uses a supplied sequence of readings, whereas a single API request without history may behave differently.

## Validation benchmarks and Isolation Forest

```bash
python -m src.benchmark_models
```

This optional experiment verifies the dataset fingerprint and compares eight approaches on the same chronological validation partition. It writes `validation_benchmarks.csv` and `validation_benchmarks.json` to the ignored `outputs/leakage_free/benchmarks/` directory. It does not replace the serving artifact, fit on validation data, or transform or score final test rows. All newly fitted models use original training rows; the saved supervised models are the SMOTENC comparators. The logistic baseline uses balanced class weights and one-hot encoding for the two categorical features, fitted on training only. Class-weighted tree alternatives use the same model hyperparameters as the SMOTENC variants, without resampling.

The Isolation Forest comparison holds the number of trees (200), seed (42) and contamination (0.1) constant. The new serving model fits only the 9,176 known-normal training rows, instead of all 10,080 original training rows. Features are computed before filtering so historical rolling context remains intact. Labels select the normal reference population, so this is novelty detection rather than a completely label-free experiment. Preprocessing statistics are still fitted on the entire original training partition. Neither variant uses synthetic observations. The benchmark compares the default decision boundaries, not the active tuned policies.

Measured validation results (2,160 readings, 180 anomalies):

| Approach | Precision | Recall | F1 | ROC-AUC | Average precision | False positives | False negatives |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Majority baseline | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.0833 | 0 | 180 |
| Logistic regression (balanced) | 0.8867 | 1.0000 | 0.9399 | 0.9999 | 0.9987 | 23 | 0 |
| Isolation Forest (all rows) | 0.2757 | 0.5222 | 0.3608 | 0.8732 | 0.2801 | 247 | 86 |
| Isolation Forest (normal only) | 0.3681 | 1.0000 | 0.5381 | 0.9831 | 0.7710 | 309 | 0 |
| Random Forest (SMOTENC) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| Random Forest (weighted) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| XGBoost (SMOTENC) | 1.0000 | 0.9944 | 0.9972 | 1.0000 | 0.9999 | 0 | 1 |
| XGBoost (weighted) | 0.9945 | 1.0000 | 0.9972 | 1.0000 | 0.9999 | 1 | 0 |

The normal-only model is selected for serving based on higher validation average precision, but produces more false alerts at the default boundary. The threshold selection results are documented below. A majority predictor reaches 91.67% accuracy while missing every anomaly. Its constant ranking gives average precision equal to anomaly prevalence; trapezoidal PR-AUC can be misleading for tied scores. Logistic regression is already highly competitive and class weighting matches or nearly matches the resampled supervised alternatives. These results do not establish superiority on new days or users. The two supervised serving models are unchanged in training strategy and the final test set was scored only after freezing these choices and the validation thresholds.

## Threshold optimization and frozen holdout assessment

`src/thresholds.py` searches all distinct validation score boundaries, grouping ties and including all-positive and all-negative decisions. It selects the maximum F1 threshold, breaking ties by fewer false positives and then the higher threshold. Interior boundaries use midpoints between distinct scores. The selected policy is serialized in the serving bundle; neither API nor dashboard fits or tunes on incoming requests. Both use `score >= threshold`. Supervised model scores are positive-class probability estimates (not calibrated after SMOTENC); Isolation Forest scores are negative decision-function values, not probabilities.

The existing model choices and training strategies are retained. Threshold tuning changes decisions, not ranking metrics or fitted model parameters. The active policy is maximum validation F1, chosen as a reproducible default in the absence of an operational cost requirement.

```bash
python -m src.thresholds
python -m src.thresholds --fp-cost 1 --fn-cost 5
```

The second command demonstrates configurable relative error costs; it writes a validation-only comparison and never modifies the active serving policy. A false alarm costs 1 unit and a missed anomaly costs 5 illustrative units by default. These are not measured operational costs. Reports are written to the ignored `outputs/leakage_free/thresholds/` directory. The dashboard also displays these comparisons.

| Model | Frozen threshold | Validation precision | Validation recall | Validation F1 | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Forest | 0.467493 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| XGBoost | 0.545447 | 1.0000 | 0.9944 | 0.9972 | 0 | 1 |
| Isolation Forest | 0.043692 | 0.7064 | 0.8556 | 0.7739 | 64 | 26 |

Isolation Forest's default F1 was 0.5381 (309 false positives, zero false negatives). The alternative illustrative minimum-cost threshold of 0.027981 yields 119 false positives and two false negatives on validation. It is not deployed. F1 maximization need not minimize operational costs or maximize recall.

### Final chronological test assessment

The three model configurations and maximum-F1 decision rules were frozen using training and validation before scoring the final 2,160 rows (1,987 normal, 173 anomalies). The following is the actual result for the included bundle; the reports bind the evaluation to the dataset and exact bundle SHA-256.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Average precision | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Forest | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| XGBoost | 0.9995 | 1.0000 | 0.9942 | 0.9971 | 0.9999 | 0.9994 | 0 | 1 |
| Isolation Forest | 0.9519 | 0.6667 | 0.7977 | 0.7263 | 0.9793 | 0.7366 | 69 | 35 |

See [test metrics CSV](reports/test_metrics.csv) and [full test report JSON](reports/test_report.json). To reproduce the assessment without modifying the tracked reports:

```bash
python -m src.evaluate --partition test
```

Do not use this test report to select future hyperparameters, model configurations or thresholds. The holdout has now been opened; subsequent development needs a new independent test dataset for a fresh unbiased assessment. The existing dataset covers just one day and the same ten users; potential label-rule shortcuts, distribution shifts, unseen users and single-reading inference without rolling history remain unvalidated. The previous illustrative dashboard majority vote has been removed from live prediction; no evaluated ensemble is deployed.

## Shared feature engineering

`src/feature_engineering.py` defines the common ordered 13-feature schema, resource ratios, time features and rolling statistics. Both timestamp spellings (`Timestamp` and `timestamp`) are supported, but callers must provide exactly one. The function is stateless: it uses only the supplied readings and returns rows in chronological order with their original indices.

Training and FastAPI inference use `TRAINING_PROFILE`; Streamlit delegates live inference to FastAPI: five-reading causal rolling windows per user and ratio epsilon `1e-5`. `src/preprocess.py` applies the same training-fitted medians, ordinal encoder and numerical-only scaler in both training and inference. Unknown category codes are -1; API workload validation intentionally rejects unsupported workload values before transformation. No fitting or resampling happens at inference time. Single readings lack history, so rolling means use the current observation and rolling standard deviation is zero. Legacy profiles are retained only as historical definitions, not used for active serving.

The bundle stores a dataset fingerprint (line-ending normalized), library versions and the ordered feature contract. It is a matched artifact, not yet a full model registry. The old artifacts and their inconsistent serialized library versions are preserved for historical reference.

## Automated candidate training

Run the complete offline training workflow from the project root (no notebook or Airflow installation needed):

```bash
python -m pipelines.model_training
```

For a faster smoke experiment or a different labeled CSV:

```bash
python -m pipelines.model_training --rf-estimators 20 --xgb-estimators 30 --if-estimators 20
python -m pipelines.model_training --data data/cloud_dataset.csv --random-state 42
python -m pipelines.model_training --help
```

All model settings default to the existing Phase 2 configuration. The chronological split, feature contract, training-only SMOTENC, normal-reference Isolation Forest and maximum-validation-F1 decision policy are intentionally fixed. The test partition is not feature-transformed or scored by candidate training. Its boundaries and class counts are recorded as metadata only. Use a new independent holdout for future model selection, since the original holdout has already been opened.

Ingestion reads one CSV snapshot for parsing and the line-ending-normalized fingerprint; rejects missing columns, ambiguous user/timestamp pairs, invalid labels, malformed numerics, insufficient training classes or single-class validation. Existing exact duplicate removal and training-median imputation are retained. Physical range violations (negative readings and percentages above 100) are counted and logged, not silently clipped; the historical dataset contains such values and needs a separate data-quality review.

Every successful run writes a unique directory under the ignored `outputs/leakage_free/training_runs/` (override the parent with `--output-dir`):

```text
<training-run-id>/
├── serving_bundle.pkl       # candidate, not active
├── validation_metrics.csv
├── validation_report.json
└── manifest.json            # configuration, provenance, data quality and file hashes
```

The run validates the serialized bundle before publication. Files are staged in a temporary sibling directory and renamed together when complete. Ordinary failures return a nonzero CLI exit status, log the error and remove staging files; abrupt process termination can leave a hidden staging directory. No successful run replaces `outputs/serving_bundle.pkl` or the archived `reports/test_report.json`. No automatic model promotion or Airflow scheduling is implemented yet. Hyperparameter search is a separate candidate workflow described below.

To evaluate a candidate again, use `python -m src.evaluate --bundle <candidate-path> --data <original-csv>`. The artifact must come from a trusted source; joblib deserialization is not safe for untrusted files. Review the manifest and validation report before any separate deployment decision.

## Chronological hyperparameter search

Run `python -m pipelines.hyperparameter_search` from the repository root (optionally `--data`, `--output-dir`, or `--random-state`). The fixed, bounded search evaluates 11 configurations (four Random Forest, four XGBoost and three Isolation Forest) across two expanding chronological folds **inside the original 70% training partition only**. Each fold independently fits preprocessing and training-only SMOTENC; Isolation Forest still fits known-normal original rows. Folds preserve timestamp groups and reject single-class evaluation populations. The objective is mean fold average precision, with the reference configuration first on exact ties. Contamination remains fixed because changing the score offset does not improve ranking. This is a limited parameter grid, not exhaustive optimization.

For the current dataset, fold 1 trains on 5,040 rows and validates on 2,520; fold 2 trains on 7,560 and validates on the next 2,520. The selected configurations are then fitted on the original 10,080 training rows using the existing candidate pipeline. The original validation rows (2,160) calibrate thresholds and yield descriptive metrics; these are not independent test results. The previously opened test partition is never feature-transformed or scored. A new independent dataset is needed before deployment or claims of improved generalization.

Default seed 42 experiment (mean inner-fold average precision): Random Forest 1.000000 (all tied; retain 200 trees, depth 15), XGBoost 0.999769356 (100 trees, depth 3, learning rate 0.1; reference 0.999768882), Isolation Forest 0.881279 (100 trees; reference 0.807791). These are measured search-fold scores, not generalization estimates. On the original validation partition, the selected candidate's Isolation Forest F1 is 0.805 (59 false positives, 19 false negatives), versus the active model's 0.7739. This comparison is descriptive, with thresholds calibrated on that same partition.

Each completed search publishes a unique directory under ignored `outputs/leakage_free/hyperparameter_search/` with `search_trials.csv`, `search_report.json` (fold boundaries, per-trial scores, selected configuration, checksums and dataset provenance), and a `candidate/<training-run-id>/` directory containing the usual bundle, validation reports and manifest. The search and candidate use the same validated CSV snapshot. Failures leave no completed search directory. The active serving bundle and archived test reports are not changed; no promotion happens automatically.

## Repository structure

```text
Cloud-Resource-Usage-Anomaly-Detection/
├── app.py                     # Streamlit dashboard
├── dashboard/                 # HTTP client, live prediction and history UI
├── backend/
│   ├── api.py                  # App factory and model lifecycle
│   ├── schemas.py              # HTTP request and response contracts
│   ├── routes.py               # HTTP routes and model-dependent validation
│   ├── dependencies.py         # Request-scoped service/repository access
│   ├── prediction_service.py   # Shared inference and model metadata
│   ├── prediction_repository.py # Transactional persistence and history
│   ├── config.py               # HTTP limits and CORS
│   ├── errors.py               # Safe error responses
│   ├── database.py             # SQLAlchemy models and initialization
│   └── monitoring.py           # Prometheus metric helpers
├── data/
│   └── cloud_dataset.csv
├── notebooks/                  # EDA, preprocessing, training, evaluation
│   └── outputs/                # Notebook figures and results
├── outputs/                    # Matched serving bundle and historical artifacts
├── pipelines/
│   ├── airflow_dag.py          # Prototype orchestration
│   ├── data_ingestion.py       # Labeled CSV ingestion and quality checks
│   ├── model_training.py       # Automated candidate training CLI
│   └── hyperparameter_search.py # Chronological candidate search CLI
├── src/
│   ├── paths.py                # Shared project paths
│   ├── feature_engineering.py  # Shared feature schema and calculation profiles
│   ├── preprocess.py           # Shared fitted transformations
│   ├── training_preprocessing.py # Leakage-safe offline preprocessing
│   ├── models.py               # Matched model bundle loading
│   ├── build_serving_bundle.py  # Shared training and explicit artifact rebuild
│   ├── benchmark_models.py     # Validation-only model experiments
│   ├── thresholds.py           # Validation threshold selection and scoring
│   └── evaluate.py             # Validation and explicit holdout assessment
├── reports/                    # Frozen final test assessment
├── tests/                      # API, input and portability tests
├── docker/                     # API and dashboard container deployment
├── report/                     # Project report
├── requirements.txt
├── requirements-dev.txt
├── requirements-airflow.txt
└── README.md
```

## Deployment and configuration status

### Docker Compose (local development deployment)

The Compose stack contains two application services, `backend` and `streamlit`.
Both use the same Python 3.13 Linux runtime, root `requirements.txt` and bundled
model/dataset. The build checks the pinned model contract. Processes run as a
non-root user, and only loopback host ports are published. Streamlit communicates
with FastAPI through `http://backend:8000` on the Compose network.

Prerequisites: Docker Engine with the Compose v2 plugin (Docker Desktop with Linux
containers on Windows). No host Python environment is required for the stack.
Stop any local Uvicorn/Streamlit processes using ports 8000/8501 first. Run from
the repository root:

```powershell
# Remove any host-specific registry override before the first container run.
Remove-Item Env:MODEL_REGISTRY_PATH -ErrorAction SilentlyContinue
docker version
docker compose version
docker compose -f docker/docker-compose.yml config --quiet
docker compose -f docker/docker-compose.yml up --build -d --wait --wait-timeout 240
docker compose -f docker/docker-compose.yml ps
```

Open [Streamlit](http://127.0.0.1:8501), [FastAPI docs](http://127.0.0.1:8000/docs)
and [model information](http://127.0.0.1:8000/model/info). Health probes verify the
web servers; the separate smoke test verifies actual inference and persistence.
The first build downloads the Linux runtime and ML wheels (including XGBoost
and SHAP); later builds reuse cached dependency layers. Core numerical versions
are pinned, but the Python base image tag and other dependency ranges can change.
This is not a byte-for-byte reproducible or production-hardened image.

If host ports are busy, set `$env:API_PORT = "8002"` and/or
`$env:DASHBOARD_PORT = "8502"` before starting. The internal API URL is unchanged.
Inspect logs with `docker compose -f docker/docker-compose.yml logs --tail=100`.

#### Persistent state and smoke verification

The named `app_state` volume mounts `/app/outputs/leakage_free` in the backend.
Its SQLite database is separate from the host `anomaly_db.sqlite3`; existing host
predictions, candidates and registry are **not imported**. The volume also stores
candidate training runs, drift reports and optional registry state. The dashboard
only accesses predictions through HTTP, not through direct SQLite access.
`docker compose down` preserves the volume; `down --volumes` deletes it. Never use
the latter on a volume containing wanted records. The following smoke test writes
**two synthetic readings**; use only a development instance:

```powershell
$smoke = docker compose -f docker/docker-compose.yml exec -T streamlit python -m scripts.docker_smoke
if ($LASTEXITCODE -ne 0) { throw "Smoke test failed" }
$smoke = $smoke.Trim()
docker compose -f docker/docker-compose.yml down
docker compose -f docker/docker-compose.yml up -d --wait --wait-timeout 240
docker compose -f docker/docker-compose.yml exec -T streamlit python -m scripts.docker_smoke --verify-request $smoke
```

The Docker CI job builds the image, checks host health and non-root execution,
submits a real batch from the dashboard container, recreates containers and
verifies the original committed records. It removes only its disposable CI volume.
This job still needs a successful Docker-enabled run to verify the actual image.
Browser interactions are not covered by the smoke test.

#### Container-based model operations

The backend container contains the existing CLIs. Run these with the services up;
they use the same volume and database as the API:

```powershell
docker compose -f docker/docker-compose.yml exec backend python -m pipelines.drift_monitor
docker compose -f docker/docker-compose.yml exec backend python -m pipelines.model_training
docker compose -f docker/docker-compose.yml exec backend python -m pipelines.model_registry init
```

Drift needs at least 100 matching recent events by default. Training produces only
an inactive candidate. Registry initialization is optional and one-time. If a
registry has been initialized in the volume, explicitly opt into it with
`$env:MODEL_REGISTRY_PATH = "/app/outputs/leakage_free/model_registry/registry.sqlite3"`
and recreate the backend with `docker compose -f docker/docker-compose.yml up -d --wait --force-recreate backend`.
The CLI and API must use the same registry path; after promotion restart the
backend. Removing the environment variable and recreating the backend restores
the original bundled model. Do not supply a Windows filesystem path to a Linux
container. Use trusted artifacts only.

The old unfinished PostgreSQL/Airflow/Prometheus/Grafana service definitions are
not started by this baseline. SQLite is the tested application database;
PostgreSQL deployment, scheduled orchestration, monitoring infrastructure and
MLflow server packaging are separate work. Optional MLflow and Airflow dependencies
are not included in the runtime image. The stack has no authentication, TLS or
production backup policy; do not expose it publicly.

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

### Local prediction explanations (TreeSHAP)

Single live predictions can optionally include local SHAP attributions for the
active Random Forest. In Swagger, use `POST /predict` with the query parameter
`explain=true` and the usual reading body. In Streamlit, select **Include SHAP
explanation** before submitting Live Prediction. Omitting the parameter (or
setting it to false) retains the existing response; batch inference is unchanged.

The response adds `explanation` containing `method`, `baseline_probability` and
one contribution for every fitted feature (`feature`, `transformed_value`,
`shap_value`). The positive-class TreeSHAP values sum with the baseline to the
same anomaly probability used for the prediction (within 1e-6). The decision
threshold is separate. The dashboard shows signed contributions in percentage
points and the transformed inputs. Global feature importance remains separate.

TreeSHAP uses fitted tree path counts, which reflect training resampling; its
baseline is not an estimate of production anomaly prevalence. Contributions
are model attributions, not causal effects. Transformed inputs include scaled,
encoded and engineered features, and rolling history is limited to the request.
No preprocessing is refitted and no holdout is scored to produce explanations.

SHAP 0.50.0 is included in runtime requirements. For an already configured
Python 3.12/3.13 environment, install it while preserving the core NumPy pin:
`python -m pip install shap==0.50.0 numpy==2.3.5`, then `python -m pip check`.
If the requested explanation fails, the API returns the existing sanitized
server error before saving a prediction. Successful explained requests are saved
once through the normal repository; SHAP attributions themselves are not stored
or available for historical records. There are no database schema changes.
Explanations for batches, XGBoost and Isolation Forest are outside this step.

### Optional MLflow experiment tracking

Training and hyperparameter search still publish local candidate directories first.
Install MLflow only if you want centralized tracking (existing model pins are retained):

```powershell
python -m pip install -r requirements-mlflow.txt
python -m pip check
```

From the repository root, start a local tracking server in a separate terminal:

```powershell
New-Item -ItemType Directory -Force outputs/leakage_free/mlflow | Out-Null
mlflow server --backend-store-uri sqlite:///outputs/leakage_free/mlflow/tracking.db --artifacts-destination ./outputs/leakage_free/mlflow/artifacts --host 127.0.0.1 --port 5000
```

Open http://127.0.0.1:5000. Both the metadata and artifact storage live under
`outputs/leakage_free/` (ignored by Git). Use the same repository root on restart.
The server is for local development only; do not expose it publicly.

In another activated terminal, run either pipeline with explicit tracking:

```powershell
python -m pipelines.model_training --track-mlflow
python -m pipelines.hyperparameter_search --track-mlflow
```

Or import an existing completed run **without retraining**:

```powershell
$run = Get-ChildItem outputs/leakage_free/hyperparameter_search -Directory | Where-Object { Test-Path (Join-Path $_.FullName 'search_report.json') } | Sort-Object LastWriteTime -Descending | Select-Object -First 1
python -m pipelines.experiment_tracking "$($run.FullName)"
```

Use `MLFLOW_TRACKING_URI` to override the default `http://127.0.0.1:5000` and
`MLFLOW_EXPERIMENT_NAME` to override `cloud-resource-anomaly-detection`.
Only point the client at a trusted server: candidate pickles and experiment
reports are uploaded as artifacts. Raw CSV input and archived test reports are
not uploaded. Never load a model pickle from an untrusted source.

A training import logs configuration, library versions, dataset and bundle
fingerprints, validation metrics, thresholds and the four candidate artifacts.
A search import creates one parent, one child per configuration (fold metrics
logged at steps 1 and 2), and one candidate-training child. Compare `search.*`
metrics between trial runs of the same model; `validation.*` metrics describe
threshold calibration, not independent test performance. The MLflow run times
are import times, not training times; the original duration/timestamps are in
candidate metrics and manifests.

Tracking is an explicit post-publication operation. Without `--track-mlflow`,
no tracking dependency or server is required. If tracking fails, the CLI
returns nonzero and prints the preserved local directory for a later import.
Created tracking runs are marked FAILED on error when possible. A failed parent
may contain successfully imported children; repeating an import creates new runs
(use the `local_run_id` tag to identify duplicates). Training failures before
local publication are not tracked. No models are registered or promoted.

### Local model version registry and controlled promotion

The optional local registry complements MLflow tracking; it is not the MLflow
Model Registry and requires no tracking server or new dependency. The exact
trusted bundle bytes are stored once per SHA-256 version in SQLite, along with
candidate manifest provenance (including the local run ID and bundle hash used
in MLflow tags). The active pointer and deployment audit event change in a single
transaction. The repository's original `outputs/serving_bundle.pkl` and archived
test reports are never overwritten. Do not import untrusted pickles: checksums
verify integrity, not authenticity or safety.

Initialize once from the repository baseline, and register a completed candidate
(the directory containing `manifest.json`, not the search parent):

```powershell
python -m pipelines.model_registry init
$search = Get-ChildItem outputs/leakage_free/hyperparameter_search -Directory | Where-Object { Test-Path (Join-Path $_.FullName 'search_report.json') } | Sort-Object LastWriteTime -Descending | Select-Object -First 1
$report = Get-Content (Join-Path $search.FullName 'search_report.json') -Raw | ConvertFrom-Json
$candidate = Join-Path $search.FullName $report.candidate_path
$registered = python -m pipelines.model_registry register "$candidate" | ConvertFrom-Json
$version = $registered.version
python -m pipelines.model_registry status
$comparison = python -m pipelines.model_registry compare $version | ConvertFrom-Json
$comparison.checks | ConvertTo-Json -Depth 5
$comparison.eligible
```

A candidate is registered only after its manifest, file checksums, fitted
contract and validation dataset fingerprint are checked. Registration does not
promote anything. Identical bundle bytes reuse the same version. Comparison
recomputes frozen-policy metrics for all three models on the same original
validation partition, without fitting or scoring the holdout. The gate requires
no regression in Random Forest F1, recall or average precision (floating-point
 tolerance 1e-12), because Random Forest is the only served model. Other model
metrics are descriptive. These are calibration-partition guardrails, not fresh
independent test evidence. Review the full comparison and fresh external
validation before a real production deployment.

If eligible and explicitly approved, promote using the reviewed active version:

```powershell
python -m pipelines.model_registry promote $version --expected-active $comparison.active_version --reason "Reviewed validation metrics for local deployment"
python -m pipelines.model_registry history
```

The command repeats the gate under a write transaction and rejects stale active
versions. A failed audit insert rolls back the pointer. No automatic promotion,
remote management endpoint or override is provided. The registry lives at
`outputs/leakage_free/model_registry/registry.sqlite3` (Git ignored). CLI
`--registry` and `--data` options go before the subcommand.

**Opt in to serving:** set the registry path in the FastAPI terminal and start
(or stop and restart) Uvicorn. Without this environment variable, the original
tracked serving artifact remains the default.

```powershell
$env:MODEL_REGISTRY_PATH = (Resolve-Path outputs/leakage_free/model_registry/registry.sqlite3).Path
python -m uvicorn backend.api:app --reload
```

`GET /model/info` reports the loaded `bundle_sha256` and `model_source`.
Prediction history continues to record the exact loaded artifact's SHA-256.
A running process holds its version until restart; all workers must be restarted
for a coordinated deployment. A missing or corrupt configured registry prevents
startup rather than silently falling back. Offline notebook/model-results tools
still use their explicit local research artifacts.

Roll back to the immediately preceding active version (a second rollback can
reverse the first). This checks the target bundle and changes the pointer and
audit event atomically. Restart FastAPI again afterward:

```powershell
$current = (python -m pipelines.model_registry status | ConvertFrom-Json).active_version
python -m pipelines.model_registry rollback --expected-active $current --reason "Restore previous deployment"
```

To opt out of registry serving, remove `MODEL_REGISTRY_PATH` and restart;
this does not mutate the registry or erase its history. Restrict filesystem
access and back up the SQLite registry with SQLite's backup API or while stopped.
The audit reason is operator-supplied, not an authenticated identity. This is a
local single-host workflow, not a distributed deployment service, and the
registry does not synchronize MLflow aliases, perform canary deployment or
provide automatic model retirement.

### Data drift monitoring

The local, read-only monitor compares recent **persisted API prediction events**
with the original, unresampled training distribution for the selected model
bundle. It verifies the dataset SHA-256 (normalizing CRLF to LF), reconstructs
only the original training reference for distribution calculations, and uses
saved validation probabilities for the prediction-score reference. No holdout
scores are calculated and no training, promotion or database migration occurs.

Start FastAPI and submit readings through Live Prediction or Batch Prediction,
then run (in the activated environment, from the project root):

```powershell
python -m pipelines.drift_monitor --hours 24 --limit 5000 --minimum-rows 100
```

The command uses `DATABASE_URL` or the usual local `anomaly_db.sqlite3` and
`MODEL_REGISTRY_PATH` if set; otherwise it selects the original serving bundle.
Use the **same environment configuration as the running API** and verify the
reported `bundle_sha256` against `/model/info`. If a promotion has occurred but
the API has not been restarted, the two may differ. Events from other model
fingerprints, legacy tables or different model names are excluded. The window
is based on UTC `recorded_at` (inclusive start, exclusive end), not the historical
reading timestamp. The newest matching events are sampled up to `--limit`;
`window.capped` indicates more events matched. The report includes the number of
sampled requests and the actual sampled recording-time bounds. Retries and
repeated readings count as events, and a capped sample may contain partial batches.
The monitor does not create a missing database or initialize its schema.

Each run writes a unique JSON report under
`outputs/leakage_free/drift_reports/` (Git ignored). The CLI prints the report
path, selected fingerprint, row count and status. To inspect it:

```powershell
$latest = Get-ChildItem outputs/leakage_free/drift_reports -Filter *.json | Sort-Object LastWriteTime -Descending | Select-Object -First 1
$drift = Get-Content $latest.FullName -Raw | ConvertFrom-Json
$drift.status
$drift.features | ConvertTo-Json -Depth 8
$drift.prediction_distribution | ConvertTo-Json -Depth 8
```

Metrics and interpretation:

- Four raw numerical resource features: PSI with fixed reference quantile bins,
  separate endpoint masses and underflow/overflow bins; constant references use
  below/equal/above bins. Also reports KS statistic, descriptive asymptotic
  p-value (exact for singleton input), means, medians and outside-range fraction.
- Workload and user categories: PSI and total variation distance with an explicit
  unseen-category bucket. Raw category names/identifiers are omitted from reports.
- Prediction scores: same numerical metrics against saved validation probabilities;
  frozen threshold classification rates and absolute rate change are reported.
- PSI uses additive 1e-6 smoothing of each probability bin followed by
  normalization. Heuristic severity is low below 0.10, moderate from 0.10 to below
  0.25, high from 0.25 upward. Overall status is the maximum PSI severity across
  the six input distributions and the score distribution. These are operational
  heuristics, not calibrated statistical alarm thresholds.
- Fewer than `--minimum-rows` matching events returns `insufficient_data` without
  assigning a drift severity. The minimum is configurable (20–10,000, default 100),
  sample limit is at most 10,000 and the lookback is at most 365 days.

The original raw training reference contains some out-of-API-range readings;
these are retained rather than silently changing the training distribution, and
counts are included in every report. The API accepts only validated inputs.
Reference categories and quantile bins are derived from the original training
partition, not current data. KS p-values are descriptive because events can be
temporally dependent and multiple features are compared. The saved validation
scores use partition-wide rolling context; API single and batch calls may have
different context. Score drift therefore may reflect changes in request patterns,
not just resource behavior. Repeated events and small samples can also distort
results. The dataset covers one day; these reference distributions are not a
production baseline. No live labels exist, so neither input nor score drift
establishes concept drift, accuracy degradation or a need to retrain. Engineered
rolling features are not reconstructed from prediction history. No automated
retraining, promotion, notifications or scheduled monitoring is triggered.

Generated reports are local operational data and should not be publicly exposed.
SQLite is tested; other database URLs use the existing SQLAlchemy layer but need
independent integration verification. No extra dependency is needed.
