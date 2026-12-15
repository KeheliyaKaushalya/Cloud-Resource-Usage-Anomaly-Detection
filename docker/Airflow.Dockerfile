# Separate Airflow and ML Python environments avoid dependency resolver conflicts.
FROM apache/airflow:3.2.2-python3.13
USER root
ENV AIRFLOW_HOME=/opt/airflow/state \
    AIRFLOW__CORE__DAGS_FOLDER=/opt/airflow/dags \
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLCONFIGDIR=/tmp/matplotlib \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libstdc++6 \
    && rm -rf /var/lib/apt/lists/* \
    && python -m venv /opt/ml-venv \
    && mkdir -p /opt/airflow/state /opt/airflow/dags /app/outputs/leakage_free \
    && chown -R 10001:0 /opt/airflow/state /app/outputs/leakage_free \
    && chmod -R g+rwX /opt/airflow/state /app/outputs/leakage_free
WORKDIR /app
COPY requirements.txt requirements-mlflow.txt ./
ARG ENABLE_MLFLOW=0
RUN case "$ENABLE_MLFLOW" in \
        0) /opt/ml-venv/bin/python -m pip install --no-cache-dir -r requirements.txt ;; \
        1) /opt/ml-venv/bin/python -m pip install --no-cache-dir -r requirements-mlflow.txt ;; \
        *) echo 'ENABLE_MLFLOW must be 0 or 1' >&2; exit 1 ;; \
    esac && /opt/ml-venv/bin/python -m pip check
COPY backend/ ./backend/
COPY src/ ./src/
COPY pipelines/ ./pipelines/
COPY data/cloud_dataset.csv ./data/cloud_dataset.csv
COPY outputs/serving_bundle.pkl ./outputs/serving_bundle.pkl
COPY pipelines/airflow_dag.py /opt/airflow/dags/cloud_workflows.py
RUN /opt/ml-venv/bin/python -c 'from src.models import load_serving_bundle; load_serving_bundle()'
USER 10001:0
WORKDIR /opt/airflow
