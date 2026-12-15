# Use the same Python minor version as the regression CI and the same runtime
# in every container; do not copy a virtualenv across Python versions.
FROM python:3.13-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/home/appuser \
    MPLCONFIGDIR=/tmp/matplotlib \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2
WORKDIR /app

# Native runtime for the scikit-learn / XGBoost wheels.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libstdc++6 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 appuser \
    && useradd --uid 10001 --gid 10001 --create-home appuser

COPY requirements.txt ./requirements.txt
RUN python -m pip install -r requirements.txt && python -m pip check

# Explicit runtime files; the root .dockerignore also limits build context.
COPY app.py ./app.py
COPY backend/ ./backend/
COPY dashboard/ ./dashboard/
COPY src/ ./src/
COPY pipelines/ ./pipelines/
COPY scripts/docker_smoke.py ./scripts/docker_smoke.py
COPY data/cloud_dataset.csv ./data/cloud_dataset.csv
COPY outputs/serving_bundle.pkl ./outputs/serving_bundle.pkl
COPY outputs/figures/ ./outputs/figures/
COPY notebooks/outputs/figures/ ./notebooks/outputs/figures/
COPY reports/ ./reports/

# Fail the build on an incompatible pinned model, rather than at first request.
RUN python -c "from src.models import load_serving_bundle; load_serving_bundle()" \
    && mkdir -p /app/outputs/leakage_free \
    && chown appuser:appuser /app/outputs/leakage_free

USER 10001:10001
EXPOSE 8000 8501
CMD ["python", "-m", "uvicorn", "backend.api:app", "--host", "0.0.0.0", "--port", "8000"]
