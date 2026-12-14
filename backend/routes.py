"""HTTP endpoints: request validation, dependency access and response mapping."""
from datetime import datetime
import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from fastapi.exceptions import RequestValidationError

from backend.dependencies import get_prediction_service
from backend.prediction_service import PredictionService
from backend.schemas import BatchMetrics, BatchPredictionResponse, CloudMetrics, PredictionResponse

router = APIRouter()
logger = logging.getLogger(__name__)
Service = Annotated[PredictionService, Depends(get_prediction_service)]


def validate_workloads(readings, service, *, batch=False):
    """Check model-derived categories at the HTTP boundary, not during import.

    Preserve the existing 422 error locations for single and batch requests.
    Static Pydantic field validation runs before this model-dependent check.
    """
    errors = []
    message = f"must be one of {sorted(service.workload_types)}"
    for i, reading in enumerate(readings):
        if reading.Workload_Type not in service.workload_types:
            loc = ("body", "metrics", i, "Workload_Type") if batch else ("body", "Workload_Type")
            errors.append({"type": "value_error", "loc": loc,
                           "msg": f"Value error, {message}", "input": reading.Workload_Type,
                           "ctx": {"error": ValueError(message)}})
    if errors:
        raise RequestValidationError(errors)


@router.get("/")
async def root():
    return {"message": "Cloud Anomaly Detection API", "status": "running", "version": "1.0.0"}


@router.get("/health")
async def health_check():
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}


# Synchronous handlers let FastAPI dispatch blocking pandas/model work to its
# worker thread pool rather than running it directly on the async event loop.
@router.post("/predict", response_model=PredictionResponse)
def predict(metrics: CloudMetrics, service: Service):
    validate_workloads([metrics], service)
    try:
        return service.predict(metrics.model_dump())
    except Exception as exc:
        logger.exception("Prediction error")
        # Preserve the existing HTTP error contract until the validation step.
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(batch: BatchMetrics, service: Service):
    validate_workloads(batch.metrics, service, batch=True)
    try:
        return service.predict_batch([reading.model_dump() for reading in batch.metrics])
    except Exception as exc:
        logger.exception("Batch prediction error")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/model/info")
def model_info(service: Service):
    return service.model_info()
