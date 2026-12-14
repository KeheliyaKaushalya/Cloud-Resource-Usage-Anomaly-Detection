"""HTTP endpoints: request validation, dependency access and response mapping."""
from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends
from fastapi.exceptions import RequestValidationError

from backend.dependencies import get_prediction_service
from backend.prediction_service import PredictionService
from backend.schemas import (BatchMetrics, BatchPredictionResponse, CloudMetrics,
                             ErrorResponse, PredictionResponse, ValidationErrorResponse)

router = APIRouter(responses={500: {"model": ErrorResponse}})
VALIDATION_RESPONSES = {422: {"model": ValidationErrorResponse}}
Service = Annotated[PredictionService, Depends(get_prediction_service)]


def validate_readings(readings, service, *, batch=False):
    """Validate model-dependent categories and unambiguous per-user history."""
    errors = []
    seen = set()
    message = f"must be one of {sorted(service.workload_types)}"
    for i, reading in enumerate(readings):
        prefix = ("body", "metrics", i) if batch else ("body",)
        if reading.Workload_Type not in service.workload_types:
            errors.append({"type": "value_error", "loc": (*prefix, "Workload_Type"),
                           "msg": f"Value error, {message}"})
        key = (reading.User_ID, reading.timestamp)
        if key in seen:
            errors.append({"type": "duplicate_reading", "loc": (*prefix, "timestamp"),
                           "msg": "Duplicate timestamp for this user within the batch"})
        seen.add(key)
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
@router.post("/predict", response_model=PredictionResponse, responses=VALIDATION_RESPONSES)
def predict(metrics: CloudMetrics, service: Service):
    validate_readings([metrics], service)
    return service.predict(metrics.model_dump())


@router.post("/predict/batch", response_model=BatchPredictionResponse, responses=VALIDATION_RESPONSES)
def predict_batch(batch: BatchMetrics, service: Service):
    validate_readings(batch.metrics, service, batch=True)
    return service.predict_batch([reading.model_dump() for reading in batch.metrics])


@router.get("/model/info")
def model_info(service: Service):
    return service.model_info()
