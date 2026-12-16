"""HTTP endpoints: request validation, dependency access and response mapping."""
from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request, Response
from fastapi.exceptions import RequestValidationError

from backend.dependencies import get_prediction_service, get_prediction_repository
from backend.prediction_repository import PredictionRepository
from backend.prediction_service import MODEL_NAME, PredictionService
from backend.schemas import (BatchMetrics, BatchPredictionResponse, CloudMetrics,
                             ErrorResponse, Identifier, PredictionResponse, ValidationErrorResponse,
                             PredictionHistoryItem, PredictionHistoryPage)

router = APIRouter(responses={500: {"model": ErrorResponse}})
VALIDATION_RESPONSES = {422: {"model": ValidationErrorResponse}}
PREDICTION_RESPONSES = {**VALIDATION_RESPONSES, 200: {"headers": {
    "X-Prediction-Request-ID": {"description": "ID of the committed prediction request",
                                "schema": {"type": "string"}}
}}}
Service = Annotated[PredictionService, Depends(get_prediction_service)]
Repository = Annotated[PredictionRepository, Depends(get_prediction_repository)]
MAX_DB_ID = 2**63 - 1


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
@router.post("/predict", response_model=PredictionResponse, response_model_exclude_unset=True,
             responses=PREDICTION_RESPONSES)
def predict(request: Request, metrics: CloudMetrics, service: Service, repository: Repository, response: Response,
            explain: Annotated[bool, Query(description="Include local TreeSHAP contributions")] = False):
    validate_readings([metrics], service)
    reading = metrics.model_dump()
    telemetry = request.app.state.metrics
    with telemetry.operation("single", "inference"):
        result = PredictionResponse.model_validate(service.predict(reading, explain=True)
                                                   if explain else service.predict(reading))
        if explain and result.explanation is None:
            raise ValueError("Requested explanation is missing")
    with telemetry.operation("single", "persistence"):
        request_id = repository.save_request([reading], [result.model_dump()], model_name=MODEL_NAME,
                                             bundle_sha256=service.bundle_sha256)
    telemetry.committed("single", 1, result.prediction)
    response.headers["X-Prediction-Request-ID"] = request_id
    return result


@router.post("/predict/batch", response_model=BatchPredictionResponse, responses=PREDICTION_RESPONSES)
def predict_batch(request: Request, batch: BatchMetrics, service: Service, repository: Repository, response: Response):
    validate_readings(batch.metrics, service, batch=True)
    readings = [reading.model_dump() for reading in batch.metrics]
    telemetry = request.app.state.metrics
    with telemetry.operation("batch", "inference"):
        result = BatchPredictionResponse.model_validate(service.predict_batch(readings))
        # Do not persist a malformed service response or associate results to wrong inputs.
        if (result.total != len(readings) or len(result.results) != len(readings)
                or [row.index for row in result.results] != list(range(len(readings)))
                or result.anomalies_detected != sum(row.prediction for row in result.results)):
            raise ValueError("Invalid batch prediction response")
    with telemetry.operation("batch", "persistence"):
        request_id = repository.save_request(readings, [row.model_dump() for row in result.results],
                                             model_name=MODEL_NAME, bundle_sha256=service.bundle_sha256)
    telemetry.committed("batch", result.total, result.anomalies_detected)
    response.headers["X-Prediction-Request-ID"] = request_id
    return result


@router.get("/model/info")
def model_info(service: Service):
    return service.model_info()


@router.get("/predictions", response_model=PredictionHistoryPage, responses=VALIDATION_RESPONSES)
def prediction_history(repository: Repository,
                       limit: Annotated[int, Query(ge=1, le=100)] = 50,
                       before_id: Annotated[int | None, Query(ge=1, le=MAX_DB_ID)] = None,
                       user_id: Annotated[Identifier | None, Query()] = None,
                       prediction: Annotated[int | None, Query(ge=0, le=1)] = None,
                       request_id: Annotated[str | None, Query(pattern=r"^[0-9a-f]{32}$")] = None):
    """Newest first, using an exclusive ID cursor. Keep filters when paging."""
    rows, cursor = repository.list_events(limit=limit, before_id=before_id,
                                         user_id=user_id, prediction=prediction, request_id=request_id)
    return PredictionHistoryPage(items=[PredictionHistoryItem.model_validate(row) for row in rows],
                                 next_before_id=cursor)


@router.get("/predictions/{prediction_id}", response_model=PredictionHistoryItem,
            responses={**VALIDATION_RESPONSES, 404: {"model": ErrorResponse}})
def prediction_detail(prediction_id: Annotated[int, Path(ge=1, le=MAX_DB_ID)], repository: Repository):
    row = repository.get_event(prediction_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Prediction not found")
    return PredictionHistoryItem.model_validate(row)
