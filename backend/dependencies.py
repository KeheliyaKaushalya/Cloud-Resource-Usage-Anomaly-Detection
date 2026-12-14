"""Request-scoped access to the application-owned prediction service."""
from fastapi import Request

from backend.prediction_service import PredictionService
from backend.prediction_repository import PredictionRepository


def get_prediction_service(request: Request) -> PredictionService:
    return request.app.state.prediction_service


def get_prediction_repository(request: Request) -> PredictionRepository:
    return request.app.state.prediction_repository
