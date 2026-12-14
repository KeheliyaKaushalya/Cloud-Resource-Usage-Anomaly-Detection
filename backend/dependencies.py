"""Request-scoped access to the application-owned prediction service."""
from fastapi import Request

from backend.prediction_service import PredictionService


def get_prediction_service(request: Request) -> PredictionService:
    return request.app.state.prediction_service
