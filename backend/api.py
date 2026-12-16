"""FastAPI application composition and model startup lifecycle."""
from contextlib import asynccontextmanager
from typing import Callable

from fastapi import FastAPI, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.engine import URL
from starlette.concurrency import run_in_threadpool

from backend.config import cors_origins
from backend.database import Database, configured_database_url
from backend.prediction_repository import PredictionRepository
from backend.errors import install_error_handlers
from backend.prediction_service import PredictionService
from backend.routes import router
from backend.observability import AppMetrics, RequestMetricsMiddleware
from src.models import load_serving_bundle


def create_app(*, service_factory: Callable[[], PredictionService] = PredictionService.load,
               database_url: str | URL | None = None) -> FastAPI:
    """Create an independent app; loading occurs during lifespan startup only."""
    @asynccontextmanager
    async def lifespan(application):
        service = await run_in_threadpool(service_factory)
        database = Database(database_url if database_url is not None else configured_database_url())
        try:
            await run_in_threadpool(database.initialize)
            application.state.prediction_service = service
            application.state.database = database
            application.state.prediction_repository = PredictionRepository(database.sessions)
            try:
                yield
            finally:
                del application.state.prediction_repository
                del application.state.database
                del application.state.prediction_service
        finally:
            await run_in_threadpool(database.close)

    application = FastAPI(title="Cloud Anomaly Detection API", version="1.0.0", lifespan=lifespan)
    install_error_handlers(application)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(cors_origins()),
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "Authorization"],
        expose_headers=["X-Prediction-Request-ID"],
    )
    application.include_router(router)
    metrics = AppMetrics(lambda: getattr(getattr(application.state, "prediction_service", None),
                                         "bundle_sha256", None))
    application.state.metrics = metrics
    application.add_middleware(RequestMetricsMiddleware, metrics=metrics)

    @application.get("/metrics", include_in_schema=False)
    def prometheus_metrics():
        return Response(generate_latest(metrics.registry), headers={"Content-Type": CONTENT_TYPE_LATEST})

    return application


def load_artifacts():
    """Compatibility helper for direct callers; not used by HTTP requests."""
    bundle = load_serving_bundle()
    return bundle["models"]["Random Forest"], bundle["preprocessor"]


app = create_app()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
