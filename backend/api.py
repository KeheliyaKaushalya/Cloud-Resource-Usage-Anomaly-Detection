"""FastAPI application composition and model startup lifecycle."""
from contextlib import asynccontextmanager
from typing import Callable

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

from backend.config import cors_origins
from backend.errors import install_error_handlers
from backend.prediction_service import PredictionService
from backend.routes import router
from src.models import load_serving_bundle


def create_app(*, service_factory: Callable[[], PredictionService] = PredictionService.load) -> FastAPI:
    """Create an independent app; loading occurs during lifespan startup only."""
    @asynccontextmanager
    async def lifespan(application):
        application.state.prediction_service = await run_in_threadpool(service_factory)
        try:
            yield
        finally:
            del application.state.prediction_service

    application = FastAPI(title="Cloud Anomaly Detection API", version="1.0.0", lifespan=lifespan)
    install_error_handlers(application)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(cors_origins()),
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "Authorization"],
    )
    application.include_router(router)
    return application


def load_artifacts():
    """Compatibility helper for direct callers; not used by HTTP requests."""
    bundle = load_serving_bundle()
    return bundle["models"]["Random Forest"], bundle["preprocessor"]


app = create_app()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
