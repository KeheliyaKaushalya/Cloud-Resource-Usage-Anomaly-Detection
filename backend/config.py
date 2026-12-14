"""HTTP safety limits and local development CORS configuration."""
import os

MAX_BATCH_SIZE = 1000
MAX_IO_READING = 1e12  # generous numeric guard, not a calibrated physical limit
MAX_IDENTIFIER_LENGTH = 128
DEFAULT_CORS_ORIGINS = ("http://localhost:8501", "http://127.0.0.1:8501")


def cors_origins():
    """A comma-separated explicit browser origin allowlist; empty disables CORS."""
    value = os.getenv("API_CORS_ORIGINS")
    origins = DEFAULT_CORS_ORIGINS if value is None else tuple(
        origin.strip() for origin in value.split(",") if origin.strip()
    )
    if "*" in origins:
        raise ValueError("API_CORS_ORIGINS must contain explicit origins, not '*'")
    return origins
