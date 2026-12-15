"""Synchronous HTTP boundary for the dashboard; no local model inference."""
import os
import re
from dataclasses import dataclass
from typing import Annotated
from urllib.parse import urlsplit

import requests
from pydantic import BaseModel, Field, ValidationError

from backend.schemas import (BatchPredictionResponse, PredictionResponse,
                             PredictionHistoryPage, PredictionHistoryItem)

DEFAULT_API_URL = "http://127.0.0.1:8000"
DEFAULT_TIMEOUT = (3.0, 20.0)  # connect and read, in seconds


class APIError(Exception):
    """Safe, user-facing HTTP/transport/contract failure."""

    def __init__(self, message, *, status=None, issues=(), outcome_unknown=False):
        super().__init__(message)
        self.status = status
        self.issues = tuple(issues)
        self.outcome_unknown = outcome_unknown


class ModelInfo(BaseModel):
    model_type: Annotated[str, Field(min_length=1)]
    workload_types: Annotated[list[Annotated[str, Field(min_length=1)]], Field(min_length=1)]
    decision_threshold: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


class Health(BaseModel):
    status: str


@dataclass(frozen=True)
class SavedPrediction:
    result: PredictionResponse
    request_id: str


@dataclass(frozen=True)
class SavedBatch:
    result: BatchPredictionResponse
    request_id: str


class APIClient:
    def __init__(self, base_url=None, *, timeout=DEFAULT_TIMEOUT, transport=None):
        value = (base_url if base_url is not None else os.getenv("API_BASE_URL", DEFAULT_API_URL)).strip()
        try:
            parts = urlsplit(value)
            if (parts.scheme not in ("http", "https") or not parts.hostname
                    or parts.username is not None or parts.password is not None
                    or parts.query or parts.fragment or parts.path not in ("", "/")):
                raise ValueError
            if parts.port is not None and parts.port == 0:
                raise ValueError
        except ValueError:
            raise APIError("API_BASE_URL must be an HTTP(S) origin, such as http://127.0.0.1:8000.") from None
        self.base_url = value.rstrip("/")
        self.timeout = timeout
        self._transport = transport or requests.request

    def _request(self, method, path, schema, *, params=None, payload=None):
        post = method == "POST"
        try:
            response = self._transport(method, self.base_url + path, params=params,
                                       json=payload, timeout=self.timeout, allow_redirects=False)
        except requests.Timeout:
            raise APIError("The API request timed out.", outcome_unknown=post) from None
        except requests.ConnectionError:
            raise APIError("Cannot connect to the API. Check that FastAPI is running.",
                           outcome_unknown=post) from None
        except requests.RequestException:
            raise APIError("The API request could not be completed.", outcome_unknown=post) from None
        status = response.status_code
        if status == 422:
            issues = []
            try:
                body = response.json()
                for issue in body.get("detail", []):
                    if isinstance(issue, dict):
                        location = issue.get("loc", [])
                        if isinstance(location, list) and all(isinstance(p, (str, int)) for p in location):
                            # Display only locations; do not echo input or arbitrary server messages.
                            issues.append(".".join(str(p) for p in location))
            except (ValueError, AttributeError, TypeError):
                pass
            raise APIError("The API rejected the submitted data. Check the indicated fields.",
                           status=status, issues=issues)
        if status != 200:
            if status == 404:
                message = "The requested API resource was not found. Check the server version or record ID."
            elif status >= 500:
                message = "The API encountered a server error. Check the backend logs."
            else:
                message = f"The API returned HTTP {status}."
            raise APIError(message, status=status, outcome_unknown=post and (status >= 500 or status < 400))
        try:
            result = schema.model_validate(response.json())
        except (ValueError, ValidationError, TypeError):
            raise APIError("The API returned an incompatible response. Check the server version.",
                           status=status, outcome_unknown=post) from None
        return result, response.headers

    def health(self):
        result, _ = self._request("GET", "/health", Health)
        if result.status != "healthy":
            raise APIError("The API is not healthy.")
        return result

    def model_info(self):
        result, _ = self._request("GET", "/model/info", ModelInfo)
        return result

    def predict(self, reading, *, explain=False):
        result, headers = self._request("POST", "/predict", PredictionResponse, payload=reading,
                                        params={"explain": "true"} if explain else None)
        if explain and result.explanation is None:
            raise APIError("The API did not return the requested explanation. Check the server version and history.",
                           status=200, outcome_unknown=True)
        request_id = headers.get("X-Prediction-Request-ID", "")
        if not re.fullmatch(r"[0-9a-f]{32}", request_id):
            raise APIError("The API did not confirm prediction persistence. Check the server version and history.",
                           status=200, outcome_unknown=True)
        return SavedPrediction(result, request_id)

    def predict_batch(self, readings):
        result, headers = self._request("POST", "/predict/batch", BatchPredictionResponse,
                                        payload={"metrics": readings})
        if (result.total != len(readings) or len(result.results) != len(readings)
                or [row.index for row in result.results] != list(range(len(readings)))
                or result.anomalies_detected != sum(row.prediction for row in result.results)):
            raise APIError("The API returned inconsistent batch results. Check Prediction History.",
                           status=200, outcome_unknown=True)
        request_id = headers.get("X-Prediction-Request-ID", "")
        if not re.fullmatch(r"[0-9a-f]{32}", request_id):
            raise APIError("The API did not confirm batch persistence. Check Prediction History.",
                           status=200, outcome_unknown=True)
        return SavedBatch(result, request_id)

    def history(self, *, limit=50, before_id=None, user_id=None, prediction=None, request_id=None):
        params = {"limit": limit, "before_id": before_id, "user_id": user_id,
                  "prediction": prediction, "request_id": request_id}
        result, _ = self._request("GET", "/predictions", PredictionHistoryPage,
                                  params={k: v for k, v in params.items() if v is not None})
        return result

    def prediction_detail(self, event_id):
        if type(event_id) is not int or not 1 <= event_id <= 2**63 - 1:
            raise APIError("Prediction ID must be a positive integer within the supported range.")
        result, _ = self._request("GET", f"/predictions/{event_id}", PredictionHistoryItem)
        return result
