"""HTTP request and response contracts, independent of model loading."""
from datetime import datetime, timezone
import re
import math
from typing import Annotated, Literal

import pandas as pd
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator

from backend.config import MAX_BATCH_SIZE, MAX_IDENTIFIER_LENGTH, MAX_IO_READING

Percentage = Annotated[float, Field(strict=True, allow_inf_nan=False, ge=0, le=100)]
IOReading = Annotated[float, Field(strict=True, allow_inf_nan=False, ge=0, le=MAX_IO_READING)]
def reject_control_characters(value):
    if any(ord(char) < 32 or 127 <= ord(char) <= 159
           or 0xD800 <= ord(char) <= 0xDFFF for char in value):
        raise ValueError("must not contain control characters or invalid Unicode")
    return value


Identifier = Annotated[str, StringConstraints(strict=True, strip_whitespace=True,
                                              min_length=1, max_length=MAX_IDENTIFIER_LENGTH),
                       AfterValidator(reject_control_characters)]
FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]
Probability = Annotated[float, Field(allow_inf_nan=False, ge=0, le=1)]
# Require a complete timestamp; do not let numbers become Unix epoch timestamps.
TIMESTAMP_PATTERN = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}[T ][0-9]{2}:[0-9]{2}:[0-9]{2}"
    r"(?:\.[0-9]{1,6})?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])?"
)


class CloudMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    CPU_Usage: Percentage
    Memory_Usage: Percentage
    Disk_IO: IOReading
    Network_IO: IOReading
    Workload_Type: Identifier
    User_ID: Identifier
    timestamp: datetime = Field(description=(
        "ISO 8601 date and time with seconds; naive values are assumed UTC. "
        "Offsets are converted to UTC before feature engineering."
    ))

    @field_validator("timestamp", mode="before")
    @classmethod
    def validate_timestamp(cls, value):
        if not isinstance(value, str) or not TIMESTAMP_PATTERN.fullmatch(value):
            raise ValueError("must be an ISO 8601 date and time with seconds")
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if parsed.tzinfo is not None:
                parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
            # All accepted timestamps must fit pandas' nanosecond feature frame.
            pd.Timestamp(parsed).as_unit("ns")
        except (ValueError, OverflowError):
            raise ValueError("invalid or out-of-range timestamp") from None
        return parsed



class BatchMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")
    metrics: list[CloudMetrics] = Field(min_length=1, max_length=MAX_BATCH_SIZE)


class PredictionResult(BaseModel):
    prediction: Literal[0, 1]
    anomaly_probability: Probability
    confidence: Probability
    decision_threshold: FiniteFloat


class FeatureContribution(BaseModel):
    feature: Annotated[str, Field(min_length=1)]
    transformed_value: FiniteFloat
    shap_value: FiniteFloat


class PredictionExplanation(BaseModel):
    method: Literal["tree_shap_path_dependent"]
    baseline_probability: Probability
    contributions: list[FeatureContribution] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_features(self):
        names = [item.feature for item in self.contributions]
        if len(names) != len(set(names)):
            raise ValueError("Duplicate explanation features")
        return self


class PredictionResponse(PredictionResult):
    timestamp: str
    feature_importance: dict[str, FiniteFloat]
    explanation: PredictionExplanation | None = None

    @model_validator(mode="after")
    def check_explanation(self):
        if self.explanation is not None:
            explanation = self.explanation
            total = math.fsum(item.shap_value for item in explanation.contributions)
            if not math.isclose(explanation.baseline_probability + total,
                                self.anomaly_probability, abs_tol=1e-6, rel_tol=0):
                raise ValueError("Explanation does not reconstruct anomaly probability")
        return self


class BatchPredictionItem(PredictionResult):
    index: int


class BatchPredictionResponse(BaseModel):
    total: int
    anomalies_detected: int
    results: list[BatchPredictionItem]


class ValidationIssue(BaseModel):
    loc: list[str | int]
    msg: str
    type: str


class ValidationErrorResponse(BaseModel):
    code: Literal["validation_error"] = "validation_error"
    detail: list[ValidationIssue]


class ErrorResponse(BaseModel):
    code: str
    detail: str


class PredictionHistoryItem(PredictionResult):
    model_config = ConfigDict(from_attributes=True)

    id: int
    request_id: str
    request_index: int
    reading_timestamp: datetime
    recorded_at: datetime
    cpu_usage: float
    memory_usage: float
    disk_io: float
    network_io: float
    workload_type: str
    user_id: str
    model_name: str
    bundle_sha256: str | None

    @field_validator("reading_timestamp", "recorded_at")
    @classmethod
    def utc_timestamp(cls, value):
        return (value.replace(tzinfo=timezone.utc) if value.tzinfo is None
                else value.astimezone(timezone.utc))


class PredictionHistoryPage(BaseModel):
    items: list[PredictionHistoryItem]
    next_before_id: int | None
