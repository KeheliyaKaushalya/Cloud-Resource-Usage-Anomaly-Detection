"""HTTP request and response contracts, independent of model loading."""
from pydantic import BaseModel, field_validator


class CloudMetrics(BaseModel):
    CPU_Usage: float
    Memory_Usage: float
    Disk_IO: float
    Network_IO: float
    Workload_Type: str
    User_ID: str
    timestamp: str

    @field_validator("CPU_Usage", "Memory_Usage")
    @classmethod
    def validate_percentages(cls, value):
        if not 0 <= value <= 100:
            raise ValueError("must be between 0 and 100")
        return value


class BatchMetrics(BaseModel):
    metrics: list[CloudMetrics]


class PredictionResult(BaseModel):
    prediction: int
    anomaly_probability: float
    confidence: float
    decision_threshold: float


class PredictionResponse(PredictionResult):
    timestamp: str
    feature_importance: dict[str, float]


class BatchPredictionItem(PredictionResult):
    index: int


class BatchPredictionResponse(BaseModel):
    total: int
    anomalies_detected: int
    results: list[BatchPredictionItem]
