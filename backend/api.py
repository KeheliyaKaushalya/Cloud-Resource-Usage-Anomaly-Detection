from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, field_validator
from src.models import load_serving_bundle
from src.evaluate import evaluate_bundle
from src.thresholds import anomaly_scores, threshold_predictions
from src.preprocess import preprocess_data
import pandas as pd
from typing import List, Dict
import logging
from datetime import datetime

# Initialize FastAPI app
app = FastAPI(title="Cloud Anomaly Detection API", version="1.0.0")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load trained model
def load_artifacts():
    bundle = load_serving_bundle()
    return bundle["models"]["Random Forest"], bundle["preprocessor"]


serving_bundle = load_serving_bundle()
model, preprocessor = serving_bundle["models"]["Random Forest"], serving_bundle["preprocessor"]
validation_report = evaluate_bundle(serving_bundle)
DECISION_THRESHOLD = serving_bundle["threshold_policy"]["models"]["Random Forest"]["threshold"]
FEATURE_ORDER = list(getattr(model, "feature_names_in_", []))

# Logging setup
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Request/Response Models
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

    @field_validator("Workload_Type")
    @classmethod
    def validate_workload_type(cls, value):
        allowed = set(preprocessor["encoder"].categories_[0])
        if value not in allowed:
            raise ValueError(f"must be one of {sorted(allowed)}")
        return value

class PredictionResponse(BaseModel):
    prediction: int
    anomaly_probability: float
    confidence: float
    decision_threshold: float
    timestamp: str
    feature_importance: Dict[str, float]

class BatchMetrics(BaseModel):
    metrics: List[CloudMetrics]

# Health check endpoint
@app.get("/")
async def root():
    return {
        "message": "Cloud Anomaly Detection API",
        "status": "running",
        "version": "1.0.0"
    }

@app.get("/health")
async def health_check():
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}

# Single prediction endpoint
@app.post("/predict", response_model=PredictionResponse)
async def predict(metrics: CloudMetrics):
    try:
        # Convert to DataFrame
        input_data = pd.DataFrame([metrics.model_dump()])
        
        # Apply the training-fitted serving transformations
        input_data = engineer_features(input_data)
        if FEATURE_ORDER:
            input_data = input_data[FEATURE_ORDER]
        
        # Make prediction
        probability = float(anomaly_scores("Random Forest", model, input_data)[0])
        prediction = threshold_predictions([probability], DECISION_THRESHOLD)[0]
        
        # Get feature importance
        feature_importance = dict(zip(
            input_data.columns,
            model.feature_importances_
        ))
        
        # Sort and get top 5
        top_features = dict(sorted(
            feature_importance.items(),
            key=lambda x: x[1],
            reverse=True
        )[:5])
        
        logger.info(f"Prediction: {prediction}, Probability: {probability}")
        
        return PredictionResponse(
            prediction=int(prediction),
            anomaly_probability=float(probability),
            confidence=probability if prediction else 1 - probability,
            decision_threshold=DECISION_THRESHOLD,
            timestamp=datetime.now().isoformat(),
            feature_importance=top_features
        )
        
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# Batch prediction endpoint
@app.post("/predict/batch")
async def predict_batch(batch: BatchMetrics):
    try:
        # Convert to DataFrame
        input_data = pd.DataFrame([m.model_dump() for m in batch.metrics])
        
        # Feature engineering
        input_data = engineer_features(input_data)
        if FEATURE_ORDER:
            input_data = input_data[FEATURE_ORDER]
        
        # Restore request order after chronological feature calculation.
        input_data = input_data.sort_index()
        # Make predictions
        probabilities = anomaly_scores("Random Forest", model, input_data)
        predictions = threshold_predictions(probabilities, DECISION_THRESHOLD)
        
        results = []
        for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
            results.append({
                "index": i,
                "prediction": int(pred),
                "anomaly_probability": float(prob),
                "confidence": float(prob if pred else 1 - prob),
                "decision_threshold": DECISION_THRESHOLD
            })
        
        return {
            "total": len(results),
            "anomalies_detected": int(sum(predictions)),
            "results": results
        }
        
    except Exception as e:
        logger.error(f"Batch prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# Model info endpoint
@app.get("/model/info")
async def model_info():
    return {
        "model_type": "Random Forest",
        "n_features": len(model.feature_importances_),
        "n_estimators": model.n_estimators,
        "performance": None,  # This endpoint reports validation only; holdout report is offline.
        "evaluation_status": "validation_only",
        "validation_metrics": validation_report["models"]["Random Forest"]["metrics"],
        "validation_rows": validation_report["rows"],
        "validation_anomaly_count": validation_report["anomaly_count"],
        "validation_decision_rule": validation_report["decision_rule"],
        "decision_threshold": DECISION_THRESHOLD,
        "workload_types": preprocessor["encoder"].categories_[0].tolist(),
        "unknown_user_code": -1,
    }

def engineer_features(df):
    """Use the same fitted transformations as the offline training pipeline."""
    return preprocess_data(df, preprocessor=preprocessor)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)