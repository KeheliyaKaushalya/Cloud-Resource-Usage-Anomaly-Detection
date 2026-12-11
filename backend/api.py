from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, field_validator
import joblib
import os
from src.paths import OUTPUTS_DIR
import pandas as pd
import numpy as np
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
    results_path = OUTPUTS_DIR / "model_results.pkl"
    preprocessed_path = OUTPUTS_DIR / "preprocessed_data.pkl"

    if not os.path.exists(results_path):
        raise FileNotFoundError(f"Missing model artifacts: {results_path}")
    if not os.path.exists(preprocessed_path):
        raise FileNotFoundError(f"Missing preprocessing artifacts: {preprocessed_path}")

    with open(results_path, "rb") as f:
        model_results = joblib.load(f)
    with open(preprocessed_path, "rb") as f:
        preprocessed_data = joblib.load(f)

    model_bundle = model_results.get("Random Forest")
    if not model_bundle or "model" not in model_bundle:
        raise ValueError("Random Forest model is missing from outputs/model_results.pkl")

    return model_bundle["model"], preprocessed_data


model, preprocessor = load_artifacts()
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
        allowed = {"Batch", "Interactive", "Streaming"}
        if value not in allowed:
            raise ValueError(f"must be one of {sorted(allowed)}")
        return value

class PredictionResponse(BaseModel):
    prediction: int
    anomaly_probability: float
    confidence: float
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
        
        # Feature engineering (same as training)
        input_data = engineer_features(input_data)
        if FEATURE_ORDER:
            input_data = input_data[FEATURE_ORDER]
        
        # Make prediction
        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]
        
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
        
        logger.info(f"Prediction: {prediction}, Probability: {probabilities[1]}")
        
        return PredictionResponse(
            prediction=int(prediction),
            anomaly_probability=float(probabilities[1]),
            confidence=float(max(probabilities)),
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
        
        # Make predictions
        predictions = model.predict(input_data)
        probabilities = model.predict_proba(input_data)
        
        results = []
        for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
            results.append({
                "index": i,
                "prediction": int(pred),
                "anomaly_probability": float(prob[1]),
                "confidence": float(max(prob))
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
        "trained_date": "2026-04-27",  # Replace with actual
        "performance": {
            "accuracy": 0.9998,
            "auc_roc": 1.0000,
            "precision": 1.0000,
            "recall": 1.0000
        }
    }

def engineer_features(df):
    """Apply same feature engineering as training"""
    # Time-based features
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    
    # Rolling statistics
    df = df.sort_values('timestamp')
    df['cpu_rolling_mean'] = df['CPU_Usage'].rolling(window=3, min_periods=1).mean()
    df['cpu_rolling_std'] = df['CPU_Usage'].rolling(window=3, min_periods=1).std().fillna(0)
    df['mem_rolling_mean'] = df['Memory_Usage'].rolling(window=3, min_periods=1).mean()
    
    # Ratio features
    df['cpu_mem_ratio'] = df['CPU_Usage'] / (df['Memory_Usage'] + 1e-6)
    df['net_disk_ratio'] = df['Network_IO'] / (df['Disk_IO'] + 1e-6)
    
    # Encode categorical
    workload_map = {'Batch': 0, 'Interactive': 1, 'Streaming': 2}
    df['Workload_Type'] = df['Workload_Type'].map(workload_map)
    df['Workload_Type'] = df['Workload_Type'].fillna(-1).astype(int)
    
    # Label encode User_ID
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    df['User_ID'] = le.fit_transform(df['User_ID'])
    
    # Drop timestamp
    df = df.drop('timestamp', axis=1)
    
    return df

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)