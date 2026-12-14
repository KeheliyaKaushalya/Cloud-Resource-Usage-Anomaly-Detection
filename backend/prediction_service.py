"""Model inference and metadata, without dependencies on FastAPI or HTTP."""
from copy import deepcopy
from datetime import datetime
import logging

import numpy as np
import pandas as pd

from src.evaluate import evaluate_bundle
from src.model_registry import load_serving_snapshot
from src.preprocess import preprocess_data
from src.thresholds import anomaly_scores, threshold_predictions

logger = logging.getLogger(__name__)
MODEL_NAME = "Random Forest"


class PredictionService:
    """One matched serving contract per application lifespan.

    Readings and feature frames are local to each invocation; the fitted model
    and transformations are reused without fitting or mutating their state.
    """

    def __init__(self, bundle, *, bundle_sha256=None, model_source=None):
        self.bundle_sha256 = bundle_sha256
        self.model_source = model_source
        self.model = bundle["models"][MODEL_NAME]
        self.preprocessor = bundle["preprocessor"]
        self.validation_report = evaluate_bundle(bundle)
        self.decision_threshold = bundle["threshold_policy"]["models"][MODEL_NAME]["threshold"]
        self.feature_order = list(getattr(self.model, "feature_names_in_", []))
        self.workload_types = tuple(self.preprocessor["encoder"].categories_[0].tolist())

    @classmethod
    def load(cls):
        """Load and validate the trusted repository bundle once at startup."""
        bundle, version, source = load_serving_snapshot()
        return cls(bundle, bundle_sha256=version, model_source=source)

    def _score_readings(self, readings):
        frame = preprocess_data(pd.DataFrame(readings), preprocessor=self.preprocessor)
        if self.feature_order:
            frame = frame[self.feature_order]
        # Preserve request indices through chronological rolling calculations.
        frame = frame.sort_index()
        probabilities = anomaly_scores(MODEL_NAME, self.model, frame)
        if (probabilities.shape != (len(readings),)
                or not np.isfinite(probabilities).all()
                or np.any((probabilities < 0) | (probabilities > 1))):
            raise ValueError("Model returned invalid prediction scores")
        predictions = threshold_predictions(probabilities, self.decision_threshold)
        results = [
            {
                "prediction": int(pred),
                "anomaly_probability": float(prob),
                "confidence": float(prob if pred else 1 - prob),
                "decision_threshold": self.decision_threshold,
            }
            for pred, prob in zip(predictions, probabilities)
        ]
        return results, frame

    def predict(self, reading, *, explain=False):
        results, frame = self._score_readings([reading])
        result = results[0]
        importance = sorted(zip(frame.columns, self.model.feature_importances_),
                            key=lambda item: item[1], reverse=True)[:5]
        logger.info("Prediction: %s, Probability: %s", result["prediction"], result["anomaly_probability"])
        response = {
            **result,
            "timestamp": datetime.now().isoformat(),
            "feature_importance": {name: float(value) for name, value in importance},
        }
        if explain:
            from backend.explanations import explain_probability
            response["explanation"] = explain_probability(self.model, frame, result["anomaly_probability"])
        return response

    def predict_batch(self, readings):
        results, _ = self._score_readings(readings)
        return {
            "total": len(results),
            "anomalies_detected": sum(row["prediction"] for row in results),
            "results": [{"index": i, **row} for i, row in enumerate(results)],
        }

    def model_info(self):
        report = self.validation_report
        return {
            "model_type": MODEL_NAME,
            "bundle_sha256": self.bundle_sha256,
            "model_source": self.model_source,
            "n_features": len(self.model.feature_importances_),
            "n_estimators": self.model.n_estimators,
            "performance": None,
            "evaluation_status": "validation_only",
            "validation_metrics": deepcopy(report["models"][MODEL_NAME]["metrics"]),
            "validation_rows": report["rows"],
            "validation_anomaly_count": report["anomaly_count"],
            "validation_decision_rule": report["decision_rule"],
            "decision_threshold": self.decision_threshold,
            "workload_types": list(self.workload_types),
            "unknown_user_code": -1,
        }
