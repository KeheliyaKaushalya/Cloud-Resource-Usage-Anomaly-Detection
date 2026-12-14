"""Shared model training implementation and explicit legacy artifact rebuild."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import logging
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

from pipelines.data_ingestion import TrainingInput, ingest_training_data
from src.benchmark_models import fit_isolation_forest
from src.feature_engineering import TRAINING_PROFILE
from src.models import SERVING_PATH, library_versions, load_serving_bundle
from src.paths import DATA_DIR
from src.training_preprocessing import prepare_training_data
from src.thresholds import freeze_thresholds

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainingConfig:
    random_state: int = 42
    rf_estimators: int = 200
    rf_max_depth: int = 15
    xgb_estimators: int = 300
    xgb_max_depth: int = 6
    xgb_learning_rate: float = 0.05
    if_estimators: int = 200
    if_contamination: float = 0.1

    def __post_init__(self):
        if type(self.random_state) is not int or not 0 <= self.random_state <= 2**32 - 1:
            raise ValueError("random_state must be an integer between 0 and 2**32-1")
        for name in ("rf_estimators", "rf_max_depth", "xgb_estimators", "xgb_max_depth", "if_estimators"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not 0 < self.xgb_learning_rate <= 1:
            raise ValueError("xgb_learning_rate must be in (0, 1]")
        if not 0 < self.if_contamination <= 0.5:
            raise ValueError("if_contamination must be in (0, 0.5]")


def fit_model(name, data, config: TrainingConfig):
    """Fit one model with the same training contract used by candidate builds."""
    if name == "Random Forest":
        model = RandomForestClassifier(n_estimators=config.rf_estimators, max_depth=config.rf_max_depth,
                                       random_state=config.random_state, n_jobs=1)
    elif name == "XGBoost":
        model = XGBClassifier(n_estimators=config.xgb_estimators, max_depth=config.xgb_max_depth,
                              learning_rate=config.xgb_learning_rate, random_state=config.random_state,
                              n_jobs=1, verbosity=0)
    elif name == "Isolation Forest":
        return fit_isolation_forest(data["X_train_original"], data["y_train_original"],
                                    n_estimators=config.if_estimators,
                                    contamination=config.if_contamination,
                                    random_state=config.random_state)
    else:
        raise ValueError(f"Unknown model: {name}")
    return model.fit(data["X_train"], data["y_train"])


def train_bundle(source: TrainingInput, config: TrainingConfig = TrainingConfig()):
    """Fit on train, score validation and freeze policy; never transform test features."""
    data = prepare_training_data(source.frame, random_state=config.random_state, include_test=False)
    models = {name: fit_model(name, data, config) for name in
              ("Random Forest", "XGBoost", "Isolation Forest")}
    results = {}
    for name, model in models.items():
        X = data["X_validation"]
        predictions = model.predict(X)
        if name == "Isolation Forest":
            predictions = (predictions == -1).astype(int)
            scores = -model.decision_function(X)
        else:
            scores = model.predict_proba(X)[:, 1]
        results[name] = {"preds": predictions, "proba": scores,
                         "auc": float(roc_auc_score(data["y_validation"], scores))}
        log.info("%s validation ROC-AUC: %.6f", name, results[name]["auc"])
    bundle = {
        "schema_version": 1, "library_versions": library_versions(),
        "dataset_sha256": source.sha256, "split_metadata": data["split_metadata"],
        "preprocessor": {**{k: data[k] for k in ("feature_order", "encoder", "scaler", "medians")},
                         "profile": vars(TRAINING_PROFILE)},
        "models": models, "validation_results": results,
        "training_strategies": {"Random Forest": "SMOTENC", "XGBoost": "SMOTENC",
                                "Isolation Forest": "known-normal original training rows"},
        "training_config": asdict(config), "y_validation": data["y_validation"],
    }
    bundle["threshold_policy"] = freeze_thresholds(bundle)
    return bundle


def save_bundle(bundle, output_path):
    """Validate the serialized artifact before atomically replacing its destination."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output_path.parent, prefix=".bundle-", suffix=".pkl", delete=False) as file:
        temporary = Path(file.name)
    try:
        joblib.dump(bundle, temporary, compress=3)
        load_serving_bundle(temporary)
        os.replace(temporary, output_path)
    finally:
        temporary.unlink(missing_ok=True)
    return output_path


def build_bundle(data_path=DATA_DIR / "cloud_dataset.csv", output_path=SERVING_PATH):
    """Legacy explicit rebuild; use candidate training for ordinary experiments."""
    return save_bundle(train_bundle(ingest_training_data(data_path)), output_path)


if __name__ == "__main__":
    # Preserve the explicit legacy migration entry point. This overwrites the
    # active artifact; candidate training is the recommended workflow.
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    print(build_bundle())
