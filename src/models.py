"""Load the matched serving model and preprocessing bundle from trusted files."""
from __future__ import annotations

from importlib.metadata import version
from pathlib import Path

import joblib
from src.feature_engineering import FEATURES, CATEGORICAL, TRAINING_PROFILE
from src.paths import OUTPUTS_DIR
from src.preprocess import SCALED
from src.thresholds import validate_policy

SERVING_PATH = OUTPUTS_DIR / "serving_bundle.pkl"
LIBRARIES = ("numpy", "pandas", "scipy", "scikit-learn", "xgboost", "joblib", "imbalanced-learn")


def library_versions():
    return {name: version(name) for name in LIBRARIES}


def load_serving_bundle(path: str | Path = SERVING_PATH):
    """Reject incompatible contracts; do not fall back to legacy models."""
    bundle = joblib.load(path)  # Trusted repository artifact only.
    if not isinstance(bundle, dict) or bundle.get("schema_version") != 1:
        raise ValueError("Invalid serving bundle schema")
    if bundle.get("library_versions") != library_versions():
        raise ValueError("Serving bundle library versions differ; install pinned requirements or regenerate")
    p = bundle["preprocessor"]
    if (p["feature_order"] != FEATURES or p["profile"] != vars(TRAINING_PROFILE)
            or list(p["encoder"].feature_names_in_) != CATEGORICAL
            or list(p["scaler"].feature_names_in_) != SCALED):
        raise ValueError("Serving bundle feature schema is incompatible")
    if set(bundle["models"]) != {"Random Forest", "XGBoost", "Isolation Forest"}:
        raise ValueError("Serving bundle model set is incomplete")
    for model in bundle["models"].values():
        if list(model.feature_names_in_) != FEATURES:
            raise ValueError("Model feature schema is incompatible")
    validate_policy(bundle)
    return bundle


def load_model(path: str | Path = SERVING_PATH):
    return load_serving_bundle(path)["models"]["Random Forest"]
