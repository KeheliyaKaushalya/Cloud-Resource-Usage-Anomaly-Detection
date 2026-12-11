"""Shared fitted preprocessing for training and serving; never fit during inference."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.feature_engineering import CATEGORICAL, FEATURES, NUMERIC, TRAINING_PROFILE, engineer_features

REQUIRED_COLUMNS = NUMERIC + CATEGORICAL + ["timestamp"]
FEATURE_ORDER = FEATURES.copy()
SCALED = [name for name in FEATURES if name not in CATEGORICAL]


def prepare_features(raw: pd.DataFrame, medians: pd.Series) -> pd.DataFrame:
    """Impute with training statistics and compute causal per-user features."""
    missing = [col for col in NUMERIC + CATEGORICAL if col not in raw]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")
    if not any(col in raw for col in ("Timestamp", "timestamp")):
        raise KeyError("Missing required column: timestamp")
    frame = raw.copy()
    frame[NUMERIC] = frame[NUMERIC].astype(float).replace([np.inf, -np.inf], np.nan).fillna(medians)
    for col in CATEGORICAL:
        frame[col] = frame[col].fillna("__missing__").astype(str)
    return engineer_features(frame, profile=TRAINING_PROFILE)


def transform_engineered(frame: pd.DataFrame, *, encoder, scaler) -> pd.DataFrame:
    """Scale numerical features only; apply training-fitted categorical codes."""
    if list(encoder.feature_names_in_) != CATEGORICAL or list(scaler.feature_names_in_) != SCALED:
        raise ValueError("Saved transformation feature schema is incompatible")
    result = pd.DataFrame(index=frame.index)
    result[SCALED] = scaler.transform(frame[SCALED])
    result[CATEGORICAL] = encoder.transform(frame[CATEGORICAL])
    return result[FEATURES]


def preprocess_data(df: pd.DataFrame, *, preprocessor=None) -> pd.DataFrame:
    """Transform supplied readings with the fitted serving contract, in time order.

    Unknown categories receive the training encoder's -1 sentinel. The API
    additionally restricts workload types to the categories learned in training.
    Rolling history is request-local; no fit or resampling occurs here.
    """
    if preprocessor is None:
        from src.models import load_serving_bundle
        preprocessor = load_serving_bundle()["preprocessor"]
    if preprocessor["feature_order"] != FEATURES:
        raise ValueError("Saved feature schema is incompatible")
    frame = prepare_features(df, preprocessor["medians"])
    return transform_engineered(frame, encoder=preprocessor["encoder"], scaler=preprocessor["scaler"])


def dashboard_features(reading: pd.DataFrame, *, preprocessor) -> pd.DataFrame:
    """Single-reading dashboard simulation using the same serving contract."""
    if len(reading) != 1:
        raise ValueError("Dashboard prediction requires exactly one reading")
    return preprocess_data(reading, preprocessor=preprocessor)
