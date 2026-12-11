"""Adapters for legacy serving artifacts; shared feature calculations live elsewhere."""
from __future__ import annotations

import pandas as pd

from src.feature_engineering import (
    CATEGORICAL, FEATURES, NUMERIC, LEGACY_API_PROFILE, LEGACY_MODEL_PROFILE,
    engineer_features,
)

REQUIRED_COLUMNS = NUMERIC + CATEGORICAL + ["timestamp"]
FEATURE_ORDER = FEATURES.copy()


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """Preserve the legacy API's input schema and encoding for now."""
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")
    processed = engineer_features(df, profile=LEGACY_API_PROFILE)
    workload_map = {"Batch": 0, "Interactive": 1, "Streaming": 2}
    processed["Workload_Type"] = processed["Workload_Type"].map(workload_map).fillna(-1).astype(int)
    processed["User_ID"] = processed["User_ID"].astype("category").cat.codes
    return processed


def dashboard_features(reading: pd.DataFrame, *, encoders, scaler, feature_names=None) -> pd.DataFrame:
    """Prepare a single reading for the legacy dashboard models.

    Use the original model's feature formula and saved encoders/scaler. A lone
    reading has no history: its rolling means equal its readings and std is zero.
    Never invent missing features or silently encode unknown categories as zero.
    """
    if len(reading) != 1:
        raise ValueError("Dashboard prediction requires exactly one reading")
    frame = engineer_features(reading, profile=LEGACY_MODEL_PROFILE)
    for column in CATEGORICAL:
        if column not in encoders:
            raise ValueError(f"Missing saved encoder: {column}")
        frame[column] = encoders[column].transform(frame[column].astype(str))
    order = list(feature_names) if feature_names is not None else list(
        getattr(scaler, "feature_names_in_", FEATURES))
    if len(order) != len(FEATURES) or set(order) != set(FEATURES):
        raise ValueError("Saved feature schema does not match the legacy feature contract")
    if hasattr(scaler, "feature_names_in_") and list(scaler.feature_names_in_) != order:
        raise ValueError("Saved scaler and feature order disagree")
    return pd.DataFrame(scaler.transform(frame[order]), columns=order, index=frame.index)
