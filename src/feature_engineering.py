"""Shared, stateless feature calculations for offline and serving workflows.

Profiles are explicit so legacy artifacts cannot silently inherit a new feature
contract. Encoding, scaling and resampling belong to separate preprocessing steps.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

NUMERIC = ["CPU_Usage", "Memory_Usage", "Disk_IO", "Network_IO"]
CATEGORICAL = ["Workload_Type", "User_ID"]
FEATURES = NUMERIC + CATEGORICAL + [
    "cpu_rolling_mean", "cpu_rolling_std", "mem_rolling_mean", "hour",
    "day_of_week", "cpu_mem_ratio", "net_disk_ratio",
]


@dataclass(frozen=True)
class FeatureProfile:
    window: int
    epsilon: float
    per_user: bool


# New offline experiment: causal rolling windows within each user.
TRAINING_PROFILE = FeatureProfile(window=5, epsilon=1e-5, per_user=True)
# Preserve the existing API's numerical contract until serving is migrated.
LEGACY_API_PROFILE = FeatureProfile(window=3, epsilon=1e-6, per_user=False)
# Original notebook that generated the currently deployed model artifacts.
LEGACY_MODEL_PROFILE = FeatureProfile(window=5, epsilon=1e-5, per_user=False)


def engineer_features(raw: pd.DataFrame, *, profile: FeatureProfile = TRAINING_PROFILE) -> pd.DataFrame:
    """Return ordered, unencoded features; preserve source indices, not input order.

    Accept either timestamp spelling, never both. Rolling windows include the
    current reading and available preceding readings only. No cross-call history
    is maintained; callers supply the desired history or partition.
    """
    missing = [col for col in NUMERIC + CATEGORICAL if col not in raw.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")
    timestamps = [col for col in ("Timestamp", "timestamp") if col in raw.columns]
    if len(timestamps) != 1:
        raise ValueError("Provide exactly one timestamp column: Timestamp or timestamp")
    timestamp = timestamps[0]
    frame = raw.copy()
    frame[timestamp] = pd.to_datetime(frame[timestamp], errors="raise")
    if frame[timestamp].isna().any():
        raise ValueError("Timestamp cannot be missing")
    order = [timestamp, "User_ID"] if profile.per_user else [timestamp]
    frame = frame.sort_values(order, kind="stable")

    def rolling(column: str, *, std: bool = False) -> pd.Series:
        def calculate(series: pd.Series) -> pd.Series:
            window = series.rolling(profile.window, min_periods=1)
            return window.std().fillna(0) if std else window.mean()

        if profile.per_user:
            return frame.groupby("User_ID", sort=False, dropna=False)[column].transform(calculate)
        return calculate(frame[column])

    frame["cpu_rolling_mean"] = rolling("CPU_Usage")
    frame["cpu_rolling_std"] = rolling("CPU_Usage", std=True)
    frame["mem_rolling_mean"] = rolling("Memory_Usage")
    frame["hour"] = frame[timestamp].dt.hour
    frame["day_of_week"] = frame[timestamp].dt.dayofweek
    frame["cpu_mem_ratio"] = frame["CPU_Usage"] / (frame["Memory_Usage"] + profile.epsilon)
    frame["net_disk_ratio"] = frame["Network_IO"] / (frame["Disk_IO"] + profile.epsilon)
    return frame[FEATURES]
