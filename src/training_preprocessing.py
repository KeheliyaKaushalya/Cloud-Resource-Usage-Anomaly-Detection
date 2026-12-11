"""Leakage-safe offline preprocessing; not yet used by the serving API."""
from __future__ import annotations

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

NUMERIC = ["CPU_Usage", "Memory_Usage", "Disk_IO", "Network_IO"]
CATEGORICAL = ["Workload_Type", "User_ID"]
TARGET = "Anomaly_Label"
FEATURES = NUMERIC + CATEGORICAL + [
    "cpu_rolling_mean", "cpu_rolling_std", "mem_rolling_mean", "hour",
    "day_of_week", "cpu_mem_ratio", "net_disk_ratio",
]
SCALED = [name for name in FEATURES if name not in CATEGORICAL]


def split_by_time(raw: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Split complete timestamp groups, with no overlap between partitions."""
    required = ["Timestamp", *NUMERIC, *CATEGORICAL, TARGET]
    missing = set(required) - set(raw.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    data = raw[required].drop_duplicates().copy()
    data["Timestamp"] = pd.to_datetime(data["Timestamp"], errors="raise")
    if data["Timestamp"].isna().any() or data["User_ID"].isna().any():
        raise ValueError("Timestamp and User_ID are required")
    if not data[TARGET].isin([0, 1]).all():
        raise ValueError("Anomaly_Label must contain only 0 and 1")
    if data.duplicated(["User_ID", "Timestamp"]).any():
        raise ValueError("Ambiguous readings: duplicate user/timestamp pairs")
    data = data.sort_values(["Timestamp", "User_ID"]).reset_index(drop=True)
    times = data["Timestamp"].drop_duplicates().tolist()
    if len(times) < 7:
        raise ValueError("At least seven distinct timestamps are required")
    first, second = times[len(times) * 70 // 100], times[len(times) * 85 // 100]
    return {
        "train": data.loc[data.Timestamp < first].copy(),
        "validation": data.loc[(data.Timestamp >= first) & (data.Timestamp < second)].copy(),
        "test": data.loc[data.Timestamp >= second].copy(),
    }


def engineer_partition(partition: pd.DataFrame, medians: pd.Series) -> pd.DataFrame:
    """Use current and past readings of the same user within this partition."""
    frame = partition.sort_values(["Timestamp", "User_ID"]).copy()
    frame[NUMERIC] = frame[NUMERIC].astype(float).replace([np.inf, -np.inf], np.nan).fillna(medians)
    for col in CATEGORICAL:
        frame[col] = frame[col].fillna("__missing__").astype(str)
    grouped = frame.groupby("User_ID", sort=False)
    frame["cpu_rolling_mean"] = grouped["CPU_Usage"].transform(lambda s: s.rolling(5, min_periods=1).mean())
    frame["cpu_rolling_std"] = grouped["CPU_Usage"].transform(lambda s: s.rolling(5, min_periods=1).std().fillna(0))
    frame["mem_rolling_mean"] = grouped["Memory_Usage"].transform(lambda s: s.rolling(5, min_periods=1).mean())
    frame["hour"] = frame.Timestamp.dt.hour
    frame["day_of_week"] = frame.Timestamp.dt.dayofweek
    frame["cpu_mem_ratio"] = frame.CPU_Usage / (frame.Memory_Usage + 1e-5)
    frame["net_disk_ratio"] = frame.Network_IO / (frame.Disk_IO + 1e-5)
    return frame[FEATURES]


def prepare_training_data(raw: pd.DataFrame, *, random_state: int = 42) -> dict:
    """Fit all learned transformations on train; resample train only."""
    partitions = split_by_time(raw)
    train = partitions["train"]
    medians = train[NUMERIC].astype(float).replace([np.inf, -np.inf], np.nan).median()
    if medians.isna().any():
        raise ValueError("Training data has an entirely missing numeric column")
    engineered = {name: engineer_partition(frame, medians) for name, frame in partitions.items()}
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    encoder.fit(engineered["train"][CATEGORICAL])
    scaler = StandardScaler().fit(engineered["train"][SCALED])
    transformed = {}
    for name, frame in engineered.items():
        features = pd.DataFrame(index=frame.index)
        features[SCALED] = scaler.transform(frame[SCALED])
        features[CATEGORICAL] = encoder.transform(frame[CATEGORICAL])
        transformed[name] = features[FEATURES].reset_index(drop=True)
    labels = {name: frame[TARGET].reset_index(drop=True) for name, frame in partitions.items()}
    counts = labels["train"].value_counts()
    if len(counts) != 2 or counts.min() < 2:
        raise ValueError("Training data must include at least two examples of each class")
    # Do not interpolate category codes as continuous numerical values.
    sampler = SMOTENC(categorical_features=[FEATURES.index(c) for c in CATEGORICAL],
                      random_state=random_state, k_neighbors=min(5, int(counts.min()) - 1))
    x_train, y_train = sampler.fit_resample(transformed["train"], labels["train"])
    metadata = {name: {"rows": len(frame), "start": frame.Timestamp.min().isoformat(),
                       "end": frame.Timestamp.max().isoformat(),
                       "class_counts": {int(k): int(v) for k, v in labels[name].value_counts().items()}}
                for name, frame in partitions.items()}
    return {
        "schema_version": 1, "feature_order": FEATURES.copy(),
        "X_train": x_train, "y_train": y_train,
        "X_train_original": transformed["train"], "y_train_original": labels["train"],
        "X_validation": transformed["validation"], "y_validation": labels["validation"],
        "X_test": transformed["test"], "y_test": labels["test"],
        "scaler": scaler, "encoder": encoder, "medians": medians,
        "split_metadata": metadata,
    }
