from __future__ import annotations

import pandas as pd


REQUIRED_COLUMNS = [
	"CPU_Usage",
	"Memory_Usage",
	"Disk_IO",
	"Network_IO",
	"Workload_Type",
	"User_ID",
	"timestamp",
]

FEATURE_ORDER = [
	"CPU_Usage",
	"Memory_Usage",
	"Disk_IO",
	"Network_IO",
	"Workload_Type",
	"User_ID",
	"cpu_rolling_mean",
	"cpu_rolling_std",
	"mem_rolling_mean",
	"hour",
	"day_of_week",
	"cpu_mem_ratio",
	"net_disk_ratio",
]


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
	"""Validate and transform input data for inference."""
	missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
	if missing:
		raise KeyError(f"Missing required columns: {missing}")

	processed = df.copy()
	processed["timestamp"] = pd.to_datetime(processed["timestamp"])
	processed["hour"] = processed["timestamp"].dt.hour
	processed["day_of_week"] = processed["timestamp"].dt.dayofweek
	processed = processed.sort_values("timestamp")

	processed["cpu_rolling_mean"] = processed["CPU_Usage"].rolling(window=3, min_periods=1).mean()
	processed["cpu_rolling_std"] = processed["CPU_Usage"].rolling(window=3, min_periods=1).std().fillna(0)
	processed["mem_rolling_mean"] = processed["Memory_Usage"].rolling(window=3, min_periods=1).mean()
	processed["cpu_mem_ratio"] = processed["CPU_Usage"] / (processed["Memory_Usage"] + 1e-6)
	processed["net_disk_ratio"] = processed["Network_IO"] / (processed["Disk_IO"] + 1e-6)

	workload_map = {"Batch": 0, "Interactive": 1, "Streaming": 2}
	processed["Workload_Type"] = processed["Workload_Type"].map(workload_map).fillna(-1).astype(int)

	processed["User_ID"] = processed["User_ID"].astype("category").cat.codes
	processed = processed.drop(columns=["timestamp"])
	processed = processed[FEATURE_ORDER]
	return processed
