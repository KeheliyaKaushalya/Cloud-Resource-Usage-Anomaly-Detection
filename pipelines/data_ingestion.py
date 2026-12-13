"""Read and validate a labeled CSV snapshot for offline training."""
from __future__ import annotations

from dataclasses import dataclass
import csv
import hashlib
from io import BytesIO, StringIO
from pathlib import Path

import numpy as np
import pandas as pd

from src.feature_engineering import NUMERIC
from src.training_preprocessing import TARGET, split_by_time


@dataclass(frozen=True)
class TrainingInput:
    frame: pd.DataFrame
    sha256: str
    quality: dict


def ingest_training_data(path: str | Path) -> TrainingInput:
    """Parse and fingerprint the same bytes; fail before fitting invalid data.

    Preserve the existing imputation and exact-duplicate policy. Report physical
    range violations rather than silently changing the historical dataset.
    """
    raw = Path(path).read_bytes().replace(b"\r\n", b"\n")
    header = next(csv.reader(StringIO(raw.decode("utf-8-sig"))), [])
    if not header or len(header) != len(set(header)):
        raise ValueError("CSV must have a nonempty, unique column header")
    frame = pd.read_csv(BytesIO(raw))
    if frame.empty:
        raise ValueError("Training CSV is empty")
    partitions = split_by_time(frame)
    for name in ("train", "validation"):
        counts = partitions[name][TARGET].value_counts()
        if len(counts) != 2 or (name == "train" and counts.min() < 2):
            raise ValueError(f"{name} requires both classes (at least two per class for train)")
    numeric = frame[NUMERIC].apply(pd.to_numeric, errors="raise")
    finite = numeric.replace([np.inf, -np.inf], np.nan)
    train_numeric = partitions["train"][NUMERIC].astype(float).replace([np.inf, -np.inf], np.nan)
    if train_numeric.isna().all().any():
        raise ValueError("Training data has an entirely missing numeric column")
    quality = {
        "input_rows": len(frame),
        "exact_duplicates_removed": len(frame) - sum(map(len, partitions.values())),
        "missing_or_nonfinite_numeric": {c: int(finite[c].isna().sum()) for c in NUMERIC},
        "negative_numeric": {c: int((finite[c] < 0).sum()) for c in NUMERIC},
        "percentage_above_100": {c: int((finite[c] > 100).sum()) for c in ("CPU_Usage", "Memory_Usage")},
        "missing_workload": int(frame["Workload_Type"].isna().sum()),
    }
    return TrainingInput(frame, hashlib.sha256(raw).hexdigest(), quality)
