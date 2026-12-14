"""Descriptive distribution monitoring, independent of inference and training."""
from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.feature_engineering import CATEGORICAL, NUMERIC
from src.training_preprocessing import split_by_time
from src.thresholds import threshold_predictions

MODEL = "Random Forest"
MIN_ROWS = 100
MAX_ROWS = 10000
EPSILON = 1e-6


def _numeric(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Expected nonempty finite numeric observations")
    return values


def _categories(values):
    values = list(values)
    if not values or any(not isinstance(v, str) or not v.strip() for v in values):
        raise ValueError("Expected nonempty categorical observations")
    return np.asarray(values, dtype=str)


def psi(reference_counts, current_counts):
    """PSI with normalized epsilon smoothing, including empty bins."""
    a, b = (np.asarray(v, dtype=float) for v in (reference_counts, current_counts))
    if (a.ndim != 1 or a.shape != b.shape or not len(a)
            or not np.isfinite(a).all() or not np.isfinite(b).all()
            or (a < 0).any() or (b < 0).any() or a.sum() <= 0 or b.sum() <= 0):
        raise ValueError("Invalid aligned distribution counts")
    p, q = a / a.sum(), b / b.sum()
    p, q = p + EPSILON, q + EPSILON
    p, q = p / p.sum(), q / q.sum()
    return max(0.0, float(np.sum((q - p) * np.log(q / p))))


def severity(value):
    if value >= .25:
        return "high"
    if value >= .10:
        return "moderate"
    return "low"


def numeric_drift(reference, current):
    a, b = _numeric(reference), _numeric(current)
    # Frozen reference quantiles; special point-mass handling for constant data.
    cuts = np.unique(np.quantile(a, np.arange(1, 10) / 10))
    cuts = cuts[(cuts > a.min()) & (cuts < a.max())]
    if a.min() == a.max():
        point = a[0]
        def counts(v):
            return np.array([(v < point).sum(), (v == point).sum(), (v > point).sum()])
        bins = {"kind": "constant", "value": float(point)}
    else:
        # Explicit underflow and overflow buckets detect out-of-support values,
        # including when quantiles collapse due to many tied observations.
        def counts(v):
            inside = v[(v > a.min()) & (v < a.max())]
            interior = np.bincount(np.searchsorted(cuts, inside, side="right"), minlength=len(cuts)+1)
            return np.r_[(v < a.min()).sum(), (v == a.min()).sum(), interior,
                         (v == a.max()).sum(), (v > a.max()).sum()]
        bins = {"kind": "reference_quantiles", "cuts": cuts.tolist(),
                "minimum": float(a.min()), "maximum": float(a.max()),
                "bin_order": "below minimum, minimum, interior quantile bins, maximum, above maximum"}
    ac, bc = counts(a), counts(b)
    value = psi(ac, bc)
    ks = ks_2samp(a, b, method="exact" if min(len(a), len(b)) < 2 else "asymp")
    return {"kind": "numeric", "psi": value, "severity": severity(value),
            "ks_statistic": float(ks.statistic), "ks_pvalue_descriptive": float(ks.pvalue),
            "reference_mean": float(a.mean()), "current_mean": float(b.mean()),
            "reference_median": float(np.median(a)), "current_median": float(np.median(b)),
            "outside_reference_fraction": float(np.mean((b < a.min()) | (b > a.max()))),
            "bins": bins, "reference_counts": ac.tolist(), "current_counts": bc.tolist()}


def categorical_drift(reference, current):
    a, b = _categories(reference), _categories(current)
    levels, ac = np.unique(a, return_counts=True)
    bc = np.array([(b == level).sum() for level in levels])
    unknown = int(len(b) - bc.sum())
    ac, bc = np.r_[ac, 0], np.r_[bc, unknown]
    value = psi(ac, bc)
    # Do not expose raw user identifiers in reports.
    return {"kind": "categorical", "psi": value, "severity": severity(value),
            "total_variation": float(.5 * np.abs(ac / len(a) - bc / len(b)).sum()),
            "reference_category_count": len(levels), "current_category_count": len(np.unique(b)),
            "unseen_category_fraction": unknown / len(b),
            "reference_counts": ac.tolist(), "current_counts": bc.tolist(),
            "bin_order": "sorted reference categories, then unseen (names omitted)"}


def load_reference(bundle, data_path):
    """Use verified original, unresampled training rows, never the holdout."""
    raw = Path(data_path).read_bytes()
    fingerprint = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
    if fingerprint != bundle["dataset_sha256"]:
        raise ValueError("Dataset fingerprint differs from selected bundle")
    train = split_by_time(pd.read_csv(BytesIO(raw)))["train"]
    meta = bundle["split_metadata"]["train"]
    if (len(train) != meta["rows"] or train.Timestamp.min().isoformat() != meta["start"]
            or train.Timestamp.max().isoformat() != meta["end"]):
        raise ValueError("Training reference differs from selected bundle")
    for name in NUMERIC:
        _numeric(train[name])
    for name in CATEGORICAL:
        _categories(train[name])
    return train


def _score_reference(bundle):
    values = _numeric(bundle["validation_results"][MODEL]["proba"])
    threshold = float(bundle["threshold_policy"]["models"][MODEL]["threshold"])
    if (len(values) != bundle["split_metadata"]["validation"]["rows"]
            or ((values < 0) | (values > 1)).any() or not 0 <= threshold <= 1):
        raise ValueError("Invalid saved validation scores or threshold")
    return values, threshold


def build_report(bundle, reference, current, *, minimum_rows=MIN_ROWS):
    """Raw input drift vs train; score drift vs saved validation, not holdout.

    ``current`` is the exact selected model's persisted readings, normalized to
    training column names. Insufficient samples produce no severity verdict.
    """
    if not 20 <= minimum_rows <= MAX_ROWS:
        raise ValueError("Minimum rows must be between 20 and 10000")
    scores, threshold = _score_reference(bundle)
    result = {"reference_partition": "train", "reference_rows": len(reference),
              "reference_start": reference.Timestamp.min().isoformat(),
              "reference_end": reference.Timestamp.max().isoformat(),
              "score_reference_partition": "validation", "score_reference_rows": len(scores),
              "dataset_sha256": bundle["dataset_sha256"], "current_rows": len(current),
              "minimum_rows": minimum_rows, "decision_threshold": threshold,
              "psi_thresholds": {"moderate": .10, "high": .25},
              "reference_out_of_api_range": {
                  name: int(((reference[name] < 0) | (reference[name] > (100 if name in NUMERIC[:2] else 1e12))).sum())
                  for name in NUMERIC},
              "status": "insufficient_data", "features": {}, "prediction_distribution": None}
    if len(current) < minimum_rows:
        return result
    prob = _numeric(current["anomaly_probability"])
    labels = _numeric(current["prediction"])
    thresholds = _numeric(current["decision_threshold"])
    if (((prob < 0) | (prob > 1)).any() or not np.allclose(thresholds, threshold, atol=1e-12, rtol=0)
            or not np.array_equal(labels, threshold_predictions(prob, threshold))):
        raise ValueError("Current scores or labels disagree with selected model policy")
    features = {name: numeric_drift(reference[name], current[name]) for name in NUMERIC}
    features.update({name: categorical_drift(reference[name], current[name]) for name in CATEGORICAL})
    distribution = numeric_drift(scores, prob)
    baseline_rate = float(threshold_predictions(scores, threshold).mean())
    current_rate = float(labels.mean())
    distribution.update({"reference_anomaly_rate": baseline_rate, "current_anomaly_rate": current_rate,
                         "anomaly_rate_change": current_rate - baseline_rate})
    result.update(status="high" if any(v["severity"] == "high" for v in [*features.values(), distribution])
                  else "moderate" if any(v["severity"] == "moderate" for v in [*features.values(), distribution])
                  else "low", features=features, prediction_distribution=distribution)
    return result
