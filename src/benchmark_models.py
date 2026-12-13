"""Compare validation-only baselines and imbalance strategies.

Run ``python -m src.benchmark_models`` after building the serving bundle.
The final test partition is never transformed or scored by this experiment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

from src.evaluate import evaluate_predictions, metrics_table
from src.feature_engineering import CATEGORICAL
from src.models import SERVING_PATH, load_serving_bundle
from src.paths import DATA_DIR, OUTPUTS_DIR
from src.preprocess import preprocess_data
from src.training_preprocessing import TARGET, split_by_time


def fit_isolation_forest(X, y, *, normal_only=True, n_estimators=200, contamination=0.1, random_state=42):
    """Fit on original (never resampled) rows, optionally excluding known anomalies.

    Filtering happens AFTER causal feature calculation so history is preserved.
    Labels select the reference population; the estimator itself is unsupervised.
    Keep contamination fixed for a fair comparison; tuning is a separate step.
    """
    labels = np.asarray(y)
    if labels.ndim != 1 or len(labels) != len(X) or not np.isin(labels, [0, 1]).all():
        raise ValueError("Expected aligned binary training labels")
    reference = X.iloc[np.flatnonzero(labels == 0)] if normal_only else X
    if len(reference) < 2:
        raise ValueError("Isolation Forest needs at least two reference readings")
    return IsolationForest(n_estimators=n_estimators, contamination=contamination, random_state=random_state,
                           n_jobs=1).fit(reference)


def validation_inputs(bundle, data_path):
    """Use the same original chronological rows and fitted transforms for all models."""
    path = Path(data_path)
    if hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != bundle["dataset_sha256"]:
        raise ValueError("Dataset fingerprint differs from the serving bundle")
    partitions = split_by_time(pd.read_csv(path))
    inputs = []
    for name in ("train", "validation"):
        raw = partitions[name]
        X = preprocess_data(raw, preprocessor=bundle["preprocessor"])
        y = raw.loc[X.index, TARGET].to_numpy()
        inputs.extend((X, y))
    if not np.array_equal(inputs[3], np.asarray(bundle["y_validation"])):
        raise ValueError("Validation labels differ from the serving bundle")
    return tuple(inputs)


def score_model(model, X, y):
    pred = model.predict(X)
    if isinstance(model, IsolationForest):
        score = -model.decision_function(X)
        pred = (pred == -1).astype(int)
    else:
        score = model.predict_proba(X)[:, list(model.classes_).index(1)]
    return evaluate_predictions(y, pred, score)


def benchmark(bundle, data_path=DATA_DIR / "cloud_dataset.csv"):
    X, y, validation, labels = validation_inputs(bundle, data_path)
    if len(np.unique(y)) != 2:
        raise ValueError("Benchmark training requires both classes")
    models, strategies = {}, {}

    def record(name, model, strategy, fit_rows):
        models[name] = score_model(model, validation, labels)
        strategies[name] = {"training_strategy": strategy, "fit_rows": int(fit_rows)}

    # Existing supervised models are retained: these were trained with SMOTENC.
    smote_rows = 2 * max(np.bincount(y.astype(int)))
    for name in ("Random Forest", "XGBoost"):
        record(f"{name} (SMOTENC)", bundle["models"][name], "SMOTENC", smote_rows)
    record("Isolation Forest (all rows)", fit_isolation_forest(X, y, normal_only=False),
           "original mixed training rows", len(X))
    record("Isolation Forest (normal only)", fit_isolation_forest(X, y),
           "known-normal training rows", (y == 0).sum())
    record("Majority baseline", DummyClassifier(strategy="most_frequent").fit(X, y),
           "original training rows; most frequent label", len(X))
    # One-hot category codes rather than treating their arbitrary order as numeric.
    logistic = make_pipeline(
        ColumnTransformer([("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)],
                          remainder="passthrough"),
        LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42),
    ).fit(X, y)
    record("Logistic regression (balanced)", logistic, "class weights; one-hot categories", len(X))
    rf = RandomForestClassifier(n_estimators=200, max_depth=15, class_weight="balanced",
                                random_state=42, n_jobs=1).fit(X, y)
    record("Random Forest (weighted)", rf, "class_weight=balanced; no resampling", len(X))
    xgb = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05,
                        scale_pos_weight=float((y == 0).sum() / (y == 1).sum()),
                        random_state=42, n_jobs=1, verbosity=0).fit(X, y)
    record("XGBoost (weighted)", xgb, "scale_pos_weight; no resampling", len(X))
    return {"partition": "validation", "decision_rule": "model_default",
            "dataset_sha256": bundle["dataset_sha256"], "library_versions": bundle["library_versions"],
            "training_rows": len(X), "normal_training_rows": int((y == 0).sum()),
            "rows": len(labels), "anomaly_count": int(labels.sum()),
            "anomaly_prevalence": float(labels.mean()), "strategies": strategies,
            "models": models}


def write_benchmark(report, output_dir):
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    table = metrics_table(report).join(pd.DataFrame.from_dict(report["strategies"], orient="index"))
    table.to_csv(path / "validation_benchmarks.csv")
    (path / "validation_benchmarks.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=SERVING_PATH)
    parser.add_argument("--data", type=Path, default=DATA_DIR / "cloud_dataset.csv")
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR / "leakage_free" / "benchmarks")
    args = parser.parse_args()
    report = benchmark(load_serving_bundle(args.bundle), args.data)
    print(metrics_table(report)[["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision", "fp", "fn"]].round(4).to_string())
    print(f"Validation benchmarks written to {write_benchmark(report, args.output_dir)}")


if __name__ == "__main__":
    main()
