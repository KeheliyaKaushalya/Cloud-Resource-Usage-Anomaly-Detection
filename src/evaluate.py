"""Reproducible binary anomaly metrics; higher scores must mean more anomalous.

Run ``python -m src.evaluate`` to rescore the validation partition only.
No model fitting, threshold tuning, or final test scoring takes place here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, auc, average_precision_score, balanced_accuracy_score,
    classification_report, confusion_matrix, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score, roc_curve,
)

from src.paths import DATA_DIR, OUTPUTS_DIR


def evaluate_predictions(y_true, predictions, scores):
    """Calculate label and ranking metrics from aligned binary observations.

    Scores can be probabilities or arbitrary finite anomaly scores. Undefined
    precision/F1 (no predicted positives) is reported as zero. Both actual
    classes are required for meaningful ROC and precision-recall comparisons.
    """
    y, pred, score = map(np.asarray, (y_true, predictions, scores))
    if any(a.ndim != 1 for a in (y, pred, score)) or not len(y) or not (len(y) == len(pred) == len(score)):
        raise ValueError("Expected nonempty, aligned one-dimensional arrays")
    if not np.isin(y, [0, 1]).all() or not np.isin(pred, [0, 1]).all():
        raise ValueError("Labels and predictions must be binary (0 or 1)")
    if len(np.unique(y)) != 2:
        raise ValueError("Evaluation requires both actual classes")
    score = score.astype(float)
    if not np.isfinite(score).all():
        raise ValueError("Anomaly scores must be finite")
    tn, fp, fn, tp = map(int, confusion_matrix(y, pred, labels=[0, 1]).ravel())
    fpr, tpr, _ = roc_curve(y, score)
    precision, recall, _ = precision_recall_curve(y, score)
    metrics = {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "specificity": tn / (tn + fp),
        "false_positive_rate": fp / (tn + fp),
        "false_negative_rate": fn / (fn + tp),
        "roc_auc": float(roc_auc_score(y, score)),
        "pr_auc": float(auc(recall, precision)),
        "average_precision": float(average_precision_score(y, score)),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }
    return {
        "metrics": metrics,
        "classification_report": classification_report(y, pred, labels=[0, 1],
            target_names=["Normal", "Anomaly"], output_dict=True, zero_division=0),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "pr_curve": {"precision": precision.tolist(), "recall": recall.tolist()},
    }


def evaluate_bundle(bundle, *, validation_results=None):
    """Calculate reports from a matched bundle's saved validation outputs."""
    y = bundle["y_validation"]
    results = bundle["validation_results"] if validation_results is None else validation_results
    if set(results) != set(bundle["models"]):
        raise ValueError("Validation results must cover every bundled model")
    reports = {name: evaluate_predictions(y, result["preds"], result["proba"])
               for name, result in results.items()}
    return {
        "partition": "validation", "decision_rule": "model_default",
        "rows": len(y), "anomaly_count": int(np.sum(y)),
        "anomaly_prevalence": float(np.mean(y)),
        "dataset_sha256": bundle["dataset_sha256"],
        "split_metadata": {**bundle["split_metadata"]["validation"],
            "class_counts": {str(k): int(v) for k, v in bundle["split_metadata"]["validation"]["class_counts"].items()}},
        "library_versions": bundle["library_versions"], "models": reports,
    }


def evaluate_validation(bundle, data_path=DATA_DIR / "cloud_dataset.csv"):
    """Recompute predictions on the original validation rows, using fitted transforms."""
    from src.preprocess import preprocess_data
    from src.training_preprocessing import split_by_time, TARGET

    raw_bytes = Path(data_path).read_bytes()
    if hashlib.sha256(raw_bytes.replace(b"\r\n", b"\n")).hexdigest() != bundle["dataset_sha256"]:
        raise ValueError("Dataset fingerprint differs from the serving bundle")
    validation = split_by_time(pd.read_csv(data_path))["validation"]
    X = preprocess_data(validation, preprocessor=bundle["preprocessor"])
    y = validation.loc[X.index, TARGET].to_numpy()
    if not np.array_equal(y, np.asarray(bundle["y_validation"])):
        raise ValueError("Validation labels differ from the serving bundle")
    results = {}
    for name, model in bundle["models"].items():
        pred = model.predict(X)
        if name == "Isolation Forest":
            pred = (pred == -1).astype(int)
            score = -model.decision_function(X)
        else:
            positive = list(model.classes_).index(1)
            score = model.predict_proba(X)[:, positive]
        results[name] = {"preds": pred, "proba": score}
    return evaluate_bundle(bundle, validation_results=results)


def metrics_table(report):
    """One row per model; do not round values before export."""
    return pd.DataFrame.from_dict({name: value["metrics"]
                                  for name, value in report["models"].items()}, orient="index").rename_axis("model")


def write_report(report, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_table(report).to_csv(output_dir / "validation_metrics.csv")
    (output_dir / "validation_report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return output_dir


def main():
    from src.models import SERVING_PATH, load_serving_bundle

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=SERVING_PATH)
    parser.add_argument("--data", type=Path, default=DATA_DIR / "cloud_dataset.csv")
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR / "leakage_free" / "evaluation")
    args = parser.parse_args()
    report = evaluate_validation(load_serving_bundle(args.bundle), args.data)
    print(metrics_table(report).round(4).to_string())
    print(f"Validation only: {report['rows']} rows; reports saved to {write_report(report, args.output_dir)}")


if __name__ == "__main__":
    main()
