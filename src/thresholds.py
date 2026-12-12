"""Validation-only decision threshold selection and shared anomaly scoring.

Higher scores always mean more anomalous. Labels are positive for score >=
threshold. The selected policy maximizes validation F1; a separate cost
scenario is available for comparison, not automatically activated.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


OBJECTIVE = "max_f1"
SCORE_KINDS = {"Random Forest": "positive_class_probability",
               "XGBoost": "positive_class_probability",
               "Isolation Forest": "negative_decision_function"}


def threshold_predictions(scores, threshold):
    scores = np.asarray(scores, dtype=float)
    threshold = float(threshold)
    if scores.ndim != 1 or not np.isfinite(scores).all() or not np.isfinite(threshold):
        raise ValueError("Expected finite one-dimensional scores and a finite threshold")
    return (scores >= threshold).astype(int)


def anomaly_scores(name, model, X):
    """One score convention shared by evaluation and inference."""
    if name == "Isolation Forest":
        return np.asarray(-model.decision_function(X), dtype=float)
    if name not in SCORE_KINDS:
        raise ValueError(f"Unknown serving model: {name}")
    positive = list(model.classes_).index(1)
    return np.asarray(model.predict_proba(X)[:, positive], dtype=float)


def threshold_curve(y_true, scores, *, fp_cost=1., fn_cost=5.):
    """Enumerate every distinct attainable decision, with tied scores grouped.

    O(n log n) sorting followed by cumulative confusion counts. Use midpoints
    between adjacent distinct scores to avoid fragile equality at boundaries.
    Include both all-positive and all-negative decisions.
    """
    y = np.asarray(y_true)
    s = np.asarray(scores, dtype=float)
    if y.ndim != 1 or s.ndim != 1 or len(y) != len(s) or not len(y):
        raise ValueError("Expected aligned nonempty one-dimensional labels and scores")
    if not np.isin(y, [0, 1]).all() or len(np.unique(y)) != 2 or not np.isfinite(s).all():
        raise ValueError("Threshold selection requires both binary classes and finite scores")
    if not all(np.isfinite(c) and c > 0 for c in (fp_cost, fn_cost)):
        raise ValueError("Costs must be finite and positive")
    order = np.argsort(-s, kind="stable")
    s, y = s[order], y[order].astype(int)
    ends = np.r_[np.flatnonzero(s[:-1] != s[1:]), len(s)-1]
    tp = np.r_[0, np.cumsum(y)[ends]]
    fp = np.r_[0, np.cumsum(1-y)[ends]]
    fn, tn = y.sum()-tp, (1-y).sum()-fp
    high, low = s[ends[:-1]], s[ends[:-1]+1]
    middle = high/2 + low/2
    # With adjacent representable floats, midpoint may round down; choose high.
    middle = np.where(middle > low, middle, high)
    thresholds = np.r_[np.nextafter(s[0], np.inf), middle, s[-1]]
    if not np.isfinite(thresholds).all():
        raise ValueError("Scores too large to represent all threshold boundaries")
    precision = np.divide(tp, tp+fp, out=np.zeros(len(tp), dtype=float), where=(tp+fp)!=0)
    recall = tp / y.sum()
    f1 = 2*tp / (2*tp + fp + fn)
    return pd.DataFrame({"threshold": thresholds, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                         "precision": precision, "recall": recall, "f1": f1,
                         "false_positive_rate": fp/(1-y).sum(), "cost": fp_cost*fp + fn_cost*fn})


def select_threshold(y_true, scores, *, objective=OBJECTIVE, fp_cost=1., fn_cost=5.):
    """Select a validation threshold; break ties by fewer false positives,
    then higher threshold. Costs are illustrative unless supplied by a user.
    """
    if objective not in (OBJECTIVE, "min_cost"):
        raise ValueError("Unknown threshold objective")
    curve = threshold_curve(y_true, scores, fp_cost=fp_cost, fn_cost=fn_cost)
    rank = "f1" if objective == OBJECTIVE else "cost"
    best = curve.sort_values([rank, "fp", "threshold"],
                             ascending=[objective == "min_cost", True, False]).iloc[0]
    return {"threshold": float(best.threshold), "objective": objective,
            **{k: int(best[k]) for k in ("tp", "fp", "fn", "tn")},
            **{k: float(best[k]) for k in ("precision", "recall", "f1", "false_positive_rate", "cost")},
            "fp_cost": float(fp_cost), "fn_cost": float(fn_cost)}


def freeze_thresholds(bundle):
    """Use only stored validation scores/labels from an already fitted bundle."""
    y = bundle["y_validation"]
    results = bundle["validation_results"]
    if set(results) != set(SCORE_KINDS):
        raise ValueError("Threshold selection requires every serving model")
    return {"partition": "validation", "objective": OBJECTIVE, "comparison": ">=",
            "models": {name: {"score_kind": SCORE_KINDS[name],
                              **select_threshold(y, result["proba"])}
                       for name, result in results.items()}}


def validate_policy(bundle):
    policy = bundle.get("threshold_policy")
    if (not isinstance(policy, dict) or policy.get("partition") != "validation"
            or policy.get("objective") != OBJECTIVE or policy.get("comparison") != ">="
            or set(policy.get("models", {})) != set(SCORE_KINDS)):
        raise ValueError("Missing or invalid validation threshold policy; rebuild serving bundle")
    for name, entry in policy["models"].items():
        if not isinstance(entry, dict) or entry.get("score_kind") != SCORE_KINDS[name] or entry.get("objective") != OBJECTIVE:
            raise ValueError("Invalid model threshold policy")
        try:
            threshold = float(entry["threshold"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Invalid model threshold") from exc
        if not np.isfinite(threshold) or (name != "Isolation Forest" and not 0 <= threshold <= np.nextafter(1., np.inf)):
            raise ValueError("Invalid model threshold")
    return policy


def validation_comparison(bundle, *, fp_cost=1., fn_cost=5.):
    """Compare default, frozen F1 and hypothetical cost rules on validation only."""
    from src.evaluate import evaluate_predictions
    y = bundle["y_validation"]
    policy = validate_policy(bundle)
    rows = []
    for name, result in bundle["validation_results"].items():
        scores = result["proba"]
        frozen = policy["models"][name]["threshold"]
        cost = select_threshold(y, scores, objective="min_cost", fp_cost=fp_cost, fn_cost=fn_cost)
        for rule, t, pred in (("model_default", 0. if name == "Isolation Forest" else .5, result["preds"]),
                              ("validation_max_f1", frozen, threshold_predictions(scores, frozen)),
                              ("illustrative_min_cost", cost["threshold"], threshold_predictions(scores, cost["threshold"]))):
            m = evaluate_predictions(y, pred, scores)["metrics"]
            rows.append({"model": name, "rule": rule, "threshold": t, **m,
                         "fp_cost": fp_cost, "fn_cost": fn_cost, "cost": fp_cost*m["fp"]+fn_cost*m["fn"]})
    return pd.DataFrame(rows)


def main():
    from src.models import load_serving_bundle, SERVING_PATH
    from src.paths import OUTPUTS_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=SERVING_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR / "leakage_free" / "thresholds")
    parser.add_argument("--fp-cost", type=float, default=1.)
    parser.add_argument("--fn-cost", type=float, default=5.)
    args = parser.parse_args()
    bundle = load_serving_bundle(args.bundle)
    table = validation_comparison(bundle, fp_cost=args.fp_cost, fn_cost=args.fn_cost)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_dir / "validation_threshold_comparison.csv", index=False)
    (args.output_dir / "frozen_threshold_policy.json").write_text(json.dumps(bundle["threshold_policy"], indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(table[["model", "rule", "threshold", "precision", "recall", "f1", "fp", "fn", "cost"]].round(5).to_string(index=False))
    print("Cost scenario is validation-only and does not change the serving policy.")


if __name__ == "__main__":
    main()
