"""One-time serving artifact migration. Run: python -m src.build_serving_bundle.

Train the supervised models with SMOTENC and Isolation Forest on known-normal
training rows; save validation results only.
Freeze validation-selected F1 thresholds; never score the final test partition.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

from src.benchmark_models import fit_isolation_forest
from src.feature_engineering import TRAINING_PROFILE
from src.models import SERVING_PATH, library_versions
from src.paths import DATA_DIR
from src.training_preprocessing import prepare_training_data
from src.thresholds import freeze_thresholds


def build_bundle(data_path=DATA_DIR / "cloud_dataset.csv", output_path=SERVING_PATH):
    data_path, output_path = Path(data_path), Path(output_path)
    data = prepare_training_data(pd.read_csv(data_path))
    models = {
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42, n_jobs=1),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05, random_state=42, n_jobs=1, verbosity=0),
        "Isolation Forest": fit_isolation_forest(data["X_train_original"], data["y_train_original"]),
    }
    results = {}
    for name, model in models.items():
        if name != "Isolation Forest":
            model.fit(data["X_train"], data["y_train"])
        X = data["X_validation"]
        predictions = model.predict(X)
        if name == "Isolation Forest":
            predictions = (predictions == -1).astype(int)
            scores = -model.decision_function(X)
        else:
            scores = model.predict_proba(X)[:, 1]
        results[name] = {"preds": predictions, "proba": scores,
                         "auc": float(roc_auc_score(data["y_validation"], scores))}
        print(name, "validation AUC:", results[name]["auc"], flush=True)
    bundle = {
        "schema_version": 1, "library_versions": library_versions(),
        "dataset_sha256": hashlib.sha256(data_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        "split_metadata": data["split_metadata"],
        "preprocessor": {**{k: data[k] for k in ("feature_order", "encoder", "scaler", "medians")},
                         "profile": vars(TRAINING_PROFILE)},
        "models": models, "validation_results": results,
        "training_strategies": {"Random Forest": "SMOTENC", "XGBoost": "SMOTENC",
                                "Isolation Forest": "known-normal original training rows"},
        "y_validation": data["y_validation"],
    }
    bundle["threshold_policy"] = freeze_thresholds(bundle)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output_path, compress=3)
    return output_path


if __name__ == "__main__":
    print(build_bundle())
