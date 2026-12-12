"""Validation-only model experiments and normal-reference training regressions."""
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import IsolationForest

from src import benchmark_models as experiments
from src.evaluate import evaluate_bundle, metrics_table
from src.models import load_serving_bundle
from src.paths import DATA_DIR


@pytest.fixture(scope="module")
def bundle():
    return load_serving_bundle()


def test_normal_reference_excludes_anomalies(monkeypatch):
    X = pd.DataFrame({"CPU": [10., 99., 20., 98., 30.]})
    y = [0, 1, 0, 1, 0]
    seen = []
    original = IsolationForest.fit

    def capture(self, frame, *args, **kwargs):
        seen.append(frame.copy())
        return original(self, frame, *args, **kwargs)

    monkeypatch.setattr(IsolationForest, "fit", capture)
    experiments.fit_isolation_forest(X, y)
    experiments.fit_isolation_forest(X, y, normal_only=False)
    pd.testing.assert_frame_equal(seen[0], X.iloc[[0, 2, 4]])
    pd.testing.assert_frame_equal(seen[1], X)


@pytest.mark.parametrize("labels", [[0, 1], [0, 2, 1], [1, 1, 0]])
def test_invalid_reference_population_rejected(labels):
    with pytest.raises(ValueError):
        experiments.fit_isolation_forest(pd.DataFrame({"CPU": [10., 20., 30.]}), labels)


def test_changed_dataset_rejected(bundle, tmp_path):
    path = tmp_path / "other.csv"
    path.write_text("changed dataset")
    with pytest.raises(ValueError, match="fingerprint"):
        experiments.validation_inputs(bundle, path)


def test_benchmark_only_uses_training_and_validation(bundle, monkeypatch, tmp_path):
    original_transform = experiments.preprocess_data
    original_score = experiments.score_model
    transformed, scored = [], []

    def transform(frame, **kwargs):
        transformed.append(len(frame))
        assert frame.Timestamp.max() <= pd.Timestamp(bundle["split_metadata"]["validation"]["end"])
        return original_transform(frame, **kwargs)

    def score(model, frame, labels):
        scored.append(len(frame))
        np.testing.assert_array_equal(labels, bundle["y_validation"])
        return original_score(model, frame, labels)

    monkeypatch.setattr(experiments, "preprocess_data", transform)
    monkeypatch.setattr(experiments, "score_model", score)
    report = experiments.benchmark(bundle)
    assert transformed == [10080, 2160]
    assert scored == [2160] * 8
    assert report["partition"] == "validation"
    assert report["normal_training_rows"] == 9176
    assert report["strategies"]["Isolation Forest (normal only)"]["fit_rows"] == 9176
    assert report["strategies"]["Isolation Forest (all rows)"]["fit_rows"] == 10080
    table = metrics_table(report)
    dummy = table.loc["Majority baseline"]
    assert dummy["recall"] == dummy["f1"] == 0
    assert dummy["average_precision"] == pytest.approx(180 / 2160)
    assert dummy["accuracy"] == pytest.approx(1980 / 2160)
    assert table.loc["Isolation Forest (normal only)", "average_precision"] > table.loc["Isolation Forest (all rows)", "average_precision"]
    pd.testing.assert_series_equal(table.loc["Isolation Forest (normal only)"], metrics_table(evaluate_bundle(bundle, use_default=True)).loc["Isolation Forest"], check_names=False)
    experiments.write_benchmark(report, tmp_path)
    assert json.loads((tmp_path / "validation_benchmarks.json").read_text()) == report
    csv = pd.read_csv(tmp_path / "validation_benchmarks.csv", index_col="model")
    pd.testing.assert_frame_equal(csv[table.columns], table, check_exact=False)


def test_bundle_documents_normal_only_training(bundle):
    assert bundle["training_strategies"]["Isolation Forest"] == "known-normal original training rows"
    assert bundle["models"]["Isolation Forest"].contamination == .1
